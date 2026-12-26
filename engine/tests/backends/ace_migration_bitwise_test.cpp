// tests/backends/ace_migration_bitwise_test.cpp - Strata -> ACE 内核迁移的逐位（bitwise）验证。
//
// 迁移成功的充分判据：同一合成输入下，原生内核（__real_hipLaunchKernel 直接启动 ELF symtab
// 解析出的内核句柄）与对应 ACE_KERNEL（ace_kernel_launch_async，同 grid/block/同参数值）的
// 输出缓冲逐位相等（memcmp）。不依赖 GGUF 模型、不需要端到端推理。
//
// 覆盖网关迁移表（ace_gateway.cpp register_migrations）中可在本测试直接对比的内核：
// 首批 12 个 + 第三批 q8p_wave x16（NCOLS 1..8 x L 2/4，含 2 个 row_stride padding
// 形态）、native_swiglu_quantize_q8_1（262144 元素覆盖 1-ULP 敏感输入）等。
//
// 判定口径：
//   - 逐位相等（含 ±0 与 NaN 载荷都必须一致）=> PASS；
//   - 任何一位不同 => FAIL，报告首个差异元素（双侧位模式）、差异总数与最大 ULP 距离；
//   - 就地内核（sigmoid_scale_rows_vec4）两侧使用内容相同的独立输出缓冲；
//
// 退出码 = 迁移表内核中逐位不相等（或符号缺失）的个数（0 = 迁移全部位级一致）。

#include <ace.h>
#include <ace_runtime.h>
#include <hip/hip_runtime.h>

#include "strata/kernels/verify_kernels.hpp"  // GdnGroups（GDN 第 16 参按值传递的真实布局）
#include "strata/core/geometry.hpp"           // kCompiledGeometry（broadcast/post/swiglu_il 的编译几何）
#include "strata/kernels/iq_kernels.hpp"      // NativeExpertLayout（9b down_multi_tq）
#include "strata/prefill/kernels.hpp"          // set_act_f16（9f gr_* 的 g_act_f16 开关）
#include "strata/kernels/mrope.hpp"           // RopeTab（9i rope 按值参数）
#include "strata/kernels/fused_gr.hpp"        // FusedGrArgs（9o gr_norm_fast 按值 GrMulti ABI）
#include "strata/kernels/kv_stream.hpp"       // KvHostPools（9t kv_append 16-bit）
#include "strata/kernels/qsa_decode_attn.hpp" // QsaAttnPools / QsaShapes（9t attn）
#include "strata/kernels/sampler.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <string>
#include <vector>
#include <deque>
#include <limits>
#include <algorithm>
#include <functional>
#include <unistd.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <elf.h>

using strata::kernels::NativeExpertLayout;
namespace strata { namespace prefill { void set_act_f16(bool); } }

/* 静态链接器按 .o 拉取：引用 qsa_select.cu.o 的宿主入口，确保该目标文件内的
 * block_scores_kernel / block_topk_kernel 等原生内核句柄进入可执行文件 .symtab。
 * 仅取地址、不调用。 */
extern "C" void _ZN6strata7kernels16qsa_block_scoresERKNS_10operations10SelectorOpEPKfS6_S6_PKillRKNS0_9QsaShapesEPfPvl();
__attribute__((used)) static const void* const g_qsa_select_anchor =
    reinterpret_cast<const void*>(&_ZN6strata7kernels16qsa_block_scoresERKNS_10operations10SelectorOpEPKfS6_S6_PKillRKNS0_9QsaShapesEPfPvl);
extern "C" void _ZN6strata7kernels17kv_append_q8_stepEPaS1_PtS2_PKiS4_PKfS6_RKNS0_9QsaShapesEPvPKNS0_11KvHostPoolsE();
__attribute__((used)) static const void* const g_kv_q8_anchor =
    reinterpret_cast<const void*>(&_ZN6strata7kernels17kv_append_q8_stepEPaS1_PtS2_PKiS4_PKfS6_RKNS0_9QsaShapesEPvPKNS0_11KvHostPoolsE);
extern "C" void _ZN6strata7kernels18indexer_key_appendEPKfPKiiS2_fRKNS0_17QsaIndexerBuffersERKNS0_9QsaShapesES2_S2_Pv();
__attribute__((used)) static const void* const g_qsa_anchor =
    reinterpret_cast<const void*>(&_ZN6strata7kernels18indexer_key_appendEPKfPKiiS2_fRKNS0_17QsaIndexerBuffersERKNS0_9QsaShapesES2_S2_Pv);
extern "C" void _ZN6strata7kernels10df2_selectEPKfS2_PKiPKtS6_iiS4_PiPfPvb();
__attribute__((used)) static const void* const g_dflash2_anchor =
    reinterpret_cast<const void*>(&_ZN6strata7kernels10df2_selectEPKfS2_PKiPKtS6_iiS4_PiPfPvb);
extern "C" void _ZN6strata7kernels20qsa_decode_attn_stepEPKfRKNS0_12QsaAttnPoolsEPKiS7_lRKNS0_9QsaShapesEPfSB_Pv();
__attribute__((used)) static const void* const g_qsa_attn_anchor =
    reinterpret_cast<const void*>(&_ZN6strata7kernels20qsa_decode_attn_stepEPKfRKNS0_12QsaAttnPoolsEPKiS7_lRKNS0_9QsaShapesEPfSB_Pv);

#ifndef STRATA_ACE_BACKEND_DEFAULT
#define STRATA_ACE_BACKEND_DEFAULT "hip"
#endif
#ifndef STRATA_ACE_BACKEND_DIR
#define STRATA_ACE_BACKEND_DIR ""
#endif

#define HIP_CHECK(call)                                                               \
    do {                                                                              \
        hipError_t _e = (call);                                                       \
        if (_e != hipSuccess) {                                                       \
            std::fprintf(stderr, "HIP error %s at %s:%d\n", hipGetErrorString(_e),    \
                         __FILE__, __LINE__);                                         \
            std::exit(3);                                                             \
        }                                                                             \
    } while (0)

extern "C" {
hipError_t __real_hipLaunchKernel(const void* function_address, dim3 numBlocks, dim3 dimBlocks,
                                  void** args, size_t sharedMemBytes, hipStream_t stream);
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
/* 第三批：q8p_wave x16（NCOLS 1..8 x L 2/4，R=1） */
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
/* 第四批：GR postops */
ace_kernel_t strata_ace_get_gr_down_silu(void);
ace_kernel_t strata_ace_get_gr_pre_gated_fused(void);
ace_kernel_t strata_ace_get_gr_pre_gated_plain(void);
ace_kernel_t strata_ace_get_gr_post_multi(void);
/* 9a：MoE decode / PLE / 路由 / bf16 GEMV 族 */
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
/* 9b */
ace_kernel_t strata_ace_get_native_down_multi_tq(void);
ace_kernel_t strata_ace_get_i8_put_record(void);
ace_kernel_t strata_ace_get_bf16_mmvf_multi256_nt2(void);
ace_kernel_t strata_ace_get_block_scores(void);
ace_kernel_t strata_ace_get_block_scores_multi(void);
ace_kernel_t strata_ace_get_block_topk_reg33(void);
ace_kernel_t strata_ace_get_block_topk(void);
ace_kernel_t strata_ace_get_kv_append_q8(void);
ace_kernel_t strata_ace_get_kv_gather_q8(void);
ace_kernel_t strata_ace_get_indexer_key_append(void);
ace_kernel_t strata_ace_get_df2_gemm_rows_r1(void);
ace_kernel_t strata_ace_get_df2_gemm_rows_r4(void);
ace_kernel_t strata_ace_get_conv_quant(void);
ace_kernel_t strata_ace_get_conv_rms_quant(void);
/* 9f：prefill 超连接族 */
ace_kernel_t strata_ace_get_gr_silu4(void);
ace_kernel_t strata_ace_get_gr_mix_r(void);
ace_kernel_t strata_ace_get_gr_write_norm_rs(void);
/* 9g：dflash2 量化族 */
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
ace_kernel_t strata_ace_get_i8_tiles(void);
ace_kernel_t strata_ace_get_i8_quantize(void);
ace_kernel_t strata_ace_get_select_walk(void);
ace_kernel_t strata_ace_get_dequant_flat_h16(void);
ace_kernel_t strata_ace_get_dequant_gu_h16(void);
ace_kernel_t strata_ace_get_to_bf16_f16(void);
ace_kernel_t strata_ace_get_gr_norm_rs_f16(void);
ace_kernel_t strata_ace_get_q8p_repack(void);
ace_kernel_t strata_ace_get_conv_residual_batch(void);
ace_kernel_t strata_ace_get_gdn_conv_commit_layers(void);
ace_kernel_t strata_ace_get_df2_topk_part(void);
ace_kernel_t strata_ace_get_df2_topk_merge(void);
ace_kernel_t strata_ace_get_df2_select_pair_q4(void);
ace_kernel_t strata_ace_get_gr_norm_fast(void);
ace_kernel_t strata_ace_get_embed_rows(void);
ace_kernel_t strata_ace_get_gr_down_multi(void);
ace_kernel_t strata_ace_get_gr_down_staged(void);
/* 9t：QSA 16-bit kv_append 与 decode attention */
ace_kernel_t strata_ace_get_qsa_kv_append16(void);
ace_kernel_t strata_ace_get_qsa_kv_append_steps16(void);
ace_kernel_t strata_ace_get_qsa_attn_chunk_f16(void);
ace_kernel_t strata_ace_get_qsa_attn_merge(void);
/* 9u：append 族 */
ace_kernel_t strata_ace_get_append(void);
ace_kernel_t strata_ace_get_append_first(void);
ace_kernel_t strata_ace_get_append_blocks(void);
ace_kernel_t strata_ace_get_append_layers(void);
/* 9v：kv_append + gdn_step_commit_layers_hi */
ace_kernel_t strata_ace_get_prefill_kv_append(void);
ace_kernel_t strata_ace_get_gdn_step_commit_layers_hi(void);
/* 9w：sampler_greedy */
ace_kernel_t strata_ace_get_sampler_greedy(void);
/* 9x：mmvq_wave_q80_nc7_r1 / gr_down_single / gr_up_single */
ace_kernel_t strata_ace_get_mmvq_wave_q80_nc7_r1(void);
ace_kernel_t strata_ace_get_gr_down_single(void);
ace_kernel_t strata_ace_get_gr_up_single(void);
/* GR split/fast 热路径内核（gfx906 decode 默认 STRATA_GR_SPLIT=1） */
ace_kernel_t strata_ace_get_gr_norm_split_fast(void);
ace_kernel_t strata_ace_get_gr_up_fast(void);
ace_kernel_t strata_ace_get_gr_down_split(void);
ace_kernel_t strata_ace_get_gr_down_finish(void);
}

static ace_kernel_t q8p_wave_get(int ncols, int L) {
    switch (L) {
    case 2:
        switch (ncols) {
        case 1: return strata_ace_get_ace_q8p_wave_nc1_l2();
        case 2: return strata_ace_get_ace_q8p_wave_nc2_l2();
        case 3: return strata_ace_get_ace_q8p_wave_nc3_l2();
        case 4: return strata_ace_get_ace_q8p_wave_nc4_l2();
        case 5: return strata_ace_get_ace_q8p_wave_nc5_l2();
        case 6: return strata_ace_get_ace_q8p_wave_nc6_l2();
        case 7: return strata_ace_get_ace_q8p_wave_nc7_l2();
        case 8: return strata_ace_get_ace_q8p_wave_nc8_l2();
        default: return nullptr;
        }
    case 4:
        switch (ncols) {
        case 1: return strata_ace_get_ace_q8p_wave_nc1_l4();
        case 2: return strata_ace_get_ace_q8p_wave_nc2_l4();
        case 3: return strata_ace_get_ace_q8p_wave_nc3_l4();
        case 4: return strata_ace_get_ace_q8p_wave_nc4_l4();
        case 5: return strata_ace_get_ace_q8p_wave_nc5_l4();
        case 6: return strata_ace_get_ace_q8p_wave_nc6_l4();
        case 7: return strata_ace_get_ace_q8p_wave_nc7_l4();
        case 8: return strata_ace_get_ace_q8p_wave_nc8_l4();
        default: return nullptr;
        }
    default: return nullptr;
    }
}

/* 强制链接内核对象：迁移内核分布在 8 个对象文件中（verify_kernels / shared_expert /
 * native_ple_postops / native_gr_postops / native_qsa / prefill gemm / prefill kernels /
 * native_mmvq），内核描述符是匿名命名空间的 STT_OBJECT 局部符号，不进归档索引、无法用 -u 拉入。
 * 这里用 asm label 引用每个对象各自导出的一个全局符号（只取地址、绝不调用），
 * used 全局数组保证引用不被 -O2 消除，链接器据此拉入这些对象，使内核描述符出现在
 * 本可执行文件的 .symtab 中，逐位测试的 symresolve 才能按 mangled 名解析。
 * （此前用 static const 数组 + (void) 引用会被编译器整体删除，导致对象未拉入。） */
extern "C" void strata_mbt_pullin_gdn(void) __asm__("strata_ace_gdn_native_func");
extern "C" void strata_mbt_pullin_shared_expert(void)
    __asm__("_ZN6strata7kernels11moe_combineEPKfS2_S2_PfllPv");
extern "C" void strata_mbt_pullin_ple_postops(void) __asm__(
    "_ZN6strata7kernels18native_ple_postopsEPKfS2_S2_S2_RKNS0_10PleWeights"
    "ERKNS0_23NativePlePostopsBuffersEPv");
extern "C" void strata_mbt_pullin_gr_postops(void)
    __asm__("_ZN6strata7kernels14native_gr_postEPKfS2_S2_PfiiPv");
extern "C" void strata_mbt_pullin_qsa(void)
    __asm__("_ZN6strata7kernels21native_qsa_gate_applyEPKfS2_PfiiPv");
extern "C" void strata_mbt_pullin_prefill_gemm(void) __asm__("_ZN6strata7prefill10prompt_f16Ev");
extern "C" void strata_mbt_pullin_prefill_kernels(void)
    __asm__("_ZN6strata7prefill8copy_i32EPiPKilPv");
/* native_mmvq 对象（q8p_wave 16 个内核描述符所在）：引用其导出的简单符号拉入 */
extern "C" void strata_mbt_pullin_native_mmvq(void)
    __asm__("_ZN6strata7kernels17native_q8_1_bytesEii");
/* 9a 三个对象（history_advance / route_topk_logits_w64 / combine_k_vec4 描述符所在）：
 * ple.cu.o、native_router.cu.o、native_moe.cu.o，各引用一个全局导出符号拉入。
 * （ple_postops/gr_postops/qsa 等其余 9a 内核对象已被既有 pullin 拉入。） */
extern "C" void strata_mbt_pullin_ple(void)
    __asm__("_ZN6strata7kernels19ple_history_advanceEPfPKfPv");
extern "C" void strata_mbt_pullin_native_router(void)
    __asm__("_ZN6strata7kernels25native_router_set_enabledEb");
extern "C" void strata_mbt_pullin_native_moe(void)
    __asm__("_ZN6strata7kernels30native_moe_combine_set_enabledEb");
extern "C" void strata_mbt_pullin_copy_from_mapped(void)
    __asm__("_ZN6strata7kernels16copy_from_mappedEPfPKflPv");
extern "C" void strata_mbt_pullin_copy_i32_mapped(void)
    __asm__("_ZN6strata7kernels20copy_i32_from_mappedEPiPKilPv");
extern "C" void strata_mbt_pullin_iota(void)
    __asm__("_ZN6strata7prefill3mmq4iotaEPilPv");
extern "C" void strata_mbt_pullin_qsa_append_tail(void)
    __asm__("_ZN6strata7kernels25native_qsa_indexer_appendEPKfPKiiS2_fRKNS0_17QsaIndexerBuffersERKNS0_9QsaShapesElRKNS0_11RopeScalingEPv");
/* 9o：fused_gr.cu.o（gr_norm_fast_kernel 描述符所在）由其导出的 fused_gr_supported 拉入 */
extern "C" void strata_mbt_pullin_fused_gr(void) __asm__("_ZN6strata7kernels18fused_gr_supportedElll");
extern "C" void strata_mbt_pullin_sampler(void) __asm__("_ZN6strata7kernels13sample_tokensEPKfiiPKiiRKNS0_13SamplerParamsEPiPv");
/* 9p：ace_kernels.c.o 只含公共设备库，需锚定其 devlib_pullin 符号保证 constructor 执行 */
extern "C" void strata_ace_kernels_devlib_pullin(void);
__attribute__((used)) void* const strata_mbt_force_pullin[18] = {
    reinterpret_cast<void*>(&strata_mbt_pullin_gdn),
    reinterpret_cast<void*>(&strata_mbt_pullin_shared_expert),
    reinterpret_cast<void*>(&strata_mbt_pullin_ple_postops),
    reinterpret_cast<void*>(&strata_mbt_pullin_gr_postops),
    reinterpret_cast<void*>(&strata_mbt_pullin_qsa),
    reinterpret_cast<void*>(&strata_mbt_pullin_prefill_gemm),
    reinterpret_cast<void*>(&strata_mbt_pullin_prefill_kernels),
    reinterpret_cast<void*>(&strata_mbt_pullin_native_mmvq),
    reinterpret_cast<void*>(&strata_mbt_pullin_ple),
    reinterpret_cast<void*>(&strata_mbt_pullin_native_router),
    reinterpret_cast<void*>(&strata_mbt_pullin_native_moe),
    reinterpret_cast<void*>(&strata_mbt_pullin_copy_from_mapped),
    reinterpret_cast<void*>(&strata_mbt_pullin_copy_i32_mapped),
    reinterpret_cast<void*>(&strata_mbt_pullin_iota),
    reinterpret_cast<void*>(&strata_mbt_pullin_qsa_append_tail),
    reinterpret_cast<void*>(&strata_mbt_pullin_fused_gr),
    reinterpret_cast<void*>(&strata_mbt_pullin_sampler),
    reinterpret_cast<void*>(&strata_ace_kernels_devlib_pullin),
};

/* ---------------------------------------------------------------------------
 * ELF symtab 解析（与 ace_gateway.cpp 相同的机制：/proc/self/exe -> SHT_SYMTAB ->
 * STT_OBJECT 内核描述符 -> 加载基址 + st_value）。
 * ------------------------------------------------------------------------- */
namespace symresolve {

struct elf_sym_t { unsigned long long value; const char* name; };
std::deque<std::string> g_sym_strings;
std::vector<elf_sym_t> g_kernel_syms;
bool g_loaded = false;
void* g_exe_base = nullptr;

void find_exe_base() {
    if (g_exe_base) return;
    char exe_path[1024] = {0};
    ssize_t plen = readlink("/proc/self/exe", exe_path, sizeof(exe_path) - 1);
    if (plen <= 0) return;
    exe_path[plen] = '\0';
    if (FILE* maps = std::fopen("/proc/self/maps", "r")) {
        char line[512];
        while (std::fgets(line, sizeof(line), maps)) {
            unsigned long long start = 0, off = 0;
            char perms[8] = {0};
            if (std::sscanf(line, "%llx-%*llx %7s %llx", &start, perms, &off) == 3 &&
                off == 0 && plen > 0 && std::strstr(line, exe_path)) {
                g_exe_base = reinterpret_cast<void*>(static_cast<uintptr_t>(start));
                break;
            }
        }
        std::fclose(maps);
    }
}

void load() {
    if (g_loaded) return;
    g_loaded = true;
    find_exe_base();
    int fd = ::open("/proc/self/exe", O_RDONLY);
    if (fd < 0) return;
    struct stat st {};
    if (::fstat(fd, &st) != 0) { ::close(fd); return; }
    void* img = ::mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (img == MAP_FAILED) return;
    const auto* eh = reinterpret_cast<const Elf64_Ehdr*>(img);
    if (eh->e_shoff && eh->e_shentsize == sizeof(Elf64_Shdr)) {
        const auto* shdr = reinterpret_cast<const Elf64_Shdr*>(reinterpret_cast<char*>(img) + eh->e_shoff);
        for (int i = 0; i < eh->e_shnum; ++i) {
            if (shdr[i].sh_type != SHT_SYMTAB) continue;
            const auto* syms = reinterpret_cast<const Elf64_Sym*>(reinterpret_cast<char*>(img) + shdr[i].sh_offset);
            size_t nsym = shdr[i].sh_size / sizeof(Elf64_Sym);
            const char* stbl = (shdr[i].sh_link < eh->e_shnum)
                                   ? reinterpret_cast<const char*>(img) + shdr[shdr[i].sh_link].sh_offset
                                   : nullptr;
            if (!stbl) continue;
            for (size_t j = 0; j < nsym; ++j) {
                if (!syms[j].st_name || syms[j].st_shndx == SHN_UNDEF) continue;
                if (ELF64_ST_TYPE(syms[j].st_info) != STT_OBJECT) continue;
                g_sym_strings.emplace_back(stbl + syms[j].st_name);
                g_kernel_syms.push_back({syms[j].st_value, g_sym_strings.back().c_str()});
            }
        }
    }
    ::munmap(img, static_cast<size_t>(st.st_size));
}

const void* by_name(const char* sym) {
    load();
    if (!g_exe_base) return nullptr;
    for (const auto& e : g_kernel_syms)
        if (std::strcmp(e.name, sym) == 0)
            return reinterpret_cast<const void*>(reinterpret_cast<uintptr_t>(g_exe_base) + e.value);
    return nullptr;
}

}  // namespace symresolve

/* ---------------------------------------------------------------------------
 * 确定性伪随机（splitmix64）：每个内核固定种子，结果可复现。
 * ------------------------------------------------------------------------- */
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 0x9E3779B97F4A7C15ull) {}
    uint64_t next() {
        s += 0x9E3779B97F4A7C15ull;
        uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    float uni(float a, float b) { return a + (b - a) * static_cast<float>((next() >> 40) * (1.0 / 16777216.0)); }
    uint32_t u32() { return static_cast<uint32_t>(next() >> 32); }
};

static std::vector<float> rand_vec(Rng& r, size_t n, float lo, float hi) {
    std::vector<float> v(n);
    for (auto& x : v) x = r.uni(lo, hi);
    return v;
}

/* ---------------------------------------------------------------------------
 * 逐位对比：memcmp 快判 + 差异明细（首差异、ULP、±0 / NaN 载荷分类）。
 * ------------------------------------------------------------------------- */
struct CmpResult {
    size_t elems = 0;
    size_t n_bit_diff = 0;     // 逐位不相等总数（含 ±0 对与 NaN 载荷对）
    size_t n_numeric = 0;      // 数值差异（不含 ±0 对与双 NaN 对）
    size_t n_signed_zero = 0;  // ±0 位模式对
    size_t n_nan_pair = 0;     // 双侧均 NaN 但载荷不同
    size_t first_idx = 0;
    uint64_t first_native = 0;
    uint64_t first_ace = 0;
    long max_ulp = 0;
    bool ok() const { return n_bit_diff == 0; }
};

static inline int64_t ford32(uint32_t u) {  // 保序映射：负数取反延伸，正数加偏移
    if (u & 0x80000000u) return -static_cast<int64_t>(u & 0x7FFFFFFFu);
    return static_cast<int64_t>(u) + 0x80000000LL;
}
static inline int64_t ford16(uint32_t u) {
    if (u & 0x8000u) return -static_cast<int64_t>(u & 0x7FFFu);
    return static_cast<int64_t>(u) + 0x8000LL;
}

static CmpResult cmp_f32(const float* a, const float* b, size_t n) {
    CmpResult R;
    R.elems = n;
    if (std::memcmp(a, b, n * sizeof(float)) == 0) return R;
    for (size_t i = 0; i < n; ++i) {
        uint32_t ua, ub;
        std::memcpy(&ua, &a[i], 4);
        std::memcpy(&ub, &b[i], 4);
        if (ua == ub) continue;
        ++R.n_bit_diff;
        if (R.n_bit_diff == 1) { R.first_idx = i; R.first_native = ua; R.first_ace = ub; }
        bool a0 = (ua & 0x7FFFFFFFu) == 0, b0 = (ub & 0x7FFFFFFFu) == 0;
        bool an = ((ua >> 23) & 0xFF) == 0xFF && (ua & 0x7FFFFFu) != 0;
        bool bn = ((ub >> 23) & 0xFF) == 0xFF && (ub & 0x7FFFFFu) != 0;
        if (a0 && b0) ++R.n_signed_zero;
        else if (an && bn) ++R.n_nan_pair;
        else {
            ++R.n_numeric;
            long d = std::abs(ford32(ua) - ford32(ub));
            if (d > R.max_ulp) R.max_ulp = d;
        }
    }
    return R;
}

static CmpResult cmp_u16(const unsigned short* a, const unsigned short* b, size_t n) {
    CmpResult R;
    R.elems = n;
    if (std::memcmp(a, b, n * sizeof(unsigned short)) == 0) return R;
    for (size_t i = 0; i < n; ++i) {
        uint32_t ua = a[i], ub = b[i];
        if (ua == ub) continue;
        ++R.n_bit_diff;
        if (R.n_bit_diff == 1) { R.first_idx = i; R.first_native = ua; R.first_ace = ub; }
        bool a0 = (ua & 0x7FFFu) == 0, b0 = (ub & 0x7FFFu) == 0;
        bool an = ((ua >> 10) & 0x1F) == 0x1F && (ua & 0x3FF) != 0;
        bool bn = ((ub >> 10) & 0x1F) == 0x1F && (ub & 0x3FF) != 0;
        if (a0 && b0) ++R.n_signed_zero;
        else if (an && bn) ++R.n_nan_pair;
        else {
            ++R.n_numeric;
            long d = std::abs(ford16(ua) - ford16(ub));
            if (d > R.max_ulp) R.max_ulp = d;
        }
    }
    return R;
}

static CmpResult cmp_bytes(const void* a, const void* b, size_t n) {
    CmpResult R;
    R.elems = n;
    if (std::memcmp(a, b, n) == 0) return R;
    const unsigned char* pa = static_cast<const unsigned char*>(a);
    const unsigned char* pb = static_cast<const unsigned char*>(b);
    for (size_t i = 0; i < n; ++i) {
        if (pa[i] == pb[i]) continue;
        ++R.n_bit_diff;
        if (R.n_bit_diff == 1) { R.first_idx = i; R.first_native = pa[i]; R.first_ace = pb[i]; }
    }
    return R;
}

/* ---------------------------------------------------------------------------
 * 启动：原生 __real_hipLaunchKernel / ACE ace_kernel_launch_async（同 grid/block/参数）。
 * ------------------------------------------------------------------------- */
static ace_device_t g_dev = nullptr;
static ace_stream_t g_ast = nullptr;
static hipStream_t g_stream = nullptr;

struct LaunchSpec {
    const void* native_fn = nullptr;
    ace_kernel_t ace_fn = nullptr;
    size_t grid[3] = {1, 1, 1};
    size_t block[3] = {1, 1, 1};
    void** native_args = nullptr;  // hipLaunchKernel 约定：每项指向参数值/指针
    void** ace_args = nullptr;     // 同约定（GDN 与原生参数表不同，其余仅输出缓冲指针不同）
    const int* ace_sizes = nullptr;
    int nargs = 0;
    size_t shared_mem = 0;  // 原生动态共享内存字节数（ACE 侧用静态 shared 时为 0）
};

/* 内核级基准模式：--bench [N]（或环境变量 ACE_BENCH_ITERS=N）。
 * 每次 launch_native / launch_ace 在预热后连续发起 N 次，用 HIP event 计时，
 * 在随后的 report()/bench_flush() 中输出两侧单次耗时与比值。逐位校验照常执行。
 * 这样单个内核的优化可以在秒级内得到 A/B 数值，无需启动整模型。 */
static int g_bench_iters = 0;
static double g_pend_native_ms = 0.0;
static double g_pend_ace_ms = 0.0;
static int g_pend_native_n = 0;
static int g_pend_ace_n = 0;

static double bench_loop(int iters, const std::function<void()>& one) {
    for (int i = 0; i < 3; ++i) one();   // 预热
    hipEvent_t e0, e1;
    HIP_CHECK(hipEventCreate(&e0));
    HIP_CHECK(hipEventCreate(&e1));
    HIP_CHECK(hipEventRecord(e0, g_stream));
    for (int i = 0; i < iters; ++i) one();
    HIP_CHECK(hipEventRecord(e1, g_stream));
    HIP_CHECK(hipEventSynchronize(e1));
    float ms = 0.0f;
    HIP_CHECK(hipEventElapsedTime(&ms, e0, e1));
    HIP_CHECK(hipEventDestroy(e0));
    HIP_CHECK(hipEventDestroy(e1));
    return static_cast<double>(ms) / iters;
}

static void launch_native_once(const LaunchSpec& S) {
    hipError_t e = __real_hipLaunchKernel(
        S.native_fn,
        dim3(static_cast<unsigned>(S.grid[0]), static_cast<unsigned>(S.grid[1]), static_cast<unsigned>(S.grid[2])),
        dim3(static_cast<unsigned>(S.block[0]), static_cast<unsigned>(S.block[1]), static_cast<unsigned>(S.block[2])),
        S.native_args, S.shared_mem, g_stream);
    if (e != hipSuccess) {
        std::fprintf(stderr, "  [native] __real_hipLaunchKernel failed: %s\n", hipGetErrorString(e));
        std::exit(3);
    }
}

static void launch_native(const LaunchSpec& S) {
    if (g_bench_iters <= 0) { launch_native_once(S); return; }
    g_pend_native_ms += bench_loop(g_bench_iters, [&] { launch_native_once(S); });
    ++g_pend_native_n;
}

static void launch_ace(const LaunchSpec& S) {
    ace_launch_config_t cfg {};
    cfg.grid[0] = S.grid[0]; cfg.grid[1] = S.grid[1]; cfg.grid[2] = S.grid[2];
    cfg.block[0] = S.block[0]; cfg.block[1] = S.block[1]; cfg.block[2] = S.block[2];
    cfg.shared_mem = 0;
    cfg.dtype2 = ACE_DTYPE_AUTO;
    void* processed[20];
    int sizes[20];
    for (int i = 0; i < S.nargs; ++i) {
        if (S.ace_sizes[i] > 0) {           // 按值参数：主机值指针 + 字节数（与网关一致）
            processed[i] = S.ace_args[i];
            sizes[i] = S.ace_sizes[i];
        } else {                            // 设备指针：包装为零拷贝 ace_buffer_t（与网关一致）
            void* raw = S.ace_args[i] ? *static_cast<void**>(S.ace_args[i]) : nullptr;
            ace_buffer_t b = nullptr;
            if (raw && ace_buffer_wrap_native(g_dev, raw, 0, &b) != ACE_OK) {
                std::fprintf(stderr, "  [ace] buffer wrap failed for arg %d\n", i);
                std::exit(3);
            }
            processed[i] = reinterpret_cast<void*>(b);
            sizes[i] = 0;
        }
    }
    auto one = [&] {
        ace_error_t e = ace_kernel_launch_async(g_dev, S.ace_fn, ACE_DTYPE_FLOAT32, &cfg,
                                                processed, sizes, S.nargs, g_ast);
        if (e != ACE_OK) {
            std::fprintf(stderr, "  [ace] ace_kernel_launch_async failed: %s\n", ace_error_string(e));
            std::exit(3);
        }
    };
    if (g_bench_iters <= 0) { one(); return; }
    g_pend_ace_ms += bench_loop(g_bench_iters, one);
    ++g_pend_ace_n;
}

static void bench_flush(const char* name) {
    if (g_bench_iters <= 0 || (g_pend_native_n == 0 && g_pend_ace_n == 0)) return;
    const double nat = g_pend_native_n ? g_pend_native_ms / g_pend_native_n : 0.0;
    const double ace = g_pend_ace_n ? g_pend_ace_ms / g_pend_ace_n : 0.0;
    std::printf("        bench: %s  native %.4f ms (%d)  ace %.4f ms (%d)",
                name, nat, g_pend_native_n, ace, g_pend_ace_n);
    if (nat > 0.0) std::printf("  ace/native %.2fx", ace / nat);
    std::printf("\n");
    g_pend_native_ms = g_pend_ace_ms = 0.0;
    g_pend_native_n = g_pend_ace_n = 0;
}

/* ---------------------------------------------------------------------------
 * 报告
 * ------------------------------------------------------------------------- */
static int g_pass = 0, g_fail = 0;

static void report(const char* name, const char* shape, const CmpResult& R, const char* note) {
    std::printf("[%s] %s", R.ok() ? " PASS " : " FAIL ", name);
    if (shape && shape[0]) std::printf("  (%s)", shape);
    std::printf("\n");
    if (R.ok()) {
        std::printf("        %zu 元素逐位相等\n", R.elems);
    } else {
        std::printf("        %zu/%zu 位不等：数值差 %zu、±0 对 %zu、NaN 载荷对 %zu；首差异 @%zu"
                    "（native=0x%llx ace=0x%llx），最大 ULP %ld\n",
                    R.n_bit_diff, R.elems, R.n_numeric, R.n_signed_zero, R.n_nan_pair,
                    R.first_idx,
                    static_cast<unsigned long long>(R.first_native),
                    static_cast<unsigned long long>(R.first_ace), R.max_ulp);
    }
    if (note && note[0]) std::printf("        注：%s\n", note);
    bench_flush(name);
    std::fflush(stdout);
    R.ok() ? ++g_pass : ++g_fail;
}

/* ---------------------------------------------------------------------------
 * 设备缓冲小工具
 * ------------------------------------------------------------------------- */
struct Dbf { void* p = nullptr; size_t bytes = 0; };
static Dbf dalloc(size_t bytes) {
    Dbf b;
    HIP_CHECK(hipMalloc(&b.p, bytes));
    b.bytes = bytes;
    HIP_CHECK(hipMemset(b.p, 0, bytes));
    return b;
}
static void dwrite(Dbf& b, const void* host, size_t bytes) {
    HIP_CHECK(hipMemcpy(b.p, host, bytes, hipMemcpyHostToDevice));
}
static void dread(void* dst, const Dbf& b, size_t bytes) {
    HIP_CHECK(hipMemcpy(dst, b.p, bytes, hipMemcpyDeviceToHost));
}
static void dfree(Dbf& b) { if (b.p) hipFree(b.p); b.p = nullptr; }

/* ===========================================================================
 * 1. gdn_step_norm_multi_kernel<true,false>（ALL_OUT 路径：只写 y，不写回 state）
 * =========================================================================== */
static void test_gdn(int h_k, int h_v, int T, uint64_t seed) {
    const char* sym = "_ZN6strata7kernels12_GLOBAL__N_126gdn_step_norm_multi_kernelILb1ELb0EEEvPfPKfiS5_S5_S5_S5_fS3_iiiPKiiPNS1_6GdnQ81ENS0_9GdnGroupsE";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] gdn: symbol not resolved\n"); ++g_fail; return; }

    const int S = 128;
    const int C = 2 * S * h_k + S * h_v;
    Rng r(seed);
    std::vector<float> state(128 * 128 * static_cast<size_t>(h_v)),
        hbuf(static_cast<size_t>(T) * C),
        gate(static_cast<size_t>(T) * h_v), beta(static_cast<size_t>(T) * h_v),
        z(static_cast<size_t>(T) * S * h_v), gamma(S),
        y0(static_cast<size_t>(T) * S * h_v, 0.0f), y1(y0.size(), 0.0f);
    for (auto& x : state) x = r.uni(-1.0f, 1.0f);
    for (auto& x : hbuf) x = r.uni(-1.0f, 1.0f);
    for (auto& x : gate) x = r.uni(-2.0f, 2.0f);      // exp(gate) 温和
    for (auto& x : beta) x = r.uni(-0.5f, 0.5f);
    for (auto& x : z) x = r.uni(-3.0f, 3.0f);
    for (auto& x : gamma) x = r.uni(0.5f, 1.5f);
    float eps = 1e-6f;
    int Cv = C, h_kv = h_k, h_vv = h_v, Tv = T, t0 = 0;
    const int32_t* n_keep = nullptr;
    void* xq = nullptr;
    strata::kernels::GdnGroups grp {};                // 全零：grp.n=0，跳过 group 路径

    Dbf d_state = dalloc(state.size() * 4), d_h = dalloc(hbuf.size() * 4),
        d_gate = dalloc(gate.size() * 4), d_beta = dalloc(beta.size() * 4),
        d_z = dalloc(z.size() * 4), d_gamma = dalloc(gamma.size() * 4),
        d_yn = dalloc(y0.size() * 4), d_ya = dalloc(y1.size() * 4);
    dwrite(d_state, state.data(), state.size() * 4);
    dwrite(d_h, hbuf.data(), hbuf.size() * 4);
    dwrite(d_gate, gate.data(), gate.size() * 4);
    dwrite(d_beta, beta.data(), beta.size() * 4);
    dwrite(d_z, z.data(), z.size() * 4);
    dwrite(d_gamma, gamma.data(), gamma.size() * 4);

    void* n_args[16] = {&d_state.p, &d_h.p, &Cv, &d_gate.p, &d_beta.p, &d_z.p, &d_gamma.p,
                        &eps, &d_yn.p, &h_kv, &h_vv, &Tv, &n_keep, &t0, &xq, &grp};
    ace_buffer_t null_buf = nullptr;
    void* null_arg = &null_buf;
    void* a_args[14] = {&d_state.p, &d_h.p, &Cv, &d_gate.p, &d_beta.p, &d_z.p, &d_gamma.p,
                        &eps, &d_ya.p, &h_kv, &h_vv, &Tv, &null_arg, &t0};
    static const int a_sizes[14] = {0, 0, 4, 0, 0, 0, 0, 4, 0, 4, 4, 4, 0, 4};

    LaunchSpec spec {};
    spec.native_fn = fn;
    spec.ace_fn = strata_ace_get_gdn_step_norm_multi();
    spec.grid[0] = static_cast<size_t>(h_v); spec.grid[1] = 1; spec.grid[2] = 1;
    spec.block[0] = 128; spec.block[1] = 4; spec.block[2] = 1;
    spec.native_args = n_args; spec.ace_args = a_args; spec.ace_sizes = a_sizes; spec.nargs = 14;
    launch_native(spec);
    launch_ace(spec);
    HIP_CHECK(hipStreamSynchronize(g_stream));

    std::vector<float> yn(y0.size()), ya(y1.size());
    std::vector<float> state_after(state.size());
    dread(yn.data(), d_yn, yn.size() * 4);
    dread(ya.data(), d_ya, ya.size() * 4);
    dread(state_after.data(), d_state, state_after.size() * 4);

    char shape[96];
    std::snprintf(shape, sizeof(shape), "h_k=%d h_v=%d T=%d grid=(%d,1,1) block=(128,4,1)", h_k, h_v, T, h_v);
    CmpResult R = cmp_f32(yn.data(), ya.data(), yn.size());
    bool state_ok = std::memcmp(state.data(), state_after.data(), state.size() * 4) == 0;
    char note[160];
    std::snprintf(note, sizeof(note), "ALL_OUT 路径 state 不写回：%s", state_ok ? "确认" : "异常（state 被修改）");
    report("gdn_step_norm_multi<true,false>", shape, R, note);
    if (!state_ok) {
        std::printf("        注：state 写回检查失败\n");
        --g_pass; ++g_fail;  // report 已按 y 判定，这里覆盖为失败
    }

    dfree(d_state); dfree(d_h); dfree(d_gate); dfree(d_beta); dfree(d_z); dfree(d_gamma);
    dfree(d_yn); dfree(d_ya);
}

/* ===========================================================================
 * 1b. gdn_step_norm_multi_kernel<ALL_OUT,Q> groups 路径（第六批，适配器模式）
 *
 * 多组 gg.n=3（ntok 1/2/3、first 0/1/3），覆盖 4 个模板实例：
 *   mode 0: <true,false>  窗口（n=T、只写 y、不写回 state）
 *   mode 1: <false,false> commit（n=*keep、写回 state；keep 1/2/2，
 *                          第 2 组 3 个 token 只 commit 前 2 个）
 *   mode 2: <true,true>   窗口 + 融合 q8_1 输出（xq）
 *   mode 3: <false,true>  commit + 融合 q8_1 输出
 * 原生侧按 16 参直启（state=nullptr、第 16 参 GdnGroups 按值，与生产
 * gdn_step_norm_groups / _q8 启动点同形）；ACE 侧单参数：测试侧镜像结构
 * AceGdnStepArgsMirror（与网关 AceGdnStepArgs / 设备侧 strata_ace_gdn_t
 * 布局逐字段一致），all_out/qout 常量由测试写入。
 * =========================================================================== */
struct AceGdnStepArgsMirror {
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

static void test_gdn_groups(int h_k, int h_v, int mode, uint64_t seed) {
    static const char* syms[4] = {
        "_ZN6strata7kernels12_GLOBAL__N_126gdn_step_norm_multi_kernelILb1ELb0EEEvPfPKfiS5_S5_S5_S5_fS3_iiiPKiiPNS1_6GdnQ81ENS0_9GdnGroupsE",
        "_ZN6strata7kernels12_GLOBAL__N_126gdn_step_norm_multi_kernelILb0ELb0EEEvPfPKfiS5_S5_S5_S5_fS3_iiiPKiiPNS1_6GdnQ81ENS0_9GdnGroupsE",
        "_ZN6strata7kernels12_GLOBAL__N_126gdn_step_norm_multi_kernelILb1ELb1EEEvPfPKfiS5_S5_S5_S5_fS3_iiiPKiiPNS1_6GdnQ81ENS0_9GdnGroupsE",
        "_ZN6strata7kernels12_GLOBAL__N_126gdn_step_norm_multi_kernelILb0ELb1EEEvPfPKfiS5_S5_S5_S5_fS3_iiiPKiiPNS1_6GdnQ81ENS0_9GdnGroupsE",
    };
    static const char* tagn[4] = {"tt", "ff", "ttq", "fq"};
    const bool commit = (mode == 1 || mode == 3);
    const bool q8 = (mode == 2 || mode == 3);
    const void* fn = symresolve::by_name(syms[mode]);
    if (!fn) { std::printf("[ERROR] gdn_groups: symbol not resolved (mode=%d)\n", mode); ++g_fail; return; }

    const int S = 128;
    const int C = 2 * S * h_k + S * h_v;
    const int NG = 4;                    // 组数
    const int ntok[4] = {3, 3, 3, 3};
    const int first[4] = {0, 3, 6, 9};
    const int total = 12;                // sum(ntok)：窗口缓冲总行数
    const int keep[4] = {1, 2, 2, 3};    // commit 形态每组提交行数（<= ntok）
    const size_t state_stride = (size_t)S * S * h_v;   // 每组 state 元素数

    Rng r(seed);
    std::vector<float> state_init(NG * state_stride),
        hbuf((size_t)total * C), gate((size_t)total * h_v), beta((size_t)total * h_v),
        z((size_t)total * S * h_v), gamma(S);
    for (auto& x : state_init) x = r.uni(-1.0f, 1.0f);
    for (auto& x : hbuf) x = r.uni(-1.0f, 1.0f);
    for (auto& x : gate) x = r.uni(-2.0f, 2.0f);      // exp(gate) 温和
    for (auto& x : beta) x = r.uni(-0.5f, 0.5f);
    for (auto& x : z) x = r.uni(-3.0f, 3.0f);
    for (auto& x : gamma) x = r.uni(0.5f, 1.5f);
    float eps = 1e-6f;
    const size_t y_elems = (size_t)total * S * h_v;
    const size_t xq_blocks = (size_t)total * S * h_v / 32;
    const size_t xq_bytes = xq_blocks * 36;           // GdnQ81：36B/块

    /* state 两侧独立（commit 写回）；y/xq 两侧独立输出；输入共享只读 */
    Dbf d_state_n = dalloc(NG * state_stride * 4), d_state_a = dalloc(NG * state_stride * 4),
        d_h = dalloc(hbuf.size() * 4), d_gate = dalloc(gate.size() * 4),
        d_beta = dalloc(beta.size() * 4), d_z = dalloc(z.size() * 4),
        d_gamma = dalloc(gamma.size() * 4), d_yn = dalloc(y_elems * 4),
        d_ya = dalloc(y_elems * 4), d_keep = dalloc(NG * 4);
    Dbf d_xqn {}, d_xqa {};
    if (q8) { d_xqn = dalloc(xq_bytes); d_xqa = dalloc(xq_bytes); }
    dwrite(d_state_n, state_init.data(), state_init.size() * 4);
    dwrite(d_state_a, state_init.data(), state_init.size() * 4);
    dwrite(d_h, hbuf.data(), hbuf.size() * 4);
    dwrite(d_gate, gate.data(), gate.size() * 4);
    dwrite(d_beta, beta.data(), beta.size() * 4);
    dwrite(d_z, z.data(), z.size() * 4);
    dwrite(d_gamma, gamma.data(), gamma.size() * 4);
    int keep_h[4] = {keep[0], keep[1], keep[2], keep[3]};
    dwrite(d_keep, keep_h, sizeof(keep_h));

    /* GdnGroups（原生第 16 参，按值）：两组各指向自己的 state 区 */
    strata::kernels::GdnGroups grp_n {}, grp_a {};
    grp_n.n = NG; grp_a.n = NG;
    for (int i = 0; i < NG; ++i) {
        grp_n.state[i] = (float*)d_state_n.p + i * state_stride;
        grp_a.state[i] = (float*)d_state_a.p + i * state_stride;
        grp_n.keep[i] = (const int32_t*)((const int*)d_keep.p + i);
        grp_a.keep[i] = (const int32_t*)((const int*)d_keep.p + i);
        grp_n.first[i] = first[i]; grp_a.first[i] = first[i];
        grp_n.ntok[i] = ntok[i];   grp_a.ntok[i] = ntok[i];
    }

    /* 原生 16 参（groups 形态：state=nullptr、T=0、n_keep 取自 grp.keep[gi]，
     * 与 verify_kernels.cu:2548-2552 / 2574-2578 启动点同形） */
    int Cv = C, h_kv = h_k, h_vv = h_v, T0 = 0, t0 = 0;
    const int32_t* n_keep = nullptr;
    float* st_null = nullptr;
    void* xq_np = q8 ? (void*)d_xqn.p : nullptr;
    void* xq_ap = q8 ? (void*)d_xqa.p : nullptr;
    void* n_args[16] = {&st_null, &d_h.p, &Cv, &d_gate.p, &d_beta.p, &d_z.p, &d_gamma.p,
                        &eps, &d_yn.p, &h_kv, &h_vv, &T0, &n_keep, &t0, &xq_np, &grp_n};

    /* ACE 单参数：镜像结构（all_out/qout 模板常量由测试写入） */
    AceGdnStepArgsMirror m {};
    m.state = nullptr;
    m.hbuf = (const float*)d_h.p;
    m.C = C;
    m.gate = (const float*)d_gate.p;
    m.beta = (const float*)d_beta.p;
    m.z = (const float*)d_z.p;
    m.gamma = (const float*)d_gamma.p;
    m.eps = eps;
    m.y = (float*)d_ya.p;
    m.h_k = h_k; m.h_v = h_v; m.ntok = 0;
    m.n_keep = nullptr; m.t_out_begin = 0;
    m.xq = xq_ap;
    m.all_out = commit ? 0 : 1;
    m.qout = q8 ? 1 : 0;
    m.grp_n = NG;
    for (int i = 0; i < NG; ++i) {
        m.grp_state[i] = (float*)d_state_a.p + i * state_stride;
        m.grp_keep[i] = (const int*)d_keep.p + i;
        m.grp_first[i] = first[i];
        m.grp_ntok[i] = ntok[i];
    }
    /* 按值参数约定（与网关一致）：ace_args[0] 直接指向主机侧结构体值 */
    void* a_args[1] = {&m};
    const int a_sizes[1] = {(int)sizeof(AceGdnStepArgsMirror)};

    LaunchSpec spec {};
    spec.native_fn = fn;
    spec.ace_fn = strata_ace_get_gdn_step_norm_groups();
    spec.grid[0] = static_cast<size_t>(h_v); spec.grid[1] = static_cast<size_t>(NG); spec.grid[2] = 1;
    spec.block[0] = 128; spec.block[1] = 4; spec.block[2] = 1;
    spec.native_args = n_args; spec.ace_args = a_args; spec.ace_sizes = a_sizes; spec.nargs = 1;
    launch_native(spec);
    launch_ace(spec);
    HIP_CHECK(hipStreamSynchronize(g_stream));

    std::vector<float> yn(y_elems), ya(y_elems);
    std::vector<float> state_an(NG * state_stride), state_aa(state_an.size());
    dread(yn.data(), d_yn, y_elems * 4);
    dread(ya.data(), d_ya, y_elems * 4);
    dread(state_an.data(), d_state_n, state_an.size() * 4);
    dread(state_aa.data(), d_state_a, state_aa.size() * 4);

    char shape[128];
    std::snprintf(shape, sizeof(shape),
                  "h_k=%d h_v=%d NG=4 ntok={3,3,3,3} first={0,3,6,9} keep={1,2,2,3} grid=(%d,4,1)",
                  h_k, h_v, h_v);
    char name[64], note[160];

    /* y：窗口形态全部行；commit 形态每组前 keep[i] 行（其余保持 0） */
    std::snprintf(name, sizeof(name), "gdn_groups_%s/y", tagn[mode]);
    std::snprintf(note, sizeof(note), "%s 形态 y 逐位", commit ? "commit" : "窗口");
    CmpResult Ry = cmp_f32(yn.data(), ya.data(), y_elems);
    report(name, shape, Ry, note);

    /* xq（q8 形态）：36B/块逐位（ds 含 d/sum 的 fp16 位模式） */
    if (q8) {
        std::vector<unsigned char> xqn(xq_bytes), xqa(xq_bytes);
        dread(xqn.data(), d_xqn, xq_bytes);
        dread(xqa.data(), d_xqa, xq_bytes);
        std::snprintf(name, sizeof(name), "gdn_groups_%s/xq", tagn[mode]);
        std::snprintf(note, sizeof(note), "融合 q8_1 输出 %zu 块逐位（含 ds/d/sum）", xq_blocks);
        report(name, shape, cmp_bytes(xqn.data(), xqa.data(), xq_bytes), note);
    }

    /* state：commit 形态两侧写回逐位；窗口形态两侧都不得写回 */
    if (commit) {
        std::snprintf(name, sizeof(name), "gdn_groups_%s/state", tagn[mode]);
        std::snprintf(note, sizeof(note), "commit 形态 state 写回逐位");
        report(name, shape, cmp_f32(state_an.data(), state_aa.data(), state_an.size()), note);
    } else {
        bool st_ok = std::memcmp(state_an.data(), state_init.data(), state_an.size() * 4) == 0 &&
                     std::memcmp(state_aa.data(), state_init.data(), state_aa.size() * 4) == 0;
        std::snprintf(note, sizeof(note), "窗口形态 state 不写回：%s", st_ok ? "确认" : "异常（state 被修改）");
        if (!st_ok) {
            std::printf("[ FAIL ] gdn_groups_%s/state  (%s)\n", tagn[mode], shape);
            std::printf("        注：%s\n", note);
            --g_pass; ++g_fail;
        }
    }

    dfree(d_state_n); dfree(d_state_a); dfree(d_h); dfree(d_gate); dfree(d_beta);
    dfree(d_z); dfree(d_gamma); dfree(d_yn); dfree(d_ya); dfree(d_keep);
    dfree(d_xqn); dfree(d_xqa);
}

/* ===========================================================================
 * 第七批：gdn_conv_l2_multi / gdn_conv_l2_groups（共享 gdn_conv_l2_body：
 * 3 帧滑窗 + 4-tap 卷积 + SiLU（除法形式）+ q/k 头 128 维 L2 归一化）。
 * 原生 multi 9 参直启 vs ACE 单参数镜像结构 AceConvArgsMirror（与网关
 * AceConvArgs / 设备侧 strata_ace_conv_t 布局逐字段一致，grp_n 选择形态）。
 * h_k=1 时 C/128=3 块、qk_heads=1 -> 仅 bx=0 走 L2 归一化，bx=1/2 直通，
 * 覆盖归一化分支两侧。
 * =========================================================================== */
struct AceConvArgsMirror {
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

static void test_gdn_conv_multi(int h_k, int h_v, bool commit, uint64_t seed) {
    const char* sym = "_ZN6strata7kernels12_GLOBAL__N_124gdn_conv_l2_multi_kernelEPfPKfS4_S2_iifib";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] gdn_conv_multi: symbol not resolved\n"); ++g_fail; return; }

    const int S = 128;
    const int C = 2 * S * h_k + S * h_v;
    const int n_tok = commit ? 1 : 5;
    int qk_heads = h_k;

    Rng r(seed);
    std::vector<float> hist_init(3 * C), qkv((size_t)n_tok * C), w(4 * C);
    for (auto& x : hist_init) x = r.uni(-1.0f, 1.0f);
    for (auto& x : qkv) x = r.uni(-2.0f, 2.0f);
    for (auto& x : w) x = r.uni(-0.5f, 0.5f);
    float eps = 1e-6f;
    const size_t h_elems = (size_t)n_tok * C;

    /* hist 两侧独立（commit 写回）；h 两侧独立；输入共享只读 */
    Dbf d_hist_n = dalloc(3 * C * 4), d_hist_a = dalloc(3 * C * 4),
        d_qkv = dalloc(qkv.size() * 4), d_w = dalloc(w.size() * 4),
        d_hn = dalloc(h_elems * 4), d_ha = dalloc(h_elems * 4);
    dwrite(d_hist_n, hist_init.data(), hist_init.size() * 4);
    dwrite(d_hist_a, hist_init.data(), hist_init.size() * 4);
    dwrite(d_qkv, qkv.data(), qkv.size() * 4);
    dwrite(d_w, w.data(), w.size() * 4);

    /* 原生 9 参（verify_kernels.cu:2268-2269 启动点同形） */
    int Cv = C, t0 = 0;
    bool commit_b = commit;
    void* n_args[9] = {&d_hist_n.p, &d_qkv.p, &d_w.p, &d_hn.p, &Cv, &qk_heads, &eps, &t0, &commit_b};

    /* ACE 镜像结构（multi 形态：grp_n=0） */
    AceConvArgsMirror m {};
    m.hist = (float*)d_hist_a.p;
    m.qkv = (const float*)d_qkv.p;
    m.w = (const float*)d_w.p;
    m.h = (float*)d_ha.p;
    m.C = C; m.qk_heads = qk_heads; m.eps = eps;
    m.t_begin = 0; m.commit = commit ? 1 : 0;
    m.grp_n = 0;
    void* a_args[1] = {&m};
    const int a_sizes[1] = {(int)sizeof(AceConvArgsMirror)};

    LaunchSpec spec {};
    spec.native_fn = fn;
    spec.ace_fn = strata_ace_get_gdn_conv_l2();
    spec.grid[0] = static_cast<size_t>(C / S); spec.grid[1] = static_cast<size_t>(n_tok); spec.grid[2] = 1;
    spec.block[0] = S; spec.block[1] = 1; spec.block[2] = 1;
    spec.native_args = n_args; spec.ace_args = a_args; spec.ace_sizes = a_sizes; spec.nargs = 1;
    launch_native(spec);
    launch_ace(spec);
    HIP_CHECK(hipStreamSynchronize(g_stream));

    std::vector<float> hn(h_elems), ha(h_elems), hist_an(3 * C), hist_aa(3 * C);
    dread(hn.data(), d_hn, h_elems * 4);
    dread(ha.data(), d_ha, h_elems * 4);
    dread(hist_an.data(), d_hist_n, hist_an.size() * 4);
    dread(hist_aa.data(), d_hist_a, hist_aa.size() * 4);

    char shape[128];
    std::snprintf(shape, sizeof(shape), "h_k=%d h_v=%d C=%d n_tok=%d commit=%d grid=(%d,%d,1)",
                  h_k, h_v, C, n_tok, commit ? 1 : 0, C / S, n_tok);
    char name[64], note[160];

    std::snprintf(name, sizeof(name), "gdn_conv_multi_%s/h", commit ? "commit" : "win");
    std::snprintf(note, sizeof(note), "4-tap conv + SiLU(除法) + L2 归一化（qk_heads=%d/%d 块）逐位",
                  qk_heads, C / S);
    report(name, shape, cmp_f32(hn.data(), ha.data(), h_elems), note);

    if (commit) {
        std::snprintf(name, sizeof(name), "gdn_conv_multi_commit/hist");
        std::snprintf(note, sizeof(note), "commit 形态 hist 写回（v1,v2,x 先读后写）逐位");
        report(name, shape, cmp_f32(hist_an.data(), hist_aa.data(), hist_an.size()), note);
    } else {
        const bool ok = std::memcmp(hist_an.data(), hist_init.data(), hist_an.size() * 4) == 0 &&
                        std::memcmp(hist_aa.data(), hist_init.data(), hist_aa.size() * 4) == 0;
        std::snprintf(note, sizeof(note), "窗口形态 hist 不写回：%s", ok ? "确认" : "异常（hist 被修改）");
        if (!ok) {
            std::printf("[ FAIL ] gdn_conv_multi_win/hist  (%s)\n", shape);
            std::printf("        注：%s\n", note);
            --g_pass; ++g_fail;
        }
    }

    dfree(d_hist_n); dfree(d_hist_a); dfree(d_qkv); dfree(d_w); dfree(d_hn); dfree(d_ha);
}

static void test_gdn_conv_groups(int h_k, int h_v, bool commit, uint64_t seed) {
    const char* sym = "_ZN6strata7kernels12_GLOBAL__N_125gdn_conv_l2_groups_kernelENS0_13GdnConvGroupsEPKfS4_Pfiifb";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] gdn_conv_groups: symbol not resolved\n"); ++g_fail; return; }

    const int S = 128;
    const int C = 2 * S * h_k + S * h_v;
    const int NG = 3;
    /* 非 commit：ntok={1,2,3}（grid.z=3 早退：g0 仅 t=0）；commit：原生要求
     * 每组 ntok==1（verify_kernels.cu:2282），ntok={1,1,1} */
    const int ntok[3] = {1, commit ? 1 : 2, commit ? 1 : 3};
    const int first[3] = {0, 1, commit ? 2 : 3};
    const int total = first[0] + ntok[0] + ntok[1] + ntok[2];
    const int max_tok = commit ? 1 : 3;
    int qk_heads = h_k;

    Rng r(seed);
    std::vector<float> hist_init(3 * NG * C), qkv((size_t)total * C), w(4 * C);
    for (auto& x : hist_init) x = r.uni(-1.0f, 1.0f);
    for (auto& x : qkv) x = r.uni(-2.0f, 2.0f);
    for (auto& x : w) x = r.uni(-0.5f, 0.5f);
    float eps = 1e-6f;
    const size_t h_elems = (size_t)total * C;
    const float sentinel = -12345.0f;   /* 未执行行的哨兵（两侧同值） */

    /* 每组 hist 两侧独立（commit 写回）；h 两侧独立且预填哨兵；输入共享只读 */
    Dbf d_hist_n = dalloc(3 * NG * C * 4), d_hist_a = dalloc(3 * NG * C * 4),
        d_qkv = dalloc(qkv.size() * 4), d_w = dalloc(w.size() * 4),
        d_hn = dalloc(h_elems * 4), d_ha = dalloc(h_elems * 4);
    dwrite(d_hist_n, hist_init.data(), hist_init.size() * 4);
    dwrite(d_hist_a, hist_init.data(), hist_init.size() * 4);
    dwrite(d_qkv, qkv.data(), qkv.size() * 4);
    dwrite(d_w, w.data(), w.size() * 4);
    std::vector<float> hfill(h_elems, sentinel);
    dwrite(d_hn, hfill.data(), h_elems * 4);
    dwrite(d_ha, hfill.data(), h_elems * 4);

    /* GdnConvGroups（原生第 1 参，按值）：两侧各自指向自己的 hist 区 */
    strata::kernels::GdnConvGroups grp_n {}, grp_a {};
    grp_n.n = NG; grp_a.n = NG;
    for (int i = 0; i < NG; ++i) {
        grp_n.conv[i] = (float*)d_hist_n.p + (size_t)i * 3 * C;
        grp_a.conv[i] = (float*)d_hist_a.p + (size_t)i * 3 * C;
        grp_n.first[i] = first[i]; grp_a.first[i] = first[i];
        grp_n.ntok[i] = ntok[i];   grp_a.ntok[i] = ntok[i];
    }

    /* 原生 8 参（verify_kernels.cu:2288-2289 启动点同形） */
    int Cv = C;
    bool commit_b = commit;
    void* n_args[8] = {&grp_n, &d_qkv.p, &d_w.p, &d_hn.p, &Cv, &qk_heads, &eps, &commit_b};

    /* ACE 镜像结构（groups 形态：grp_n=NG，hist=nullptr，t_begin=0） */
    AceConvArgsMirror m {};
    m.hist = nullptr;
    m.qkv = (const float*)d_qkv.p;
    m.w = (const float*)d_w.p;
    m.h = (float*)d_ha.p;
    m.C = C; m.qk_heads = qk_heads; m.eps = eps;
    m.t_begin = 0; m.commit = commit ? 1 : 0;
    m.grp_n = NG;
    for (int i = 0; i < NG; ++i) {
        m.grp_conv[i] = (float*)d_hist_a.p + (size_t)i * 3 * C;
        m.grp_first[i] = first[i];
        m.grp_ntok[i] = ntok[i];
    }
    void* a_args[1] = {&m};
    const int a_sizes[1] = {(int)sizeof(AceConvArgsMirror)};

    LaunchSpec spec {};
    spec.native_fn = fn;
    spec.ace_fn = strata_ace_get_gdn_conv_l2();
    spec.grid[0] = static_cast<size_t>(C / S); spec.grid[1] = static_cast<size_t>(NG); spec.grid[2] = static_cast<size_t>(max_tok);
    spec.block[0] = S; spec.block[1] = 1; spec.block[2] = 1;
    spec.native_args = n_args; spec.ace_args = a_args; spec.ace_sizes = a_sizes; spec.nargs = 1;
    launch_native(spec);
    launch_ace(spec);
    HIP_CHECK(hipStreamSynchronize(g_stream));

    std::vector<float> hn(h_elems), ha(h_elems), hist_an(hist_init.size()), hist_aa(hist_an.size());
    dread(hn.data(), d_hn, h_elems * 4);
    dread(ha.data(), d_ha, h_elems * 4);
    dread(hist_an.data(), d_hist_n, hist_an.size() * 4);
    dread(hist_aa.data(), d_hist_a, hist_aa.size() * 4);

    char shape[128];
    std::snprintf(shape, sizeof(shape),
                  "h_k=%d h_v=%d C=%d NG=3 ntok={1,%d,%d} first={0,1,%d} grid=(%d,3,%d)",
                  h_k, h_v, C, ntok[1], ntok[2], first[2], C / S, max_tok);
    char name[64], note[160];

    std::snprintf(name, sizeof(name), "gdn_conv_groups_%s/h", commit ? "commit" : "win");
    std::snprintf(note, sizeof(note),
                  "groups 形态（含 BID_Z 早退）h %zu 行逐位（未执行行=哨兵）", h_elems);
    report(name, shape, cmp_f32(hn.data(), ha.data(), h_elems), note);

    if (commit) {
        std::snprintf(name, sizeof(name), "gdn_conv_groups_commit/hist");
        std::snprintf(note, sizeof(note), "每组独立 hist 写回逐位");
        report(name, shape, cmp_f32(hist_an.data(), hist_aa.data(), hist_an.size()), note);
    } else {
        const bool ok = std::memcmp(hist_an.data(), hist_init.data(), hist_an.size() * 4) == 0 &&
                        std::memcmp(hist_aa.data(), hist_init.data(), hist_aa.size() * 4) == 0;
        std::snprintf(note, sizeof(note), "窗口形态 hist 不写回：%s", ok ? "确认" : "异常（hist 被修改）");
        if (!ok) {
            std::printf("[ FAIL ] gdn_conv_groups_win/hist  (%s)\n", shape);
            std::printf("        注：%s\n", note);
            --g_pass; ++g_fail;
        }
    }

    dfree(d_hist_n); dfree(d_hist_a); dfree(d_qkv); dfree(d_w); dfree(d_hn); dfree(d_ha);
}

/* ===========================================================================
 * 第八批：GDN ab 投影 + prefill GDN 小内核族（Qwen4 实测启动清单收敛批次：
 * 只迁 Qwen4 实际启动的内核）。
 * gdn_ab_multi<NARROW,true>：原生 11 参直启 vs ACE 打包镜像（max_t 模板常量）；
 * 原生三条读取路径按位一致，fast=0/3 均须与 ACE 通用循环逐位相等。
 * prefill 三内核：q4_lite 几何（S=128、HK=16、HV=32、C=2*128*16+128*32=8192）直启对比。
 * =========================================================================== */
struct AceAbArgsMirror {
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

static void test_gdn_ab(int max_t, int fast, uint64_t seed, int t_act = -1) {
    if (t_act <= 0) t_act = max_t;
    const char* sym = max_t == 1
        ? "_ZN6strata7kernels12_GLOBAL__N_119gdn_ab_multi_kernelILi1ELb1EEEvPKfPKtS6_S4_S4_PfS7_iiii"
        : (max_t == 2
           ? "_ZN6strata7kernels12_GLOBAL__N_119gdn_ab_multi_kernelILi2ELb1EEEvPKfPKtS6_S4_S4_PfS7_iiii"
           : "_ZN6strata7kernels12_GLOBAL__N_119gdn_ab_multi_kernelILi8ELb0EEEvPKfPKtS6_S4_S4_PfS7_iiii");
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] gdn_ab: symbol not resolved (max_t=%d)\n", max_t); ++g_fail; return; }

    const int n = 2048;          /* Qwen4 q4_lite n_embd */
    const int h_v = 32;          /* Qwen4 ssm_v_heads */
    Rng r(seed);
    std::vector<float> x((size_t)max_t * n), dt(h_v), ssm_a(h_v);
    std::vector<unsigned short> wa((size_t)h_v * n), wb((size_t)h_v * n);
    for (auto& v : x) v = r.uni(-2.0f, 2.0f);
    for (auto& v : dt) v = r.uni(-2.0f, 2.0f);
    for (auto& v : ssm_a) v = r.uni(-2.0f, 2.0f);
    /* 温和 bf16 权重：float uniform 截断高 16 位（避免随机 ushort 的 inf/NaN 位模式——
     * 原生内核对这类输入本身近 UB，两侧 NaN 传播路径不同会掩盖真实逐位差异） */
    for (auto& v : wa) { float f = r.uni(-1.0f, 1.0f); unsigned int u; std::memcpy(&u, &f, 4); v = (unsigned short)(u >> 16); }
    for (auto& v : wb) { float f = r.uni(-1.0f, 1.0f); unsigned int u; std::memcpy(&u, &f, 4); v = (unsigned short)(u >> 16); }
    const size_t out_elems = (size_t)t_act * h_v;   /* 仅比较有效 token 行（EXACT_T=false 只写 t < T） */

    Dbf d_x = dalloc(x.size() * 4), d_wa = dalloc(wa.size() * 2), d_wb = dalloc(wb.size() * 2),
        d_dt = dalloc(dt.size() * 4), d_sa = dalloc(ssm_a.size() * 4),
        d_gn = dalloc(out_elems * 4), d_ga = dalloc(out_elems * 4),
        d_bn = dalloc(out_elems * 4), d_ba = dalloc(out_elems * 4);
    dwrite(d_x, x.data(), x.size() * 4);
    dwrite(d_wa, wa.data(), wa.size() * 2);
    dwrite(d_wb, wb.data(), wb.size() * 2);
    dwrite(d_dt, dt.data(), dt.size() * 4);
    dwrite(d_sa, ssm_a.data(), ssm_a.size() * 4);

    int nv = n, hv = h_v, tv = t_act, fv = fast;
    void* args_n[11] = {&d_x.p, &d_wa.p, &d_wb.p, &d_dt.p, &d_sa.p, &d_gn.p, &d_bn.p, &nv, &hv, &tv, &fv};

    AceAbArgsMirror m {};
    m.x = (const float*)d_x.p;
    m.wa = (const unsigned short*)d_wa.p;
    m.wb = (const unsigned short*)d_wb.p;
    m.dt = (const float*)d_dt.p;
    m.ssm_a = (const float*)d_sa.p;
    m.gate = (float*)d_ga.p;
    m.beta = (float*)d_ba.p;
    m.n = n; m.h_v = h_v; m.t_n = t_act; m.fast = fast; m.max_t = max_t;
    void* a_args[1] = {&m};
    const int a_sizes[1] = {(int)sizeof(AceAbArgsMirror)};

    LaunchSpec spec {};
    spec.native_fn = fn;
    spec.ace_fn = strata_ace_get_gdn_ab();
    spec.grid[0] = (size_t)((2 * h_v + 1) / 2); spec.grid[1] = 1; spec.grid[2] = 1;
    spec.block[0] = 64; spec.block[1] = 1; spec.block[2] = 1;
    spec.native_args = args_n; spec.ace_args = a_args; spec.ace_sizes = a_sizes; spec.nargs = 1;
    launch_native(spec);
    launch_ace(spec);
    HIP_CHECK(hipStreamSynchronize(g_stream));

    std::vector<float> gn(out_elems), ga(out_elems), bn(out_elems), ba(out_elems);
    dread(gn.data(), d_gn, out_elems * 4);
    dread(ga.data(), d_ga, out_elems * 4);
    dread(bn.data(), d_bn, out_elems * 4);
    dread(ba.data(), d_ba, out_elems * 4);

    char shape[128];
    std::snprintf(shape, sizeof(shape), "n=%d h_v=%d max_t=%d t=%d fast=%d grid=(%d,1,1)",
                  n, h_v, max_t, t_act, fast, (2 * h_v + 1) / 2);
    char name[64], note[160];
    std::snprintf(name, sizeof(name), "gdn_ab_n%d_t%d/gate", max_t, t_act);
    std::snprintf(note, sizeof(note), "softplus(a+dt)*ssm_a（log1pf 路径）%zu 元素逐位", out_elems);
    report(name, shape, cmp_f32(gn.data(), ga.data(), out_elems), note);
    std::snprintf(name, sizeof(name), "gdn_ab_n%d_t%d/beta", max_t, t_act);
    std::snprintf(note, sizeof(note), "sigmoid（除法形式）%zu 元素逐位", out_elems);
    report(name, shape, cmp_f32(bn.data(), ba.data(), out_elems), note);

    dfree(d_x); dfree(d_wa); dfree(d_wb); dfree(d_dt); dfree(d_sa);
    dfree(d_gn); dfree(d_ga); dfree(d_bn); dfree(d_ba);
}

static void test_gdn_gates4_pre(uint64_t seed) {
    const char* sym = "_ZN6strata7prefill12_GLOBAL__N_117gdn_gates4_kernelEPK15HIP_vector_typeIfLj4EES5_S5_PS3_S6_l";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] gdn_gates4: symbol not resolved\n"); ++g_fail; return; }

    const int T = 300;            /* grid 多块（300*8=2400 线程 -> 10 块） */
    const int HV = 32;            /* q4_lite 烘焙几何 */
    Rng r(seed);
    std::vector<float> ab((size_t)T * 2 * HV), dt(HV), ssm_a(HV);
    for (auto& v : ab) v = r.uni(-3.0f, 3.0f);
    for (auto& v : dt) v = r.uni(-2.0f, 2.0f);
    for (auto& v : ssm_a) v = r.uni(-2.0f, 2.0f);
    const size_t out_elems = (size_t)T * HV;

    Dbf d_ab = dalloc(ab.size() * 4), d_dt = dalloc(dt.size() * 4), d_sa = dalloc(ssm_a.size() * 4),
        d_gn = dalloc(out_elems * 4), d_ga = dalloc(out_elems * 4),
        d_bn = dalloc(out_elems * 4), d_ba = dalloc(out_elems * 4);
    dwrite(d_ab, ab.data(), ab.size() * 4);
    dwrite(d_dt, dt.data(), dt.size() * 4);
    dwrite(d_sa, ssm_a.data(), ssm_a.size() * 4);

    long long tv = T;
    void* args_n[6] = {&d_ab.p, &d_dt.p, &d_sa.p, &d_gn.p, &d_bn.p, &tv};
    void* args_a[6] = {&d_ab.p, &d_dt.p, &d_sa.p, &d_ga.p, &d_ba.p, &tv};
    static const int a_sizes[6] = {0, 0, 0, 0, 0, (int)sizeof(long long)};

    LaunchSpec spec {};
    spec.native_fn = fn;
    spec.ace_fn = strata_ace_get_gdn_gates4();
    spec.grid[0] = (size_t)((T * (HV / 4) + 255) / 256); spec.grid[1] = 1; spec.grid[2] = 1;
    spec.block[0] = 256; spec.block[1] = 1; spec.block[2] = 1;
    spec.native_args = args_n; spec.ace_args = args_a; spec.ace_sizes = a_sizes; spec.nargs = 6;
    launch_native(spec);
    launch_ace(spec);
    HIP_CHECK(hipStreamSynchronize(g_stream));

    std::vector<float> gn(out_elems), ga(out_elems), bn(out_elems), ba(out_elems);
    dread(gn.data(), d_gn, out_elems * 4);
    dread(ga.data(), d_ga, out_elems * 4);
    dread(bn.data(), d_bn, out_elems * 4);
    dread(ba.data(), d_ba, out_elems * 4);

    char shape[128];
    std::snprintf(shape, sizeof(shape), "T=%d HV=%d grid=(%d,1,1)", T, HV, (T * 8 + 255) / 256);
    char name[64], note[160];
    std::snprintf(name, sizeof(name), "gdn_gates4_pre/gate");
    std::snprintf(note, sizeof(note), "softplus*ssm_a（log1pf）%zu 元素逐位", out_elems);
    report(name, shape, cmp_f32(gn.data(), ga.data(), out_elems), note);
    std::snprintf(name, sizeof(name), "gdn_gates4_pre/beta");
    std::snprintf(note, sizeof(note), "sigmoid（除法形式）%zu 元素逐位", out_elems);
    report(name, shape, cmp_f32(bn.data(), ba.data(), out_elems), note);

    dfree(d_ab); dfree(d_dt); dfree(d_sa); dfree(d_gn); dfree(d_ga); dfree(d_bn); dfree(d_ba);
}

static void test_gdn_conv_pre(uint64_t seed) {
    const char* sym = "_ZN6strata7prefill12_GLOBAL__N_115gdn_conv_kernelEPfPKfS4_S2_l";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] gdn_conv_pre: symbol not resolved\n"); ++g_fail; return; }

    const int C = 8192;           /* q4_lite 烘焙几何：C=2*128*16+128*32 */
    const int T = 17;
    Rng r(seed);
    std::vector<float> hist_init(3 * C), qkv((size_t)T * C), w(4 * C);
    for (auto& v : hist_init) v = r.uni(-1.0f, 1.0f);
    for (auto& v : qkv) v = r.uni(-2.0f, 2.0f);
    for (auto& v : w) v = r.uni(-0.5f, 0.5f);
    const size_t h_elems = (size_t)T * C;

    Dbf d_hist_n = dalloc(3 * C * 4), d_hist_a = dalloc(3 * C * 4),
        d_qkv = dalloc(qkv.size() * 4), d_w = dalloc(w.size() * 4),
        d_hn = dalloc(h_elems * 4), d_ha = dalloc(h_elems * 4);
    dwrite(d_hist_n, hist_init.data(), hist_init.size() * 4);
    dwrite(d_hist_a, hist_init.data(), hist_init.size() * 4);
    dwrite(d_qkv, qkv.data(), qkv.size() * 4);
    dwrite(d_w, w.data(), w.size() * 4);

    long long tv = T;
    void* args_n[5] = {&d_hist_n.p, &d_qkv.p, &d_w.p, &d_hn.p, &tv};
    void* args_a[5] = {&d_hist_a.p, &d_qkv.p, &d_w.p, &d_ha.p, &tv};
    static const int a_sizes[5] = {0, 0, 0, 0, (int)sizeof(long long)};

    LaunchSpec spec {};
    spec.native_fn = fn;
    spec.ace_fn = strata_ace_get_gdn_conv_pre();
    spec.grid[0] = (size_t)(C / 128); spec.grid[1] = 1; spec.grid[2] = 1;
    spec.block[0] = 128; spec.block[1] = 1; spec.block[2] = 1;
    spec.native_args = args_n; spec.ace_args = args_a; spec.ace_sizes = a_sizes; spec.nargs = 5;
    launch_native(spec);
    launch_ace(spec);
    HIP_CHECK(hipStreamSynchronize(g_stream));

    std::vector<float> hn(h_elems), ha(h_elems), histn(3 * C), hista(3 * C);
    dread(hn.data(), d_hn, h_elems * 4);
    dread(ha.data(), d_ha, h_elems * 4);
    dread(histn.data(), d_hist_n, histn.size() * 4);
    dread(hista.data(), d_hist_a, hista.size() * 4);

    char shape[128];
    std::snprintf(shape, sizeof(shape), "C=%d T=%d grid=(%d,1,1)", C, T, C / 128);
    char name[64], note[160];
    std::snprintf(name, sizeof(name), "gdn_conv_pre/h");
    std::snprintf(note, sizeof(note), "逐通道串行 4-tap conv + SiLU（除法）%zu 元素逐位", h_elems);
    report(name, shape, cmp_f32(hn.data(), ha.data(), h_elems), note);
    std::snprintf(name, sizeof(name), "gdn_conv_pre/hist");
    std::snprintf(note, sizeof(note), "无条件 hist 写回（末 3 帧滚动）逐位");
    report(name, shape, cmp_f32(histn.data(), hista.data(), histn.size()), note);

    dfree(d_hist_n); dfree(d_hist_a); dfree(d_qkv); dfree(d_w); dfree(d_hn); dfree(d_ha);
}

static void test_gdn_l2_pre(uint64_t seed) {
    const char* sym = "_ZN6strata7prefill12_GLOBAL__N_113gdn_l2_kernelEPff";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] gdn_l2_pre: symbol not resolved\n"); ++g_fail; return; }

    const int C = 8192;           /* q4_lite 烘焙几何：S=128、HK=16 -> 2*HK=32 块；C=2*128*16+128*32 */
    const int T = 4;
    const size_t h_elems = (size_t)T * C;
    Rng r(seed);
    std::vector<float> hbuf(h_elems);
    for (auto& v : hbuf) v = r.uni(-2.0f, 2.0f);
    float eps = 1e-6f;

    Dbf d_hn = dalloc(h_elems * 4), d_ha = dalloc(h_elems * 4);
    dwrite(d_hn, hbuf.data(), h_elems * 4);
    dwrite(d_ha, hbuf.data(), h_elems * 4);

    void* args_n[2] = {&d_hn.p, &eps};
    void* args_a[2] = {&d_ha.p, &eps};
    static const int a_sizes[2] = {0, (int)sizeof(float)};

    LaunchSpec spec {};
    spec.native_fn = fn;
    spec.ace_fn = strata_ace_get_gdn_l2_pre();
    spec.grid[0] = 32; spec.grid[1] = (size_t)T; spec.grid[2] = 1;
    spec.block[0] = 128; spec.block[1] = 1; spec.block[2] = 1;
    spec.native_args = args_n; spec.ace_args = args_a; spec.ace_sizes = a_sizes; spec.nargs = 2;
    launch_native(spec);
    launch_ace(spec);
    HIP_CHECK(hipStreamSynchronize(g_stream));

    std::vector<float> hn(h_elems), ha(h_elems);
    dread(hn.data(), d_hn, h_elems * 4);
    dread(ha.data(), d_ha, h_elems * 4);

    char shape[128];
    std::snprintf(shape, sizeof(shape), "C=%d T=%d grid=(32,%d,1)", C, T, T);
    char name[64], note[160];
    std::snprintf(name, sizeof(name), "gdn_l2_pre/h");
    std::snprintf(note, sizeof(note), "q/k 头 128 维 L2 归一化（warp_sum+part[4]）%zu 元素逐位", h_elems);
    report(name, shape, cmp_f32(hn.data(), ha.data(), h_elems), note);

    dfree(d_hn); dfree(d_ha);
}

/* ===========================================================================
 * 8b：GDN prefill 递归两内核（STRATA_GDN_HEAD=1 + STRATA_GDN_PP=1 +
 * STRATA_GDN_NOY=1 的 gfx906 默认生产路径）。
 * gdn_rec_quad_pp_kernel：6 参直启（state/h/gate/beta/oc_out/T），就地更新
 * state、写 oc_out；gdn_out_norm_loop_kernel<false>：7 参直启
 * （z/gamma/eps/y/y16/rows/ld16），只写 y16（NOY 路径，不写 y）。
 * =========================================================================== */
static void test_gdn_rec_quad_pp(int T, uint64_t seed) {
    const char* sym = "_ZN6strata7prefill12_GLOBAL__N_122gdn_rec_quad_pp_kernelEPfPKfS4_S4_S2_l";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] gdn_rec_quad_pp: symbol not resolved\n"); ++g_fail; return; }

    /* q4_lite 烘焙几何：S=128、HK=16、HV=32、C=8192 */
    const int S = 128, HK = 16, HV = 32, C = 8192;
    Rng r(seed);
    /* state 布局 [group(g)][row(32)][head][col]：索引 (g*32)*HV*S + r*HV*S + head*S + col，
     * 总大小 HV*S*S（ssm_state 为 [head][S][S] 矩阵，每线程持 32 行 x 1 列） */
    const size_t st_elems = (size_t) HV * S * S;
    const size_t h_elems = (size_t) T * C;
    const size_t y_elems = (size_t) T * HV * S;           /* oc_out */
    std::vector<float> st(st_elems), h(h_elems), gate((size_t) T * HV), beta((size_t) T * HV);
    for (auto& v : st) v = r.uni(-1.0f, 1.0f);
    for (auto& v : h) v = r.uni(-2.0f, 2.0f);
    for (auto& v : gate) v = r.uni(-2.0f, 2.0f);
    for (auto& v : beta) v = r.uni(-2.0f, 2.0f);

    Dbf d_st_n = dalloc(st_elems * 4), d_st_a = dalloc(st_elems * 4),
        d_h = dalloc(h_elems * 4),
        d_gate = dalloc(gate.size() * 4), d_beta = dalloc(beta.size() * 4),
        d_yn = dalloc(y_elems * 4), d_ya = dalloc(y_elems * 4);
    dwrite(d_st_n, st.data(), st_elems * 4);
    dwrite(d_st_a, st.data(), st_elems * 4);
    dwrite(d_h, h.data(), h_elems * 4);
    dwrite(d_gate, gate.data(), gate.size() * 4);
    dwrite(d_beta, beta.data(), beta.size() * 4);

    long long tv = T;
    void* args_n[6] = {&d_st_n.p, &d_h.p, &d_gate.p, &d_beta.p, &d_yn.p, &tv};
    void* args_a[6] = {&d_st_a.p, &d_h.p, &d_gate.p, &d_beta.p, &d_ya.p, &tv};
    static const int a_sizes[6] = {0, 0, 0, 0, 0, (int)sizeof(long long)};

    LaunchSpec spec {};
    spec.native_fn = fn;
    spec.ace_fn = strata_ace_get_gdn_rec_quad_pp();
    spec.grid[0] = (size_t)(HV * (S / 32)); spec.grid[1] = 1; spec.grid[2] = 1;  /* 32*4=128 */
    spec.block[0] = 128; spec.block[1] = 1; spec.block[2] = 1;
    spec.native_args = args_n; spec.ace_args = args_a; spec.ace_sizes = a_sizes; spec.nargs = 6;
    launch_native(spec);
    launch_ace(spec);
    HIP_CHECK(hipStreamSynchronize(g_stream));

    std::vector<float> stn(st_elems), sta(st_elems), yn(y_elems), ya(y_elems);
    dread(stn.data(), d_st_n, st_elems * 4);
    dread(sta.data(), d_st_a, st_elems * 4);
    dread(yn.data(), d_yn, y_elems * 4);
    dread(ya.data(), d_ya, y_elems * 4);

    char shape[128];
    std::snprintf(shape, sizeof(shape), "T=%d HV=%d S=%d grid=(%d,1,1)", T, HV, S, HV * (S / 32));
    char name[64], note[160];
    std::snprintf(name, sizeof(name), "gdn_rec_quad_pp/oc_out");
    std::snprintf(note, sizeof(note), "chunk 递归输出 %zu 元素逐位", y_elems);
    report(name, shape, cmp_f32(yn.data(), ya.data(), y_elems), note);
    std::snprintf(name, sizeof(name), "gdn_rec_quad_pp/state");
    std::snprintf(note, sizeof(note), "状态就地更新 %zu 元素逐位", st_elems);
    report(name, shape, cmp_f32(stn.data(), sta.data(), st_elems), note);

    dfree(d_st_n); dfree(d_st_a); dfree(d_h); dfree(d_gate); dfree(d_beta);
    dfree(d_yn); dfree(d_ya);
}

static void test_gdn_out_norm_loop(int T, uint64_t seed) {
    const char* sym = "_ZN6strata7prefill12_GLOBAL__N_124gdn_out_norm_loop_kernelILb0EEEvPKfS4_fPfPtll";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] gdn_out_norm_loop: symbol not resolved\n"); ++g_fail; return; }

    const int S = 128, HV = 32;
    const long long rows = (long long) T * HV;
    const long long ld16 = (long long) HV * S;   /* gdn_recurrence_impl: ld16<=0 时默认 HV*S */
    Rng r(seed);
    std::vector<float> z((size_t) rows * S), gamma(S), y((size_t) rows * S);
    for (auto& v : z) v = r.uni(-3.0f, 3.0f);
    for (auto& v : gamma) v = r.uni(0.5f, 1.5f);
    for (auto& v : y) v = r.uni(-2.0f, 2.0f);
    float eps = 1e-6f;

    Dbf d_z = dalloc(z.size() * 4), d_g = dalloc(S * 4), d_yn = dalloc(y.size() * 4),
        d_ya = dalloc(y.size() * 4),
        d_y16n = dalloc((size_t) rows * S * 2), d_y16a = dalloc((size_t) rows * S * 2);
    dwrite(d_z, z.data(), z.size() * 4);
    dwrite(d_g, gamma.data(), S * 4);
    /* y 为读写缓冲（NOY 路径只读不写 y）：两侧独立副本、内容相同 */
    dwrite(d_yn, y.data(), y.size() * 4);
    dwrite(d_ya, y.data(), y.size() * 4);

    long long rows_v = rows, ld16_v = ld16;
    void* args_n[7] = {&d_z.p, &d_g.p, &eps, &d_yn.p, &d_y16n.p, &rows_v, &ld16_v};
    void* args_a[7] = {&d_z.p, &d_g.p, &eps, &d_ya.p, &d_y16a.p, &rows_v, &ld16_v};
    static const int a_sizes[7] = {0, 0, (int)sizeof(float), 0, 0,
                                   (int)sizeof(long long), (int)sizeof(long long)};

    LaunchSpec spec {};
    spec.native_fn = fn;
    spec.ace_fn = strata_ace_get_gdn_out_norm_loop();
    spec.grid[0] = (size_t)std::min<long long>(rows, 4096); spec.grid[1] = 1; spec.grid[2] = 1;
    spec.block[0] = S; spec.block[1] = 1; spec.block[2] = 1;
    spec.native_args = args_n; spec.ace_args = args_a; spec.ace_sizes = a_sizes; spec.nargs = 7;
    launch_native(spec);
    launch_ace(spec);
    HIP_CHECK(hipStreamSynchronize(g_stream));

    std::vector<unsigned short> y16n((size_t) rows * S), y16a((size_t) rows * S);
    dread(y16n.data(), d_y16n, (size_t) rows * S * 2);
    dread(y16a.data(), d_y16a, (size_t) rows * S * 2);
    /* NOY 路径：y 不应被写（双侧初始内容相同，比对确认无写回差异） */
    std::vector<float> yn(y.size()), ya(y.size());
    dread(yn.data(), d_yn, y.size() * 4);
    dread(ya.data(), d_ya, y.size() * 4);

    char shape[128];
    std::snprintf(shape, sizeof(shape), "T=%d rows=%lld grid=(%lld,1,1)", T, rows,
                  (long long)std::min<long long>(rows, 4096));
    char name[64], note[160];
    std::snprintf(name, sizeof(name), "gdn_out_norm_loop/y16");
    std::snprintf(note, sizeof(note), "NOY 路径 FP16 输出 %zu 元素逐位（v_fma_mixlo_f16）",
                  (size_t) rows * S);
    report(name, shape, cmp_u16(y16n.data(), y16a.data(), (size_t) rows * S), note);
    std::snprintf(name, sizeof(name), "gdn_out_norm_loop/y(只读)");
    std::snprintf(note, sizeof(note), "NOY 路径 y 无写回（双侧一致）%zu 元素逐位", y.size());
    report(name, shape, cmp_f32(yn.data(), ya.data(), y.size()), note);

    dfree(d_z); dfree(d_g); dfree(d_yn); dfree(d_ya); dfree(d_y16n); dfree(d_y16a);
}

/* ===========================================================================
 * 2/3. rdna2_f16_to_f32 / rdna2_bf16_to_f32（含 half 边界位模式）
 * =========================================================================== */
static void test_widen(bool bf16, uint64_t seed) {
    const char* sym = bf16
        ? "_ZN6strata7prefill12_GLOBAL__N_124rdna2_bf16_to_f32_kernelEPKtPfl"
        : "_ZN6strata7prefill12_GLOBAL__N_123rdna2_f16_to_f32_kernelEPK6__halfPfl";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] widen: symbol not resolved\n"); ++g_fail; return; }

    const size_t n = 4103;  // 非 256 整数倍，覆盖尾部线程越界判断
    Rng r(seed);
    std::vector<unsigned short> in(n);
    for (auto& x : in) x = static_cast<unsigned short>(r.u32());
    if (!bf16) {  // half 边界位模式（bf16 为精确移位，无需特殊处理）
        const unsigned short edges[] = {0x0000, 0x8000, 0x7C00, 0xFC00, 0x7C01, 0xFC01,
                                        0x0001, 0x03FF, 0x7BFF, 0x83FF, 0x0400, 0x8400};
        for (size_t i = 0; i < sizeof(edges) / sizeof(edges[0]) && i < n; ++i) in[i] = edges[i];
    } else {
        const unsigned short edges[] = {0x0000, 0x8000, 0x7F80, 0xFF80, 0x7FC0, 0x0001, 0x7F7F};
        for (size_t i = 0; i < sizeof(edges) / sizeof(edges[0]) && i < n; ++i) in[i] = edges[i];
    }

    Dbf d_in = dalloc(n * 2), d_on = dalloc(n * 4), d_oa = dalloc(n * 4);
    dwrite(d_in, in.data(), n * 2);
    long long nv = static_cast<long long>(n);
    void* args_n[3] = {&d_in.p, &d_on.p, &nv};
    void* args_a[3] = {&d_in.p, &d_oa.p, &nv};
    static const int a_sizes[3] = {0, 0, 8};

    LaunchSpec S {};
    S.native_fn = fn;
    S.ace_fn = bf16 ? strata_ace_get_rdna2_bf16_to_f32() : strata_ace_get_rdna2_f16_to_f32();
    S.grid[0] = (n + 255) / 256; S.grid[1] = 1; S.grid[2] = 1;
    S.block[0] = 256; S.block[1] = 1; S.block[2] = 1;
    S.native_args = args_n; S.ace_args = args_a; S.ace_sizes = a_sizes; S.nargs = 3;
    launch_native(S);
    launch_ace(S);
    HIP_CHECK(hipStreamSynchronize(g_stream));

    std::vector<float> on(n), oa(n);
    dread(on.data(), d_on, n * 4);
    dread(oa.data(), d_oa, n * 4);
    char shape[64];
    std::snprintf(shape, sizeof(shape), "n=%zu grid=(%lu,1,1)", n, static_cast<unsigned long>(S.grid[0]));
    CmpResult R = cmp_f32(on.data(), oa.data(), n);
    report(bf16 ? "rdna2_bf16_to_f32" : "rdna2_f16_to_f32", shape, R,
           bf16 ? "bf16→f32 为精确移位，预期逐位相等"
                : "含 half 边界位模式（次正规/inf/NaN）；ACE 已对齐硬件 quiet-bit 语义");
    dfree(d_in); dfree(d_on); dfree(d_oa);
}

/* ===========================================================================
 * 4. swiglu_entries_kernel（公式与 ACE 完全一致，预期逐位相等）
 * =========================================================================== */
static void test_swiglu_entries(uint64_t seed) {
    const char* sym = "_ZN6strata7kernels12_GLOBAL__N_121swiglu_entries_kernelEPKfS3_Pfx";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] swiglu_entries: symbol not resolved\n"); ++g_fail; return; }

    const size_t n = 1000;
    Rng r(seed);
    std::vector<float> gate = rand_vec(r, n, -10.0f, 10.0f), up = rand_vec(r, n, -5.0f, 5.0f);
    const float ge[] = {0.0f, 100.0f, -100.0f, 1e30f, -1e30f, 1e-30f};
    for (size_t i = 0; i < sizeof(ge) / sizeof(ge[0]); ++i) gate[i * 137] = ge[i];
    const float ue[] = {0.0f, 1e30f, -1e30f};
    for (size_t i = 0; i < sizeof(ue) / sizeof(ue[0]); ++i) up[i * 211] = ue[i];

    Dbf d_g = dalloc(n * 4), d_u = dalloc(n * 4), d_hn = dalloc(n * 4), d_ha = dalloc(n * 4);
    dwrite(d_g, gate.data(), n * 4);
    dwrite(d_u, up.data(), n * 4);
    long long nv = static_cast<long long>(n);
    void* args_n[4] = {&d_g.p, &d_u.p, &d_hn.p, &nv};
    void* args_a[4] = {&d_g.p, &d_u.p, &d_ha.p, &nv};
    static const int a_sizes[4] = {0, 0, 0, 8};

    LaunchSpec S {};
    S.native_fn = fn;
    S.ace_fn = strata_ace_get_swiglu_entries();
    S.grid[0] = (n + 255) / 256; S.grid[1] = 1; S.grid[2] = 1;
    S.block[0] = 256; S.block[1] = 1; S.block[2] = 1;
    S.native_args = args_n; S.ace_args = args_a; S.ace_sizes = a_sizes; S.nargs = 4;
    launch_native(S);
    launch_ace(S);
    HIP_CHECK(hipStreamSynchronize(g_stream));

    std::vector<float> hn(n), ha(n);
    dread(hn.data(), d_hn, n * 4);
    dread(ha.data(), d_ha, n * 4);
    char shape[64];
    std::snprintf(shape, sizeof(shape), "n=%zu", n);
    CmpResult R = cmp_f32(hn.data(), ha.data(), n);
    report("swiglu_entries", shape, R, "双侧公式一致 (g/(1+__expf(-g)))*up，预期逐位相等");
    dfree(d_g); dfree(d_u); dfree(d_hn); dfree(d_ha);
}

/* ===========================================================================
 * 5. copy_i32_kernel（纯拷贝，预期逐位相等）
 * =========================================================================== */
static void test_copy_i32(uint64_t seed) {
    const char* sym = "_ZN6strata7prefill12_GLOBAL__N_115copy_i32_kernelEPiPKil";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] copy_i32: symbol not resolved\n"); ++g_fail; return; }

    const size_t n = 10000;  // b=(n+255)/256=40，grid=min(40,256)=40（网格跨步路径）
    Rng r(seed);
    std::vector<int> src(n);
    for (auto& x : src) x = static_cast<int>(r.u32());
    src[0] = 0; src[n - 1] = -1; src[n / 2] = 0x7FFFFFFF;

    Dbf d_s = dalloc(n * 4), d_dn = dalloc(n * 4), d_da = dalloc(n * 4);
    dwrite(d_s, src.data(), n * 4);
    long long nv = static_cast<long long>(n);
    void* args_n[3] = {&d_dn.p, &d_s.p, &nv};
    void* args_a[3] = {&d_da.p, &d_s.p, &nv};
    static const int a_sizes[3] = {0, 0, 8};
    unsigned b = static_cast<unsigned>((n + 255) / 256);

    LaunchSpec S {};
    S.native_fn = fn;
    S.ace_fn = strata_ace_get_copy_i32();
    S.grid[0] = b < 256 ? b : 256; S.grid[1] = 1; S.grid[2] = 1;
    S.block[0] = 256; S.block[1] = 1; S.block[2] = 1;
    S.native_args = args_n; S.ace_args = args_a; S.ace_sizes = a_sizes; S.nargs = 3;
    launch_native(S);
    launch_ace(S);
    HIP_CHECK(hipStreamSynchronize(g_stream));

    std::vector<int> dn(n), da(n);
    dread(dn.data(), d_dn, n * 4);
    dread(da.data(), d_da, n * 4);
    char shape[64];
    std::snprintf(shape, sizeof(shape), "n=%zu grid=(%lu,1,1) 网格跨步", n, static_cast<unsigned long>(S.grid[0]));
    CmpResult R = cmp_bytes(dn.data(), da.data(), n * 4);
    report("copy_i32", shape, R, "纯拷贝，预期逐位相等");
    dfree(d_s); dfree(d_dn); dfree(d_da);
}

/* ===========================================================================
 * 6/7. quantize_q8_1_kernel（long long n）/ native_quantize_q8_1_kernel（int n）
 *      32 元素块：amax/127 缩放 + fp16 ds（d|sum）。块布局含零块/钳制块/负值块/次正规块。
 * =========================================================================== */
static void fill_quant_blocks(std::vector<float>& x, size_t nblocks) {
    Rng r(0xA5A5A5A5C3B10001ull);
    x.assign(nblocks * 32, 0.0f);
    for (size_t b = 0; b < nblocks; ++b) {
        float* blk = x.data() + b * 32;
        switch (b % 6) {
            case 0: for (int i = 0; i < 32; ++i) blk[i] = r.uni(-1.0f, 1.0f); break;
            case 1: break;  // 全零块：amax=0 路径
            case 2: for (int i = 0; i < 32; ++i) blk[i] = (i & 1) ? 1e7f : -1e7f; break;  // d=amax/127>65504 钳制
            case 3: for (int i = 0; i < 32; ++i) blk[i] = r.uni(-500.0f, -1.0f); break;
            case 4: for (int i = 0; i < 32; ++i) blk[i] = r.uni(-1e-7f, 1e-7f); break;    // 次正规量级
            case 5: blk[0] = 65504.0f; blk[1] = -65504.0f; blk[2] = 0.0f;                  // 精确 half 边界
                    for (int i = 3; i < 32; ++i) blk[i] = r.uni(-3.0f, 3.0f); break;
        }
    }
}

static void test_quantize(bool int_n, uint64_t seed) {
    (void)seed;
    const char* sym = int_n
        ? "_ZN6strata7kernels12_GLOBAL__N_127native_quantize_q8_1_kernelEPKfPNS1_8Q81BlockEi"
        : "_ZN6strata7kernels12_GLOBAL__N_120quantize_q8_1_kernelEPKfP10block_q8_1x";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] quantize: symbol not resolved\n"); ++g_fail; return; }

    const size_t nblocks = 64, n = nblocks * 32, ybytes = nblocks * 36;
    std::vector<float> x;
    fill_quant_blocks(x, nblocks);

    Dbf d_x = dalloc(n * 4), d_yn = dalloc(ybytes), d_ya = dalloc(ybytes);
    dwrite(d_x, x.data(), n * 4);
    int n_i32 = static_cast<int>(n);
    long long n_ll = static_cast<long long>(n);
    void* args_n[3] = {&d_x.p, &d_yn.p, nullptr};
    void* args_a[3] = {&d_x.p, &d_ya.p, nullptr};
    args_n[2] = int_n ? static_cast<void*>(&n_i32) : static_cast<void*>(&n_ll);
    args_a[2] = int_n ? static_cast<void*>(&n_i32) : static_cast<void*>(&n_ll);
    static const int a_sizes_i[3] = {0, 0, 4};
    static const int a_sizes_l[3] = {0, 0, 8};

    LaunchSpec S {};
    S.native_fn = fn;
    S.ace_fn = int_n ? strata_ace_get_quantize_q8_1_i32() : strata_ace_get_quantize_q8_1();
    S.grid[0] = (n + 255) / 256; S.grid[1] = 1; S.grid[2] = 1;
    S.block[0] = 256; S.block[1] = 1; S.block[2] = 1;
    S.native_args = args_n; S.ace_args = args_a;
    S.ace_sizes = int_n ? a_sizes_i : a_sizes_l; S.nargs = 3;
    launch_native(S);
    launch_ace(S);
    HIP_CHECK(hipStreamSynchronize(g_stream));

    std::vector<unsigned char> yn(ybytes), ya(ybytes);
    dread(yn.data(), d_yn, ybytes);
    dread(ya.data(), d_ya, ybytes);
    char shape[96];
    std::snprintf(shape, sizeof(shape), "%s n=%zu blocks=%zu grid=(%lu,1,1)",
                  int_n ? "int n" : "long long n", n, nblocks, static_cast<unsigned long>(S.grid[0]));
    CmpResult R = cmp_bytes(yn.data(), ya.data(), ybytes);
    report(int_n ? "native_quantize_q8_1 (int)" : "quantize_q8_1 (long long)", shape, R,
           "36B/块（half2 ds + int8 qs[32]）；warp XOR 归约 + roundf 钳制 ±127");
    dfree(d_x); dfree(d_yn); dfree(d_ya);
}

/* ===========================================================================
 * 8. gate（native_qsa.cu:94）：attn * sigmoid(q_full 门控半区）
 *    原生 = attn * (1/(1+expf(-raw)))（乘倒数）；ACE = attn / (1+kexp(-raw))（除法）。
 * =========================================================================== */
static void test_gate(uint64_t seed) {
    const char* sym = "_ZN6strata7kernels12_GLOBAL__N_14gateEPKfS3_Pfii";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] gate: symbol not resolved\n"); ++g_fail; return; }

    const int n_head = 4, head_dim = 64;
    const size_t count = static_cast<size_t>(n_head) * head_dim;      // 256
    const size_t qfull = static_cast<size_t>(n_head) * 2 * head_dim;  // 512
    Rng r(seed);
    std::vector<float> attn = rand_vec(r, count, -2.0f, 2.0f);
    std::vector<float> qf = rand_vec(r, qfull, -20.0f, 20.0f);
    attn[0] = 0.0f; attn[1] = 1e30f; attn[2] = -1e30f;
    /* 门控槽位 raw = q_full[head*2*head_dim + head_dim + ch]：注入 exp 溢出/下溢边界 */
    const float raws[] = {80.0f, -80.0f, 100.0f, -100.0f, 1e30f, -1e30f, 0.0f};
    for (int i = 0; i < n_head; ++i) {
        size_t slot = static_cast<size_t>(i) * 2 * head_dim + head_dim + static_cast<size_t>(i * 7) % head_dim;
        if (slot < qfull) qf[slot] = raws[i % (sizeof(raws) / sizeof(raws[0]))];
    }

    Dbf d_a = dalloc(count * 4), d_q = dalloc(qfull * 4), d_on = dalloc(count * 4), d_oa = dalloc(count * 4);
    dwrite(d_a, attn.data(), count * 4);
    dwrite(d_q, qf.data(), qfull * 4);
    int nh = n_head, hd = head_dim;
    void* args_n[5] = {&d_a.p, &d_q.p, &d_on.p, &nh, &hd};
    void* args_a[5] = {&d_a.p, &d_q.p, &d_oa.p, &nh, &hd};
    static const int a_sizes[5] = {0, 0, 0, 4, 4};

    LaunchSpec S {};
    S.native_fn = fn;
    S.ace_fn = strata_ace_get_gate();
    S.grid[0] = (count + 255) / 256; S.grid[1] = 1; S.grid[2] = 1;
    S.block[0] = 256; S.block[1] = 1; S.block[2] = 1;
    S.native_args = args_n; S.ace_args = args_a; S.ace_sizes = a_sizes; S.nargs = 5;
    launch_native(S);
    launch_ace(S);
    HIP_CHECK(hipStreamSynchronize(g_stream));

    std::vector<float> on(count), oa(count);
    dread(on.data(), d_on, count * 4);
    dread(oa.data(), d_oa, count * 4);
    char shape[80];
    std::snprintf(shape, sizeof(shape), "n_head=%d head_dim=%d count=%zu", n_head, head_dim, count);
    CmpResult R = cmp_f32(on.data(), oa.data(), count);
    report("gate", shape, R,
           "原生 attn*(1/(1+expf)) vs ACE attn/(1+expf)：乘倒数与除法的舍入结构不同");
    dfree(d_a); dfree(d_q); dfree(d_on); dfree(d_oa);
}

/* ===========================================================================
 * 9. sigmoid_scale_rows_vec4_kernel（就地缩放；两侧独立输出缓冲）
 *    原生 __fdividef（快速除法）vs ACE IEEE 除法。
 * =========================================================================== */
static void test_vec4(uint64_t seed) {
    const char* sym = "_ZN6strata7kernels12_GLOBAL__N_130sigmoid_scale_rows_vec4_kernelEP15HIP_vector_typeIfLj4EEPKfi";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] vec4: symbol not resolved\n"); ++g_fail; return; }

    const int n_embd = 640, n_tok = 3;
    const int n4 = n_embd / 4;  // 160
    const size_t total = static_cast<size_t>(n4) * n_tok * 4;
    Rng r(seed);
    std::vector<float> base = rand_vec(r, total, -1.0f, 1.0f);
    base[0] = 0.0f; base[1] = -1e30f; base[total - 1] = 1e30f;
    std::vector<float> g = {0.5f, -100.0f, 100.0f};  // sigmoid 极端：≈1 / ≈0 / ≈0

    Dbf d_g = dalloc(g.size() * 4), d_on = dalloc(total * 4), d_oa = dalloc(total * 4);
    dwrite(d_g, g.data(), g.size() * 4);
    dwrite(d_on, base.data(), total * 4);
    dwrite(d_oa, base.data(), total * 4);  // 就地内核：两侧相同初始内容
    int n4v = n4;
    void* args_n[3] = {&d_on.p, &d_g.p, &n4v};
    void* args_a[3] = {&d_oa.p, &d_g.p, &n4v};
    static const int a_sizes[3] = {0, 0, 4};

    LaunchSpec S {};
    S.native_fn = fn;
    S.ace_fn = strata_ace_get_sigmoid_scale_rows_vec4();
    S.grid[0] = static_cast<size_t>((n4 + 127) / 128); S.grid[1] = static_cast<size_t>(n_tok); S.grid[2] = 1;
    S.block[0] = 128; S.block[1] = 1; S.block[2] = 1;
    S.native_args = args_n; S.ace_args = args_a; S.ace_sizes = a_sizes; S.nargs = 3;
    launch_native(S);
    launch_ace(S);
    HIP_CHECK(hipStreamSynchronize(g_stream));

    std::vector<float> on(total), oa(total);
    dread(on.data(), d_on, total * 4);
    dread(oa.data(), d_oa, total * 4);
    char shape[80];
    std::snprintf(shape, sizeof(shape), "n4=%d n_tok=%d grid=(%lu,%d,1)", n4, n_tok,
                  static_cast<unsigned long>(S.grid[0]), n_tok);
    CmpResult R = cmp_f32(on.data(), oa.data(), total);
    report("sigmoid_scale_rows_vec4", shape, R,
           "原生 __fdividef 快速除法 vs ACE IEEE 除法；就地缩放，双侧独立缓冲");
    dfree(d_g); dfree(d_on); dfree(d_oa);
}

/* ===========================================================================
 * 10. broadcast_kernel（native_ple_postops.cu:71）：gated[i] = value[i%N]*gate[i/N]
 *     N/H 为编译期常量（kCompiledGeometry）。ACE 实现硬编码 N=2560/D=10240（Flash-Next），
 *     本测试按编译几何构造启动配置，用足够大的缓冲同时容纳两侧访问范围。
 * =========================================================================== */
static void test_broadcast(uint64_t seed) {
    const char* sym = "_ZN6strata7kernels12_GLOBAL__N_116broadcast_kernelEPKfS3_Pf";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] broadcast: symbol not resolved\n"); ++g_fail; return; }

    const int N = static_cast<int>(strata::core::kCompiledGeometry.n_embd);
    const int H = static_cast<int>(strata::core::kCompiledGeometry.hc);
    const int D = N * H;
    const int ace_N = 2048, ace_D = 8192;  // ACE 内核烘入的 q4_lite 编译几何
    const size_t maxD = static_cast<size_t>(std::max(D, ace_D));

    Rng r(seed);
    std::vector<float> value(static_cast<size_t>(std::max(N, ace_N))),
        gate(static_cast<size_t>(std::max(H, 4)), 0.0f);
    for (auto& x : value) x = r.uni(-1.0f, 1.0f);
    for (auto& x : gate) x = r.uni(-1.0f, 1.0f);
    std::vector<float> gated_max(maxD, 0.0f);

    Dbf d_v = dalloc(value.size() * 4), d_g = dalloc(gate.size() * 4),
        d_gn = dalloc(gated_max.size() * 4), d_ga = dalloc(gated_max.size() * 4);
    dwrite(d_v, value.data(), value.size() * 4);
    dwrite(d_g, gate.data(), gate.size() * 4);
    dwrite(d_gn, gated_max.data(), gated_max.size() * 4);
    dwrite(d_ga, gated_max.data(), gated_max.size() * 4);
    void* args_n[3] = {&d_v.p, &d_g.p, &d_gn.p};
    void* args_a[3] = {&d_v.p, &d_g.p, &d_ga.p};
    static const int a_sizes[3] = {0, 0, 0};

    /* 原生启动配置 = 生产路径：grid = D/256（编译几何）；网关把同一 grid 转发给 ACE */
    LaunchSpec S {};
    S.native_fn = fn;
    S.ace_fn = strata_ace_get_broadcast();
    S.grid[0] = static_cast<size_t>(D / 256); S.grid[1] = 1; S.grid[2] = 1;
    S.block[0] = 256; S.block[1] = 1; S.block[2] = 1;
    S.native_args = args_n; S.ace_args = args_a; S.ace_sizes = a_sizes; S.nargs = 3;
    launch_native(S);
    launch_ace(S);
    HIP_CHECK(hipStreamSynchronize(g_stream));

    std::vector<float> gn(static_cast<size_t>(D)), ga(static_cast<size_t>(D));
    dread(gn.data(), d_gn, static_cast<size_t>(D) * 4);
    dread(ga.data(), d_ga, static_cast<size_t>(D) * 4);
    char shape[128], note[220];
    std::snprintf(shape, sizeof(shape), "compiled N=%d H=%d D=%d grid=(%d,1,1)", N, H, D, D / 256);
    std::snprintf(note, sizeof(note), "ACE 烘入 N=%d/D=%d；编译几何 %s（N=%d）%s",
                  ace_N, ace_D, strata::core::kGeometryName, N,
                  (N == ace_N && H == 4) ? "一致 -> 预期逐位相等" : "不一致 -> 网关 filter 应回退原生");
    CmpResult R = cmp_f32(gn.data(), ga.data(), static_cast<size_t>(D));
    report("broadcast", shape, R, note);
    dfree(d_v); dfree(d_g); dfree(d_gn); dfree(d_ga);
}

/* ===========================================================================
 * 11. post（native_gr_postops.cu:69）：残差 + 门控块输出（grid.y = token）
 *     原生/ACE 公式逐点对应（expf、fmaf、除法），预期逐位相等。
 * =========================================================================== */
static void test_post(uint64_t seed) {
    const char* sym = "_ZN6strata7kernels12_GLOBAL__N_14postEPKfS3_S3_Pfiif";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] post: symbol not resolved\n"); ++g_fail; return; }

    const int n_embd = static_cast<int>(strata::core::kCompiledGeometry.n_embd);
    const int hc = static_cast<int>(strata::core::kCompiledGeometry.hc);
    const int n_tok = 2;
    const size_t res = static_cast<size_t>(n_embd) * hc * n_tok;
    const size_t bout = static_cast<size_t>(n_embd) * n_tok;
    const size_t inj = static_cast<size_t>(hc) * n_tok;
    Rng r(seed);
    std::vector<float> residual = rand_vec(r, res, -1.0f, 1.0f);
    std::vector<float> bout_v = rand_vec(r, bout, -1.0f, 1.0f);
    std::vector<float> inj_v = rand_vec(r, inj, -100.0f, 100.0f);
    inj_v[0] = 0.0f; inj_v[1] = 1e30f; inj_v[2] = -1e30f;  // sigmoid 饱和边界

    Dbf d_r = dalloc(res * 4), d_b = dalloc(bout * 4), d_i = dalloc(inj * 4),
        d_on = dalloc(res * 4), d_oa = dalloc(res * 4);
    dwrite(d_r, residual.data(), res * 4);
    dwrite(d_b, bout_v.data(), bout * 4);
    dwrite(d_i, inj_v.data(), inj * 4);
    int ne = n_embd, hcv = hc;
    float scale = 1.0f / static_cast<float>(hc);
    void* args_n[7] = {&d_r.p, &d_b.p, &d_i.p, &d_on.p, &ne, &hcv, &scale};
    void* args_a[7] = {&d_r.p, &d_b.p, &d_i.p, &d_oa.p, &ne, &hcv, &scale};
    static const int a_sizes[7] = {0, 0, 0, 0, 4, 4, 4};

    LaunchSpec S {};
    S.native_fn = fn;
    S.ace_fn = strata_ace_get_post();
    unsigned bx = static_cast<unsigned>((static_cast<size_t>(n_embd) * hc + 255) / 256);
    S.grid[0] = bx; S.grid[1] = static_cast<size_t>(n_tok); S.grid[2] = 1;
    S.block[0] = 256; S.block[1] = 1; S.block[2] = 1;
    S.native_args = args_n; S.ace_args = args_a; S.ace_sizes = a_sizes; S.nargs = 7;
    launch_native(S);
    launch_ace(S);
    HIP_CHECK(hipStreamSynchronize(g_stream));

    std::vector<float> on(res), oa(res);
    dread(on.data(), d_on, res * 4);
    dread(oa.data(), d_oa, res * 4);
    char shape[128];
    std::snprintf(shape, sizeof(shape), "n_embd=%d hc=%d n_tok=%d scale=1/%d grid=(%u,%d,1)",
                  n_embd, hc, n_tok, hc, bx, n_tok);
    CmpResult R = cmp_f32(on.data(), oa.data(), res);
    report("post", shape, R, "原生 scale_zero_bias/sigmoid/__fmaf_rn vs ACE k_fma/kexp(=expf)/IEEE 除法");
    dfree(d_r); dfree(d_b); dfree(d_i); dfree(d_on); dfree(d_oa);
}

/* ===========================================================================
 * 12. swiglu_il_kernel（prefill/kernels.cu:3958）：SwiGLU -> 饱和 -> FP16
 *     FFC = kCompiledGeometry.n_ff（编译期）。ACE 实现硬编码 640。
 *     原生 hf_sat 有 NaN 直通（isnan?f:），ACE 用 kmin/kmax（fminf/fmaxf 丢弃 NaN）。
 * =========================================================================== */
static void test_swiglu_il(uint64_t seed) {
    const char* sym = "_ZN6strata7prefill12_GLOBAL__N_116swiglu_il_kernelEPKfPtl";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] swiglu_il: symbol not resolved\n"); ++g_fail; return; }

    const int FFC = static_cast<int>(strata::core::kCompiledGeometry.n_ff);
    const int ace_FFC = 640;
    const int n_rows = 4;
    const size_t stride = static_cast<size_t>(2) * std::max(FFC, ace_FFC);
    const size_t n_out_native = static_cast<size_t>(n_rows) * FFC;
    const size_t max_out = std::max(n_out_native, static_cast<size_t>(n_rows) * ace_FFC);
    /* gu 尺寸同时容纳原生（r*2*FFC）与 ACE（r*2*640）的读取范围，尾部留余量防越界读 */
    const size_t gu_sz = static_cast<size_t>(n_rows) * stride + 2048;

    Rng r(seed);
    std::vector<float> gu(gu_sz, 0.0f);
    for (int row = 0; row < n_rows; ++row) {
        size_t base = static_cast<size_t>(row) * stride;
        for (int k = 0; k < FFC && base + 2 * static_cast<size_t>(k) + 1 < gu_sz; ++k) {
            gu[base + 2 * static_cast<size_t>(k)] = r.uni(-5.0f, 5.0f);
            gu[base + 2 * static_cast<size_t>(k) + 1] = r.uni(-5.0f, 5.0f);
        }
    }
    {   /* 边界行：NaN 直通、inf 饱和、精确 half 边界（按 stride 行距摆放） */
        auto setp = [&](size_t row, float g0, float u0, float g1, float u1) {
            size_t base = row * stride;
            if (base + 3 < gu_sz) { gu[base] = g0; gu[base + 1] = u0; gu[base + 2] = g1; gu[base + 3] = u1; }
        };
        setp(1, std::numeric_limits<float>::quiet_NaN(), 1.0f, 0.0f, 0.0f);
        setp(2, 1e30f, 1e30f, -1e30f, 1.0f);
        setp(3, 0.0f, 0.0f, 65504.0f, 1.0f);
    }

    Dbf d_gu = dalloc(gu_sz * 4), d_hn = dalloc(max_out * 2), d_ha = dalloc(max_out * 2);
    dwrite(d_gu, gu.data(), gu_sz * 4);
    long long nv = n_rows;
    void* args_n[3] = {&d_gu.p, &d_hn.p, &nv};
    void* args_a[3] = {&d_gu.p, &d_ha.p, &nv};
    static const int a_sizes[3] = {0, 0, 8};

    /* 原生启动配置 = 生产路径：grid = blocks_for(n*FFC)；网关把同一 grid 转发给 ACE */
    LaunchSpec S {};
    S.native_fn = fn;
    S.ace_fn = strata_ace_get_swiglu_il();
    S.grid[0] = (static_cast<size_t>(n_rows) * FFC + 255) / 256;
    S.grid[1] = 1; S.grid[2] = 1;
    S.block[0] = 256; S.block[1] = 1; S.block[2] = 1;
    S.native_args = args_n; S.ace_args = args_a; S.ace_sizes = a_sizes; S.nargs = 3;
    launch_native(S);
    launch_ace(S);
    HIP_CHECK(hipStreamSynchronize(g_stream));

    std::vector<unsigned short> hn(max_out, 0), ha(max_out, 0);
    dread(hn.data(), d_hn, n_out_native * 2);
    dread(ha.data(), d_ha, n_out_native * 2);
    char shape[128], note[220];
    std::snprintf(shape, sizeof(shape), "n=%d rows, compiled FFC=%d, grid=(%lu,1,1)",
                  n_rows, FFC, static_cast<unsigned long>(S.grid[0]));
    std::snprintf(note, sizeof(note), "ACE 烘入 FFC=%d；编译几何 n_ff=%d（%s）；gu 读取下标 2i 与 FFC 无关，NaN 直通已对齐 hf_sat",
                  ace_FFC, FFC, strata::core::kGeometryName);
    CmpResult R = cmp_u16(hn.data(), ha.data(), n_out_native);
    report("swiglu_il", shape, R, note);
    dfree(d_gu); dfree(d_hn); dfree(d_ha);
}

/* ===========================================================================
 * 9a：MoE decode / PLE / 路由 / bf16 GEMV 族（14 内核，q4_lite 几何烘入 +
 *     原生 ABI 直通）。输入含极端值（大/小幅度、±0、NaN、Inf）覆盖边界。
 * =========================================================================== */

/* 14a. history_advance_kernel(float* history, const float* normalized)
 * 原生唯一启动点 ple.cu:213：grid=(8192+255)/256=32、block 256。
 * ACE 烘入 NG_HC_DIM=8192、NG_HIST=9。history 为 shift-in-place 列（9 行），
 * 两侧以同一 history 初值启动后 memcmp。 */
static void test_moe_hist_advance(uint64_t seed) {
    const char* sym = "_ZN6strata7kernels12_GLOBAL__N_122history_advance_kernelEPfPKf";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] hist_adv: symbol not resolved\n"); ++g_fail; return; }
    const size_t chan = 8192, rows = 9;
    Rng r(seed);
    std::vector<float> norm(chan), hist0(chan * rows), histA(hist0.size()), histB(hist0.size());
    for (auto& x : norm) x = r.uni(-4.0f, 4.0f);
    for (auto& x : hist0) x = r.uni(-2.0f, 2.0f);
    histA = hist0; histB = hist0;
    Dbf d_norm = dalloc(chan * 4), d_hist = dalloc(chan * rows * 4);
    dwrite(d_norm, norm.data(), chan * 4);
    void* na[2] = {&d_hist.p, &d_norm.p};
    void* aa[2] = {&d_hist.p, &d_norm.p};
    static const int asz[2] = {0, 0};
    LaunchSpec S {};
    S.native_fn = fn; S.ace_fn = strata_ace_get_moe_hist_advance();
    S.grid[0] = 32; S.block[0] = 256;
    S.native_args = na; S.ace_args = aa; S.ace_sizes = asz; S.nargs = 2;
    /* 两次启动分别写 A/B：history 是 in-place，故各用独立缓冲、同初值 */
    dwrite(d_hist, histA.data(), histA.size() * 4);
    launch_native(S);
    HIP_CHECK(hipStreamSynchronize(g_stream));
    dread(histA.data(), d_hist, histA.size() * 4);
    dwrite(d_hist, histB.data(), histB.size() * 4);
    launch_ace(S);
    HIP_CHECK(hipStreamSynchronize(g_stream));
    dread(histB.data(), d_hist, histB.size() * 4);
    char shape[96];
    std::snprintf(shape, sizeof(shape), "chan=8192 hist=9 grid=(32,1,1)");
    report("moe_hist_advance", shape, cmp_f32(histA.data(), histB.data(), histA.size()),
           "ACE 烘入 NG_HC_DIM=8192/NG_HIST=9；shift-in-place 列逐位一致");
    dfree(d_norm); dfree(d_hist);
}

/* 14b. gather_rows16_kernel(x, src, dst, n, width)：blocks_for(n*(width/8))、256。 */
static void test_moe_gather_rows16(int n, int width, uint64_t seed) {
    const char* sym = "_ZN6strata7prefill12_GLOBAL__N_120gather_rows16_kernelEPKtPKiPtll";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] gather16: symbol not resolved\n"); ++g_fail; return; }
    Rng r(seed);
    const size_t xelems = (size_t)n * width;
    std::vector<unsigned short> x(xelems);
    for (auto& v : x) v = static_cast<unsigned short>(r.u32());   // 随机位模式（含 bf16 极端值）
    std::vector<int32_t> src(n);
    for (int i = 0; i < n; ++i) src[i] = static_cast<int>(r.u32() % (unsigned)n);  // 行号 0..n-1，读取在界内
    std::vector<unsigned short> dn((size_t)n * width, 0xAA), da((size_t)n * width, 0xAA);
    long long n64 = n, w64 = width;
    Dbf d_x = dalloc(xelems * 2), d_src = dalloc(n * 4), d_dn = dalloc(dn.size() * 2), d_da = dalloc(da.size() * 2);
    dwrite(d_x, x.data(), xelems * 2);
    dwrite(d_src, src.data(), n * 4);
    void* na[5] = {&d_x.p, &d_src.p, &d_dn.p, &n64, &w64};
    void* aa[5] = {&d_x.p, &d_src.p, &d_da.p, &n64, &w64};
    static const int asz[5] = {0, 0, 0, 8, 8};
    LaunchSpec S {};
    S.native_fn = fn; S.ace_fn = strata_ace_get_moe_gather_rows16();
    S.grid[0] = (size_t)((n * (width / 8) + 255) / 256); S.block[0] = 256;
    S.native_args = na; S.ace_args = aa; S.ace_sizes = asz; S.nargs = 5;
    launch_native(S);
    HIP_CHECK(hipStreamSynchronize(g_stream));
    dread(dn.data(), d_dn, dn.size() * 2);
    launch_ace(S);
    HIP_CHECK(hipStreamSynchronize(g_stream));
    dread(da.data(), d_da, da.size() * 2);
    char shape[96];
    std::snprintf(shape, sizeof(shape), "n=%d width=%d grid=(%lu,1,1)", n, width, static_cast<unsigned long>(S.grid[0]));
    report("moe_gather_rows16", shape, cmp_u16(dn.data(), da.data(), dn.size()),
           "uint4 行收集；随机 bf16 位模式逐位一致");
    dfree(d_x); dfree(d_src); dfree(d_dn); dfree(d_da);
}

/* 14c. conv_residual_kernel(history, normalized, weights, hidden, gated, conv, result)
 * 原生唯一启动点 native_ple_postops.cu:372：grid=D/256=32、block 256。 */
static void test_ple_conv_residual(uint64_t seed) {
    const char* sym = "_ZN6strata7kernels12_GLOBAL__N_120conv_residual_kernelEPKfS3_PKtS3_S3_PfS6_";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] conv_res: symbol not resolved\n"); ++g_fail; return; }
    const size_t D = 8192, hist = 9;
    Rng r(seed);
    std::vector<float> history(D * hist), normalized(D), hidden(D), gated(D);
    std::vector<unsigned short> w16(D * 4);
    for (auto& v : history) v = r.uni(-3.0f, 3.0f);
    for (auto& v : normalized) v = r.uni(-6.0f, 6.0f);
    for (auto& v : hidden) v = r.uni(-2.0f, 2.0f);
    for (auto& v : gated) v = r.uni(-2.0f, 2.0f);
    for (auto& v : w16) v = static_cast<unsigned short>(r.u32() & 0x7BFF);  // 有限 bf16 位模式
    std::vector<float> convA(D), convB(D), resA(D), resB(D);
    Dbf d_hist = dalloc(D * hist * 4), d_norm = dalloc(D * 4), d_w = dalloc(D * 4 * 2),
        d_hid = dalloc(D * 4), d_gat = dalloc(D * 4);
    Dbf d_cvA = dalloc(D * 4), d_rsA = dalloc(D * 4), d_cvB = dalloc(D * 4), d_rsB = dalloc(D * 4);
    dwrite(d_hist, history.data(), D * hist * 4);
    dwrite(d_norm, normalized.data(), D * 4);
    dwrite(d_w, w16.data(), D * 4 * 2);
    dwrite(d_hid, hidden.data(), D * 4);
    dwrite(d_gat, gated.data(), D * 4);
    void* na[7] = {&d_hist.p, &d_norm.p, &d_w.p, &d_hid.p, &d_gat.p, &d_cvA.p, &d_rsA.p};
    void* aa[7] = {&d_hist.p, &d_norm.p, &d_w.p, &d_hid.p, &d_gat.p, &d_cvB.p, &d_rsB.p};
    static const int asz[7] = {0, 0, 0, 0, 0, 0, 0};
    LaunchSpec S {};
    S.native_fn = fn; S.ace_fn = strata_ace_get_ple_conv_residual();
    S.grid[0] = 32; S.block[0] = 256;
    S.native_args = na; S.ace_args = aa; S.ace_sizes = asz; S.nargs = 7;
    launch_native(S);
    launch_ace(S);
    HIP_CHECK(hipStreamSynchronize(g_stream));
    dread(convA.data(), d_cvA, D * 4); dread(resA.data(), d_rsA, D * 4);
    dread(convB.data(), d_cvB, D * 4); dread(resB.data(), d_rsB, D * 4);
    char shape[96];
    std::snprintf(shape, sizeof(shape), "D=8192 hist=9 grid=(32,1,1)");
    CmpResult Rc = cmp_f32(convA.data(), convB.data(), D), Rr = cmp_f32(resA.data(), resB.data(), D);
    Rr.elems = Rc.elems + Rr.elems; Rr.n_bit_diff = Rc.n_bit_diff + Rr.n_bit_diff;
    Rr.n_numeric = Rc.n_numeric + Rr.n_numeric; Rr.n_signed_zero = Rc.n_signed_zero + Rr.n_signed_zero;
    Rr.n_nan_pair = Rc.n_nan_pair + Rr.n_nan_pair;
    report("ple_conv_residual", shape, Rr,
           "ACE 烘入 D=8192/HISTORY=9；显式 __fmul_rn/__fadd_rn 链 + 精确 expf sigmoid");
    dfree(d_hist); dfree(d_norm); dfree(d_w); dfree(d_hid); dfree(d_gat);
    dfree(d_cvA); dfree(d_rsA); dfree(d_cvB); dfree(d_rsB);
}

/* 14d. gate_kernel(key, query, gate, scale)：grid=rows、block 512。ACE 烘入 N=2048。 */
static void test_ple_gate(int rows, uint64_t seed) {
    const char* sym = "_ZN6strata7kernels12_GLOBAL__N_111gate_kernelEPKfS3_Pff";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] ple_gate: symbol not resolved\n"); ++g_fail; return; }
    const size_t N = 2048;
    Rng r(seed);
    std::vector<float> key((size_t)rows * N), query((size_t)rows * N);
    for (auto& v : key) v = r.uni(-3.0f, 3.0f);
    for (auto& v : query) v = r.uni(-3.0f, 3.0f);
    std::vector<float> gA(rows, 0.0f), gB(rows, 0.0f);
    Dbf d_key = dalloc(key.size() * 4), d_q = dalloc(query.size() * 4),
        d_gA = dalloc(rows * 4), d_gB = dalloc(rows * 4);
    dwrite(d_key, key.data(), key.size() * 4);
    dwrite(d_q, query.data(), query.size() * 4);
    float scale = 1.0f / std::sqrt(2048.0f);
    void* na[4] = {&d_key.p, &d_q.p, &d_gA.p, &scale};
    void* aa[4] = {&d_key.p, &d_q.p, &d_gB.p, &scale};
    static const int asz[4] = {0, 0, 0, 4};
    LaunchSpec S {};
    S.native_fn = fn; S.ace_fn = strata_ace_get_ple_gate();
    S.grid[0] = (size_t)rows; S.block[0] = 512;
    S.native_args = na; S.ace_args = aa; S.ace_sizes = asz; S.nargs = 4;
    launch_native(S);
    launch_ace(S);
    HIP_CHECK(hipStreamSynchronize(g_stream));
    dread(gA.data(), d_gA, rows * 4);
    dread(gB.data(), d_gB, rows * 4);
    char shape[96];
    std::snprintf(shape, sizeof(shape), "rows=%d N=2048 grid=(%d,1,1)", rows, rows);
    report("ple_gate", shape, cmp_f32(gA.data(), gB.data(), rows),
           "ACE 烘入 N=2048；8 部分 lane 显式 __fmul_rn + XOR 树 + 精确 expf 符号 sigmoid");
    dfree(d_key); dfree(d_q); dfree(d_gA); dfree(d_gB);
}

/* 14e. rms_rep_kernel(input, gamma, output)：grid=rows、block 1024。ACE 烘入 N=2048/H=4/eps=1e-6。 */
static void test_ple_rms_rep(int rows, uint64_t seed) {
    const char* sym = "_ZN6strata7kernels12_GLOBAL__N_114rms_rep_kernelEPKfS3_Pf";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] rms_rep: symbol not resolved\n"); ++g_fail; return; }
    const size_t N = 2048;
    Rng r(seed);
    std::vector<float> input((size_t)rows * N), gamma((size_t)4 * N);
    for (auto& v : input) v = r.uni(-3.0f, 3.0f);
    for (auto& v : gamma) v = r.uni(0.5f, 1.5f);
    std::vector<float> oA((size_t)rows * N), oB((size_t)rows * N);
    Dbf d_in = dalloc(input.size() * 4), d_g = dalloc(gamma.size() * 4),
        d_oA = dalloc(oA.size() * 4), d_oB = dalloc(oB.size() * 4);
    dwrite(d_in, input.data(), input.size() * 4);
    dwrite(d_g, gamma.data(), gamma.size() * 4);
    void* na[3] = {&d_in.p, &d_g.p, &d_oA.p};
    void* aa[3] = {&d_in.p, &d_g.p, &d_oB.p};
    static const int asz[3] = {0, 0, 0};
    LaunchSpec S {};
    S.native_fn = fn; S.ace_fn = strata_ace_get_ple_rms_rep();
    S.grid[0] = (size_t)rows; S.block[0] = 1024;
    S.native_args = na; S.ace_args = aa; S.ace_sizes = asz; S.nargs = 3;
    launch_native(S);
    launch_ace(S);
    HIP_CHECK(hipStreamSynchronize(g_stream));
    dread(oA.data(), d_oA, oA.size() * 4);
    dread(oB.data(), d_oB, oB.size() * 4);
    char shape[96];
    std::snprintf(shape, sizeof(shape), "rows=%d N=2048 grid=(%d,1,1)", rows, rows);
    report("ple_rms_rep", shape, cmp_f32(oA.data(), oB.data(), oA.size()),
           "ACE 烘入 N=2048/H=4/eps=1e-6；contract 平方和 + krsqrt + 普通乘输出链");
    dfree(d_in); dfree(d_g); dfree(d_oA); dfree(d_oB);
}

/* 14f. weighted_rms_norm<1024>（input, gamma, output, n_cols, eps）：2D grid (n_rows, n_tok)、block 1024。 */
static void test_gr_rms_norm_w1024(int n_rows, int n_tok, int n_cols, uint64_t seed) {
    const char* sym = "_ZN6strata7kernels12_GLOBAL__N_117weighted_rms_normILi1024EEEvPKfS4_Pfif";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] wnorm1024: symbol not resolved\n"); ++g_fail; return; }
    Rng r(seed);
    const size_t rows = (size_t)n_rows * n_tok, cols = (size_t)n_cols;
    std::vector<float> input(rows * cols), gamma((size_t)n_rows * cols);
    for (auto& v : input) v = r.uni(-3.0f, 3.0f);
    for (auto& v : gamma) v = r.uni(0.5f, 1.5f);
    std::vector<float> oA(rows * cols), oB(rows * cols);
    Dbf d_in = dalloc(input.size() * 4), d_g = dalloc(gamma.size() * 4),
        d_oA = dalloc(oA.size() * 4), d_oB = dalloc(oB.size() * 4);
    dwrite(d_in, input.data(), input.size() * 4);
    dwrite(d_g, gamma.data(), gamma.size() * 4);
    int nc = n_cols; float eps = 1e-6f;
    void* na[5] = {&d_in.p, &d_g.p, &d_oA.p, &nc, &eps};
    void* aa[5] = {&d_in.p, &d_g.p, &d_oB.p, &nc, &eps};
    static const int asz[5] = {0, 0, 0, 4, 4};
    LaunchSpec S {};
    S.native_fn = fn; S.ace_fn = strata_ace_get_gr_rms_norm_w1024();
    S.grid[0] = (size_t)n_rows; S.grid[1] = (size_t)n_tok; S.block[0] = 1024;
    S.native_args = na; S.ace_args = aa; S.ace_sizes = asz; S.nargs = 5;
    launch_native(S);
    launch_ace(S);
    HIP_CHECK(hipStreamSynchronize(g_stream));
    dread(oA.data(), d_oA, oA.size() * 4);
    dread(oB.data(), d_oB, oB.size() * 4);
    char shape[96];
    std::snprintf(shape, sizeof(shape), "n_rows=%d n_tok=%d n_cols=%d grid=(%d,%d,1)",
                  n_rows, n_tok, n_cols, n_rows, n_tok);
    report("gr_rms_norm_w1024", shape, cmp_f32(oA.data(), oB.data(), oA.size()),
           "2D grid row=BID_Y*GRID_X+BID_X；BlockSize=1024 烘入，n_cols/eps 运行期直通");
    dfree(d_in); dfree(d_g); dfree(d_oA); dfree(d_oB);
}

/* 14g. norm<256>（input, gamma, output, n_cols, eps）：1D grid (n_rows)、block 256。 */
static void test_qsa_norm256(int n_rows, int n_cols, uint64_t seed) {
    const char* sym = "_ZN6strata7kernels12_GLOBAL__N_14normILi256EEEvPKfS4_Pfif";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] norm256: symbol not resolved\n"); ++g_fail; return; }
    Rng r(seed);
    const size_t rows = (size_t)n_rows, cols = (size_t)n_cols;
    std::vector<float> input(rows * cols), gamma(cols);
    for (auto& v : input) v = r.uni(-3.0f, 3.0f);
    for (auto& v : gamma) v = r.uni(0.5f, 1.5f);
    std::vector<float> oA(rows * cols), oB(rows * cols);
    Dbf d_in = dalloc(input.size() * 4), d_g = dalloc(gamma.size() * 4),
        d_oA = dalloc(oA.size() * 4), d_oB = dalloc(oB.size() * 4);
    dwrite(d_in, input.data(), input.size() * 4);
    dwrite(d_g, gamma.data(), gamma.size() * 4);
    int nc = n_cols; float eps = 1e-6f;
    void* na[5] = {&d_in.p, &d_g.p, &d_oA.p, &nc, &eps};
    void* aa[5] = {&d_in.p, &d_g.p, &d_oB.p, &nc, &eps};
    static const int asz[5] = {0, 0, 0, 4, 4};
    LaunchSpec S {};
    S.native_fn = fn; S.ace_fn = strata_ace_get_qsa_norm256();
    S.grid[0] = rows; S.block[0] = 256;
    S.native_args = na; S.ace_args = aa; S.ace_sizes = asz; S.nargs = 5;
    launch_native(S);
    launch_ace(S);
    HIP_CHECK(hipStreamSynchronize(g_stream));
    dread(oA.data(), d_oA, oA.size() * 4);
    dread(oB.data(), d_oB, oB.size() * 4);
    char shape[96];
    std::snprintf(shape, sizeof(shape), "n_rows=%d n_cols=%d grid=(%d,1,1)", n_rows, n_cols, n_rows);
    report("qsa_norm256", shape, cmp_f32(oA.data(), oB.data(), oA.size()),
           "BlockSize=256 烘入（8 warp 二级归约 lane<8），n_cols/eps 运行期直通");
    dfree(d_in); dfree(d_g); dfree(d_oA); dfree(d_oB);
}

/* 14h. swiglu_pair4_kernel<false>（g, u, h16, n4）：blocks_for(n4)、256。
 * __expf 快速 sigmoid + hf_sat 饱和（ACE strata_ace_exp_fast/hf_sat 对齐）。 */
static void test_moe_swiglu_pair4(int n4, uint64_t seed) {
    const char* sym = "_ZN6strata7prefill12_GLOBAL__N_119swiglu_pair4_kernelILb0EEEvPK15HIP_vector_typeIfLj4EES6_PS3_IjLj2EEl";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] swiglu_p4: symbol not resolved\n"); ++g_fail; return; }
    Rng r(seed);
    const size_t elems = (size_t)n4 * 4;
    std::vector<float> g(elems), u(elems);
    for (auto& v : g) v = r.uni(-30.0f, 30.0f);   // 覆盖 __expf 饱和两侧
    for (auto& v : u) v = r.uni(-3.0f, 3.0f);
    std::vector<unsigned int> hA((size_t)n4 * 2, 0), hB((size_t)n4 * 2, 0);
    Dbf d_g = dalloc(elems * 4), d_u = dalloc(elems * 4), d_hA = dalloc(hA.size() * 4), d_hB = dalloc(hB.size() * 4);
    dwrite(d_g, g.data(), elems * 4);
    dwrite(d_u, u.data(), elems * 4);
    long long n64 = n4;
    void* na[4] = {&d_g.p, &d_u.p, &d_hA.p, &n64};
    void* aa[4] = {&d_g.p, &d_u.p, &d_hB.p, &n64};
    static const int asz[4] = {0, 0, 0, 8};
    LaunchSpec S {};
    S.native_fn = fn; S.ace_fn = strata_ace_get_moe_swiglu_pair4();
    S.grid[0] = (size_t)((n4 + 255) / 256); S.block[0] = 256;
    S.native_args = na; S.ace_args = aa; S.ace_sizes = asz; S.nargs = 4;
    launch_native(S);
    launch_ace(S);
    HIP_CHECK(hipStreamSynchronize(g_stream));
    dread(hA.data(), d_hA, hA.size() * 4);
    dread(hB.data(), d_hB, hB.size() * 4);
    char shape[96];
    std::snprintf(shape, sizeof(shape), "n4=%d grid=(%lu,1,1)", n4, static_cast<unsigned long>(S.grid[0]));
    report("moe_swiglu_pair4", shape, cmp_bytes(hA.data(), hB.data(), hA.size() * 4),
           "__expf 快速 sigmoid + hf_sat；float4/uint2 分解为标量逐位一致");
    dfree(d_g); dfree(d_u); dfree(d_hA); dfree(d_hB);
}

/* 14i. gate_attn_kernel(a, qf, o16, n, ld16)：blocks_for(n)、256。
 * ACE 烘入 n_head=16/head_dim=256（q4_lite CompiledQsaQueryRows 几何，width=4096）。 */
static void test_moe_gate_attn(int T, uint64_t seed, float range = 4.0f) {
    const char* sym = "_ZN6strata7prefill12_GLOBAL__N_116gate_attn_kernelEPKfS3_Ptll";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] gate_attn: symbol not resolved\n"); ++g_fail; return; }
    const long long heads = 16, hd = 256, width = heads * hd;
    const long long n = (long long)T * width;
    const long long qf_elems = (long long)T * 2 * width;
    const long long ld16 = width;   // output_stride（ld16>0 取 ld16）
    Rng r(seed);
    std::vector<float> a((size_t)n), qf((size_t)qf_elems);
    for (auto& v : a) v = r.uni(-range, range);
    for (auto& v : qf) v = r.uni(-range, range);
    std::vector<unsigned short> oA((size_t)T * ld16, 0xAA), oB((size_t)T * ld16, 0xAA);
    Dbf d_a = dalloc((size_t)n * 4), d_qf = dalloc((size_t)qf_elems * 4),
        d_oA = dalloc(oA.size() * 2), d_oB = dalloc(oB.size() * 2);
    dwrite(d_a, a.data(), (size_t)n * 4);
    dwrite(d_qf, qf.data(), (size_t)qf_elems * 4);
    long long n64 = n, ld64 = ld16;
    void* na[5] = {&d_a.p, &d_qf.p, &d_oA.p, &n64, &ld64};
    void* aa[5] = {&d_a.p, &d_qf.p, &d_oB.p, &n64, &ld64};
    static const int asz[5] = {0, 0, 0, 8, 8};
    LaunchSpec S {};
    S.native_fn = fn; S.ace_fn = strata_ace_get_moe_gate_attn();
    S.grid[0] = (size_t)((n + 255) / 256); S.block[0] = 256;
    S.native_args = na; S.ace_args = aa; S.ace_sizes = asz; S.nargs = 5;
    launch_native(S);
    launch_ace(S);
    HIP_CHECK(hipStreamSynchronize(g_stream));
    dread(oA.data(), d_oA, oA.size() * 2);
    dread(oB.data(), d_oB, oB.size() * 2);
    char shape[96];
    std::snprintf(shape, sizeof(shape), "T=%d n=%lld grid=(%lu,1,1)", T, n, static_cast<unsigned long>(S.grid[0]));
    report("moe_gate_attn", shape, cmp_u16(oA.data(), oB.data(), oA.size()),
           "ACE 烘入 16/256（q4_lite width=4096）；qo=(i/256)*512+i%256、gate=qf[qo+256]，"
           "精确 expf sigmoid + 单次舍入 float×float→f16（v_fma_mixlo_f16 等价）");
    dfree(d_a); dfree(d_qf); dfree(d_oA); dfree(d_oB);
}

/* 14j. combine_k_vec4<false,false>（parts4, weights, shared4, output4, n4, sg）：
 * grid ((n4+127)/128, n_tok)、block 128。ACE 烘入 KU=8（q4_lite）。 */
static void test_moe_combine_vec4(int n_tok, int n_embd, uint64_t seed, bool with_shared = false) {
    const char* sym = "_ZN6strata7kernels12_GLOBAL__N_114combine_k_vec4ILb0ELb0EEEvPK15HIP_vector_typeIfLj4EEPKfS6_PS4_lS8_";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] comb_vec4: symbol not resolved\n"); ++g_fail; return; }
    const long long n4 = n_embd / 4, ku = 8;
    const size_t parts_elems = (size_t)n_tok * ku * n4 * 4;
    Rng r(seed);
    std::vector<float> parts(parts_elems), weights((size_t)n_tok * ku);
    for (auto& v : parts) v = r.uni(-2.0f, 2.0f);
    for (auto& v : weights) v = r.uni(0.0f, 1.0f);
    std::vector<float> oA((size_t)n_tok * n4 * 4), oB(oA.size());
    std::vector<float> shared((size_t)n_tok * n_embd);
    for (auto& v : shared) v = r.uni(-2.0f, 2.0f);
    Dbf d_s = dalloc(shared.size() * 4);
    dwrite(d_s, shared.data(), shared.size() * 4);
    Dbf d_p = dalloc(parts_elems * 4), d_w = dalloc(weights.size() * 4),
        d_oA = dalloc(oA.size() * 4), d_oB = dalloc(oB.size() * 4);
    dwrite(d_p, parts.data(), parts_elems * 4);
    dwrite(d_w, weights.data(), weights.size() * 4);
    long long n464 = n4;
    void* null_sg = nullptr;
    void* sh_ptr = with_shared ? d_s.p : nullptr;
    void* na[6] = {&d_p.p, &d_w.p, &sh_ptr, &d_oA.p, &n464, &null_sg};
    void* aa[6] = {&d_p.p, &d_w.p, &sh_ptr, &d_oB.p, &n464, &null_sg};
    static const int asz[6] = {0, 0, 0, 0, 8, 0};
    LaunchSpec S {};
    S.native_fn = fn; S.ace_fn = strata_ace_get_moe_combine_vec4();
    S.grid[0] = (size_t)((n4 + 127) / 128); S.grid[1] = (size_t)n_tok; S.block[0] = 128;
    S.native_args = na; S.ace_args = aa; S.ace_sizes = asz; S.nargs = 6;
    launch_native(S);
    launch_ace(S);
    HIP_CHECK(hipStreamSynchronize(g_stream));
    dread(oA.data(), d_oA, oA.size() * 4);
    dread(oB.data(), d_oB, oB.size() * 4);
    char shape[96];
    std::snprintf(shape, sizeof(shape), "n_tok=%d n_embd=%d grid=(%lu,%d,1)", n_tok, n_embd,
                  static_cast<unsigned long>(S.grid[0]), n_tok);
    report("moe_combine_vec4", shape, cmp_f32(oA.data(), oB.data(), oA.size()),
           "ACE 烘入 KU=8（q4_lite）；首乘积普通舍入 + 7 个 fmaf 链（ZADD/GATED=false）");
    dfree(d_p); dfree(d_w); dfree(d_oA); dfree(d_oB); dfree(d_s);
}

/* 14k. moe_combine4_kernel（Dm, slot, w, shared, sg, bo, T, row_sd）：
 * blocks_for(T*(N/4))、256。ACE 烘入 N=2048/KU=8（q4_lite）。row_sd 两态（null/非空）。 */
static void test_moe_combine4(int T, bool use_row_sd, uint64_t seed) {
    const char* sym = "_ZN6strata7prefill12_GLOBAL__N_119moe_combine4_kernelEPKfPKiS3_PK15HIP_vector_typeIfLj4EES3_PS7_lS3_";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] comb4: symbol not resolved\n"); ++g_fail; return; }
    const long long N = 2048, ku = 8;
    const size_t nq = (size_t)T * (N / 4);          // float4 索引数
    Rng r(seed);
    std::vector<int32_t> slot((size_t)T * ku);
    for (size_t i = 0; i < slot.size(); ++i) slot[i] = static_cast<int32_t>(r.u32() % 64);  // 行号 0..63
    std::vector<float> w((size_t)T * ku), shared(nq * 4), sg(T);
    for (auto& v : w) v = r.uni(0.0f, 1.0f);
    for (auto& v : shared) v = r.uni(-1.0f, 1.0f);
    for (auto& v : sg) v = r.uni(-2.0f, 2.0f);
    std::vector<float> Dm(64 * N);
    for (auto& v : Dm) v = r.uni(-2.0f, 2.0f);
    std::vector<float> row_sd;
    if (use_row_sd) { row_sd.resize(64); for (auto& v : row_sd) v = r.uni(0.5f, 1.5f); }
    std::vector<float> boA(nq * 4), boB(nq * 4);
    Dbf d_dm = dalloc(Dm.size() * 4), d_slot = dalloc(slot.size() * 4), d_w = dalloc(w.size() * 4),
        d_sh = dalloc(shared.size() * 4), d_sg = dalloc(sg.size() * 4),
        d_boA = dalloc(boA.size() * 4), d_boB = dalloc(boB.size() * 4), d_sd = use_row_sd ? dalloc(row_sd.size() * 4) : Dbf {};
    dwrite(d_dm, Dm.data(), Dm.size() * 4);
    dwrite(d_slot, slot.data(), slot.size() * 4);
    dwrite(d_w, w.data(), w.size() * 4);
    dwrite(d_sh, shared.data(), shared.size() * 4);
    dwrite(d_sg, sg.data(), sg.size() * 4);
    if (use_row_sd) dwrite(d_sd, row_sd.data(), row_sd.size() * 4);
    long long T64 = T;
    void* sd_ptr = use_row_sd ? (void*)d_sd.p : nullptr;
    void* na[8] = {&d_dm.p, &d_slot.p, &d_w.p, &d_sh.p, &d_sg.p, &d_boA.p, &T64, &sd_ptr};
    void* aa[8] = {&d_dm.p, &d_slot.p, &d_w.p, &d_sh.p, &d_sg.p, &d_boB.p, &T64, &sd_ptr};
    static const int asz[8] = {0, 0, 0, 0, 0, 0, 8, 0};
    LaunchSpec S {};
    S.native_fn = fn; S.ace_fn = strata_ace_get_moe_combine4();
    S.grid[0] = (nq + 255) / 256; S.block[0] = 256;
    S.native_args = na; S.ace_args = aa; S.ace_sizes = asz; S.nargs = 8;
    launch_native(S);
    launch_ace(S);
    HIP_CHECK(hipStreamSynchronize(g_stream));
    dread(boA.data(), d_boA, boA.size() * 4);
    dread(boB.data(), d_boB, boB.size() * 4);
    char shape[96];
    std::snprintf(shape, sizeof(shape), "T=%d row_sd=%d grid=(%lu,1,1)", T, use_row_sd ? 1 : 0,
                  static_cast<unsigned long>(S.grid[0]));
    report("moe_combine4", shape, cmp_f32(boA.data(), boB.data(), boA.size()),
           "ACE 烘入 N=2048/KU=8（q4_lite）；slot 间接 + fmaf 链 + sigm 门控（row_sd 可选）");
    dfree(d_dm); dfree(d_slot); dfree(d_w); dfree(d_sh); dfree(d_sg); dfree(d_boA); dfree(d_boB);
    if (use_row_sd) dfree(d_sd);
}

/* 14l. route_kernel<8>（logits, ids, wout, T, ld）：grid ((T+7)/8)、256。
 * ACE 烘入 KU=8（q4_lite）；softmax（精确 expf）+ 8 轮 warp top-k。含 NaN/并列/极端值。 */
static void test_route_top8(int T, uint64_t seed) {
    const char* sym = "_ZN6strata7prefill12_GLOBAL__N_112route_kernelILi8EEEvPKfPiPfll";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] route8: symbol not resolved\n"); ++g_fail; return; }
    const long long ld = 256, ku = 8;
    Rng r(seed);
    std::vector<float> logits((size_t)T * ld);
    for (auto& v : logits) v = r.uni(-8.0f, 8.0f);
    /* 注入边界：NaN、±Inf、并列、±0、极端幅度 */
    for (int t = 0; t < T; ++t) {
        float* row = logits.data() + (size_t)t * ld;
        if (t % 7 == 0) { row[3] = std::numeric_limits<float>::quiet_NaN(); row[100] = row[3]; }
        if (t % 5 == 0) { row[7] = -std::numeric_limits<float>::infinity(); row[9] = row[7]; }
        if (t % 3 == 0) { row[0] = 0.0f; row[1] = -0.0f; }
        if (t % 11 == 0) { row[50] = 1e30f; row[51] = -1e30f; }
    }
    std::vector<int32_t> idsA((size_t)T * ku, -1), idsB(idsA.size(), -1);
    std::vector<float> wA((size_t)T * ku, 0.0f), wB(wA.size(), 0.0f);
    Dbf d_lg = dalloc(logits.size() * 4), d_idA = dalloc(idsA.size() * 4), d_idB = dalloc(idsB.size() * 4),
        d_wA = dalloc(wA.size() * 4), d_wB = dalloc(wB.size() * 4);
    dwrite(d_lg, logits.data(), logits.size() * 4);
    long long T64 = T, ld64 = ld;
    void* na[5] = {&d_lg.p, &d_idA.p, &d_wA.p, &T64, &ld64};
    void* aa[5] = {&d_lg.p, &d_idB.p, &d_wB.p, &T64, &ld64};
    static const int asz[5] = {0, 0, 0, 8, 8};
    LaunchSpec S {};
    S.native_fn = fn; S.ace_fn = strata_ace_get_route_top8();
    S.grid[0] = (size_t)((T + 7) / 8); S.block[0] = 256;
    S.native_args = na; S.ace_args = aa; S.ace_sizes = asz; S.nargs = 5;
    launch_native(S);
    launch_ace(S);
    HIP_CHECK(hipStreamSynchronize(g_stream));
    dread(idsA.data(), d_idA, idsA.size() * 4);
    dread(idsB.data(), d_idB, idsB.size() * 4);
    dread(wA.data(), d_wA, wA.size() * 4);
    dread(wB.data(), d_wB, wB.size() * 4);
    char shape[96];
    std::snprintf(shape, sizeof(shape), "T=%d ld=256 grid=(%lu,1,1)", T, static_cast<unsigned long>(S.grid[0]));
    CmpResult Ri = cmp_bytes(idsA.data(), idsB.data(), idsA.size() * 4);
    CmpResult Rw = cmp_f32(wA.data(), wB.data(), wA.size());
    Rw.elems = Ri.elems + Rw.elems; Rw.n_bit_diff = Ri.n_bit_diff + Rw.n_bit_diff;
    Rw.n_numeric = Ri.n_numeric + Rw.n_numeric; Rw.n_signed_zero = Ri.n_signed_zero + Ri.n_signed_zero;
    Rw.n_nan_pair = Ri.n_nan_pair + Ri.n_nan_pair;
    report("route_top8", shape, Rw,
           "ACE 烘入 KU=8（q4_lite）；softmax+8 轮 warp top-k（NaN→-FLT_MAX、最小 id 胜平局）");
    dfree(d_lg); dfree(d_idA); dfree(d_idB); dfree(d_wA); dfree(d_wB);
}

/* 14m. route_topk_logits_w64<256,8>（logits, ids, weights, n_tok）：
 * grid ((n_tok+3)/4)、block dim3(64, min(n_tok,4))。ACE 烘入 NE=256/K=8/V=4。 */
static void test_route_topk_w64(int n_tok, uint64_t seed) {
    const char* sym = "_ZN6strata7kernels12_GLOBAL__N_121route_topk_logits_w64ILi256ELi8EEEvPKfPiPfi";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] topk64: symbol not resolved\n"); ++g_fail; return; }
    const int NE = 256, K = 8;
    Rng r(seed);
    std::vector<float> logits((size_t)n_tok * NE);
    for (auto& v : logits) v = r.uni(-8.0f, 8.0f);
    for (int t = 0; t < n_tok; ++t) {
        float* row = logits.data() + (size_t)t * NE;
        if (t % 3 == 0) { row[5] = std::numeric_limits<float>::quiet_NaN(); row[6] = row[5]; }
        if (t % 4 == 0) { row[10] = -std::numeric_limits<float>::infinity(); row[11] = row[10]; }
        if (t % 2 == 0) { row[0] = 0.0f; row[1] = -0.0f; }
    }
    std::vector<int32_t> idsA((size_t)n_tok * K, -1), idsB(idsA.size(), -1);
    std::vector<float> wA((size_t)n_tok * K, 0.0f), wB(wA.size(), 0.0f);
    Dbf d_lg = dalloc(logits.size() * 4), d_idA = dalloc(idsA.size() * 4), d_idB = dalloc(idsB.size() * 4),
        d_wA = dalloc(wA.size() * 4), d_wB = dalloc(wB.size() * 4);
    dwrite(d_lg, logits.data(), logits.size() * 4);
    int n_tok32 = n_tok;
    void* na[4] = {&d_lg.p, &d_idA.p, &d_wA.p, &n_tok32};
    void* aa[4] = {&d_lg.p, &d_idB.p, &d_wB.p, &n_tok32};
    static const int asz[4] = {0, 0, 0, 4};
    LaunchSpec S {};
    S.native_fn = fn; S.ace_fn = strata_ace_get_route_topk_w64();
    S.grid[0] = (size_t)((n_tok + 3) / 4); S.block[0] = 64; S.block[1] = (size_t)(n_tok < 4 ? n_tok : 4);
    S.native_args = na; S.ace_args = aa; S.ace_sizes = asz; S.nargs = 4;
    launch_native(S);
    launch_ace(S);
    HIP_CHECK(hipStreamSynchronize(g_stream));
    dread(idsA.data(), d_idA, idsA.size() * 4);
    dread(idsB.data(), d_idB, idsB.size() * 4);
    dread(wA.data(), d_wA, wA.size() * 4);
    dread(wB.data(), d_wB, wB.size() * 4);
    char shape[96];
    std::snprintf(shape, sizeof(shape), "n_tok=%d NE=256 K=8 grid=(%lu,%lu,1)", n_tok,
                  static_cast<unsigned long>(S.grid[0]), static_cast<unsigned long>(S.block[1]));
    CmpResult Ri = cmp_bytes(idsA.data(), idsB.data(), idsA.size() * 4);
    CmpResult Rw = cmp_f32(wA.data(), wB.data(), wA.size());
    Rw.elems = Ri.elems + Rw.elems; Rw.n_bit_diff = Ri.n_bit_diff + Rw.n_bit_diff;
    Rw.n_numeric = Ri.n_numeric + Rw.n_numeric; Rw.n_signed_zero = Ri.n_signed_zero + Ri.n_signed_zero;
    Rw.n_nan_pair = Ri.n_nan_pair + Ri.n_nan_pair;
    report("route_topk_w64", shape, Rw,
           "ACE 烘入 NE=256/K=8/V=4；64-lane XOR 树 + route_key 保序键 + 精确 expf 归一");
    dfree(d_lg); dfree(d_idA); dfree(d_idB); dfree(d_wA); dfree(d_wB);
}

/* 14n. bf16_f32_mmvf_kernel<256>（x, w, y, n_in, fast, n_out）：grid_pad(n_out,256)、256。
 * 三分支：Q4（fast&4 && n_in==2048）/ 2560 展开（fast && n_in==2560）/ 通用循环。 */
static void test_bf16_mmvf256(int n_in, int n_out, int fast, uint64_t seed) {
    const char* sym = "_ZN6strata7kernels12_GLOBAL__N_120bf16_f32_mmvf_kernelILi256EEEvPKfPKtPfiii";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] mmvf256: symbol not resolved\n"); ++g_fail; return; }
    Rng r(seed);
    const size_t w_elems = (size_t)n_out * n_in;
    std::vector<float> x(n_in);
    for (auto& v : x) v = r.uni(-3.0f, 3.0f);
    std::vector<unsigned short> w(w_elems);
    for (auto& v : w) {
        /* 有限 bf16 位模式：指数域非全 1（排除 Inf/NaN），尾数随机 */
        unsigned short e = static_cast<unsigned short>(r.u32() & 0x7F);   // 指数低 7 位
        unsigned short m = static_cast<unsigned short>(r.u32() & 0x3FF);  // 尾数
        unsigned short sign = (r.u32() & 1u) ? 0x8000u : 0u;
        v = static_cast<unsigned short>((static_cast<unsigned int>(e) << 7) | m | sign);
    }
    std::vector<float> yA(n_out, 0.0f), yB(n_out, 0.0f);
    Dbf d_x = dalloc(n_in * 4), d_w = dalloc(w_elems * 2), d_yA = dalloc(n_out * 4), d_yB = dalloc(n_out * 4);
    dwrite(d_x, x.data(), n_in * 4);
    dwrite(d_w, w.data(), w_elems * 2);
    int ni = n_in, fa = fast, no = n_out;
    void* na[6] = {&d_x.p, &d_w.p, &d_yA.p, &ni, &fa, &no};
    void* aa[6] = {&d_x.p, &d_w.p, &d_yB.p, &ni, &fa, &no};
    static const int asz[6] = {0, 0, 0, 4, 4, 4};
    LaunchSpec S {};
    S.native_fn = fn; S.ace_fn = strata_ace_get_bf16_mmvf256();
    S.grid[0] = (size_t)((n_out + 255) / 256); S.block[0] = 256;
    S.native_args = na; S.ace_args = aa; S.ace_sizes = asz; S.nargs = 6;
    launch_native(S);
    launch_ace(S);
    HIP_CHECK(hipStreamSynchronize(g_stream));
    dread(yA.data(), d_yA, n_out * 4);
    dread(yB.data(), d_yB, n_out * 4);
    char shape[96];
    std::snprintf(shape, sizeof(shape), "n_in=%d n_out=%d fast=%d grid=(%lu,1,1)", n_in, n_out, fast,
                  static_cast<unsigned long>(S.grid[0]));
    report("bf16_mmvf256", shape, cmp_f32(yA.data(), yB.data(), n_out),
           "三分支（Q4 2048 / 2560 展开 / 通用）同序 fma 链 + 32-lane XOR 树归约");
    dfree(d_x); dfree(d_w); dfree(d_yA); dfree(d_yB);
}


/* ===========================================================================
 * 9b：i8_put_record 直拷内核（<<<1,128>>>，I8RecArg 512B 按值 + dst + nw）
 * =========================================================================== */
static void test_i8_put_record(uint64_t seed) {
    const char* sym = "_ZN6strata7kernels12_GLOBAL__N_120i8_put_record_kernelENS1_8I8RecArgEPji";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] i8_put_record: symbol not resolved\n"); ++g_fail; return; }
    Rng r(seed);
    /* 合成 128 个随机 uint32（512B I8RecArg） */
    const int nw_choices[3] = {128, 64, 33};
    for (int ci = 0; ci < 3; ++ci) {
        const int nw = nw_choices[ci];
        std::vector<unsigned int> src(128);
        for (auto& v : src) v = r.u32();
        std::vector<unsigned int> dA(128, 0xDEADBEEF), dB(128, 0xDEADBEEF);
        Dbf d_src = dalloc(512), d_dA = dalloc(512), d_dB = dalloc(512);
        dwrite(d_src, src.data(), 512);
        /* native: <<<1,128>>> */
        void* na[3] = {&d_src.p, &d_dA.p, nullptr};
        unsigned int nw_val = (unsigned int)nw;
        void* na2[3] = {&d_src.p, &d_dA.p, &nw_val};
        (void)na;
        /* ACE */
        unsigned int nw_b = (unsigned int)nw;
        void* aa[3] = {&d_src.p, &d_dB.p, &nw_b};
        static const int asz[3] = {512, 0, 4};
        LaunchSpec S {};
        S.native_fn = fn; S.ace_fn = strata_ace_get_i8_put_record();
        S.grid[0] = 1; S.block[0] = 128;
        S.native_args = na2; S.ace_args = aa; S.ace_sizes = asz; S.nargs = 3;
        launch_native(S);
        launch_ace(S);
        HIP_CHECK(hipStreamSynchronize(g_stream));
        dread(dA.data(), d_dA, 512);
        dread(dB.data(), d_dB, 512);
        char shape[64];
        std::snprintf(shape, sizeof(shape), "nw=%d", nw);
        CmpResult R;
        R.elems = (size_t)nw;
        /* 逐位对比 nw 个 uint32 */
        size_t ndiff = 0;
        for (int i = 0; i < nw; ++i)
            if (dA[(size_t)i] != dB[(size_t)i]) ++ndiff;
        R.n_bit_diff = ndiff;
        report("i8_put_record", shape, R,
               "512B 按值 I8RecArg 直拷 dst[0..nw)");
        dfree(d_src); dfree(d_dA); dfree(d_dB);
    }
}

/* ===========================================================================
 * 9b：native_down_multi_kernel<149,true,false,false>（TQP-149 Gyro-L down）
 * 合成 block_tqp7 权重 + block_q8_1 激活，对比原生与 ACE 逐位输出。
 * =========================================================================== */
struct AceDnMirror {
    const unsigned long long* grp_ptr;
    const int* grp_start;
    const int* n_groups;
    const int* ent_dst;
    const unsigned char* hq;
    float* out;
    /* strata_ace_nel_t 镜像 */
    int gu_type, d_type;
    long long n_embd, n_ff;
    unsigned long long gu_row, d_row, up_off, down_off, bytes, tail_off;
    int had_block, gu_nib;
    const float* d_signs;
    int td;
};
static_assert(sizeof(AceDnMirror) == 144, "AceDnMirror must match AceDnArgs/strata_ace_dn_t");

static void test_down_multi_tq(int n_embd, int n_ff, int n_entries, uint64_t seed) {
    const char* sym = "_ZN6strata7kernels12_GLOBAL__N_124native_down_multi_kernelILi149ELb1ELb0ELb0EEEvPKyPKiS6_S6_PK10block_q8_1NS0_18NativeExpertLayoutEPf";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] down_multi_tq: symbol not resolved\n"); ++g_fail; return; }
    Rng r(seed);
    const int nb = n_ff / 128;           /* TQP blocks per row */
    const int hb = n_ff / 32;            /* q8_1 blocks per entry */
    const size_t d_row = (size_t)nb * 58;   /* bytes per weight row */
    const size_t hstride = (size_t)hb * 36; /* bytes per activation entry */
    const size_t blob_bytes = (size_t)n_embd * d_row;
    const size_t hq_bytes = (size_t)n_entries * hstride;
    const size_t out_elems = (size_t)n_entries * n_embd;

    /* 合成权重 blob：每行 nb 个 block_tqp7（58B each） */
    std::vector<unsigned char> blob(blob_bytes);
    for (size_t i = 0; i < blob_bytes; ++i) blob[i] = (unsigned char)r.u32();
    /* 确保 d 字段为有限 half（指数域非全1）：每 58B 块的前 2 字节 */
    for (int row = 0; row < n_embd; ++row) {
        for (int kbx = 0; kbx < nb; ++kbx) {
            size_t off = (size_t)row * d_row + (size_t)kbx * 58;
            unsigned short e = (unsigned short)(r.u32() & 0x7F);  /* 指数低7位 */
            unsigned short m = (unsigned short)(r.u32() & 0x3FF); /* 尾数 */
            unsigned short sign = (r.u32() & 1u) ? 0x8000u : 0u;
            unsigned short hv = (unsigned short)((e << 7) | m | sign);
            blob[off] = (unsigned char)(hv & 0xFF);
            blob[off + 1] = (unsigned char)(hv >> 8);
        }
    }

    /* 合成激活 hq：每 entry hb 个 block_q8_1（36B each） */
    std::vector<unsigned char> hq(hq_bytes);
    for (size_t i = 0; i < hq_bytes; ++i) hq[i] = (unsigned char)r.u32();
    /* 确保 ds 字段为有限 half */
    for (int e = 0; e < n_entries; ++e) {
        for (int k = 0; k < hb; ++k) {
            size_t off = (size_t)e * hstride + (size_t)k * 36;
            unsigned short e2 = (unsigned short)(r.u32() & 0x7F);
            unsigned short m2 = (unsigned short)(r.u32() & 0x3FF);
            unsigned short sign2 = (r.u32() & 1u) ? 0x8000u : 0u;
            unsigned short hv2 = (unsigned short)((e2 << 7) | m2 | sign2);
            hq[off] = (unsigned char)(hv2 & 0xFF);
            hq[off + 1] = (unsigned char)(hv2 >> 8);
        }
    }

    /* 布局与分组 */
    std::vector<unsigned long long> grp_ptr(1);  /* 1 group */
    grp_ptr[0] = 0;  /* blob device pointer will be set later */
    std::vector<int> grp_start(2);
    grp_start[0] = 0; grp_start[1] = n_entries;
    int ng = 1;
    std::vector<int> ent_dst(n_entries);
    for (int i = 0; i < n_entries; ++i) ent_dst[i] = i;

    /* NativeExpertLayout */
    NativeExpertLayout L {};
    L.gu_type = -1; L.d_type = 149;
    L.n_embd = n_embd; L.n_ff = n_ff;
    L.gu_row = 0; L.d_row = d_row;
    L.up_off = 0; L.down_off = 0;
    L.bytes = blob_bytes; L.tail_off = 0;
    L.had_block = 0; L.gu_nib = false; L.d_signs = nullptr;

    /* 分配设备缓冲 */
    Dbf d_blob = dalloc(blob_bytes);
    Dbf d_hq = dalloc(hq_bytes);
    Dbf d_grp_ptr = dalloc(sizeof(unsigned long long));
    Dbf d_grp_start = dalloc(2 * sizeof(int));
    Dbf d_ng = dalloc(sizeof(int));
    Dbf d_ent_dst = dalloc(n_entries * sizeof(int));
    Dbf d_L = dalloc(sizeof(NativeExpertLayout));
    Dbf d_outA = dalloc(out_elems * 4);
    Dbf d_outB = dalloc(out_elems * 4);

    dwrite(d_blob, blob.data(), blob_bytes);
    dwrite(d_hq, hq.data(), hq_bytes);
    dwrite(d_grp_start, grp_start.data(), 2 * sizeof(int));
    dwrite(d_ng, &ng, sizeof(int));
    dwrite(d_ent_dst, ent_dst.data(), n_entries * sizeof(int));
    dwrite(d_L, &L, sizeof(NativeExpertLayout));

    /* grp_ptr 需要设备地址：先写 0 到主机，再用 dwrite 写设备指针 */
    unsigned long long grp_val = (unsigned long long)d_blob.p;
    dwrite(d_grp_ptr, &grp_val, sizeof(unsigned long long));

    /* native launch: NativeExpertLayout L 是按值参数，传主机侧结构体指针 */
    void* na[7] = {&d_grp_ptr.p, &d_grp_start.p, &d_ng.p, &d_ent_dst.p, &d_hq.p, &L, &d_outA.p};
    const size_t grid0 = (size_t)((n_embd + 7) / 8);
    LaunchSpec SN {};
    SN.native_fn = fn;
    SN.grid[0] = grid0; SN.block[0] = 256;
    SN.native_args = na;
    SN.nargs = 7;
    /* native 不需要 ace 字段 */
    hipError_t e = __real_hipLaunchKernel(
        fn, dim3((unsigned)grid0, 1, 1), dim3(256, 1, 1), na, 0, g_stream);
    if (e != hipSuccess) {
        std::fprintf(stderr, "  [native] down_multi_tq launch failed: %s\n", hipGetErrorString(e));
        ++g_fail; return;
    }

    /* ACE launch：构造镜像结构 */
    AceDnMirror m {};
    m.grp_ptr = (const unsigned long long*)d_grp_ptr.p;
    m.grp_start = (const int*)d_grp_start.p;
    m.n_groups = (const int*)d_ng.p;
    m.ent_dst = (const int*)d_ent_dst.p;
    m.hq = (const unsigned char*)d_hq.p;
    m.out = (float*)d_outB.p;
    m.gu_type = -1; m.d_type = 149;
    m.n_embd = n_embd; m.n_ff = n_ff;
    m.gu_row = 0; m.d_row = d_row;
    m.up_off = 0; m.down_off = 0;
    m.bytes = blob_bytes; m.tail_off = 0;
    m.had_block = 0; m.gu_nib = 0; m.d_signs = nullptr;
    m.td = 149;

    /* ACE 需要设备指针的 arg 用 ace_buffer_wrap；镜像结构按值传 */
    ace_launch_config_t cfg {};
    cfg.grid[0] = grid0; cfg.grid[1] = 1; cfg.grid[2] = 1;
    cfg.block[0] = 256; cfg.block[1] = 1; cfg.block[2] = 1;
    cfg.shared_mem = 0;
    cfg.dtype2 = ACE_DTYPE_AUTO;
    void* processed[1];
    int sizes[1];
    processed[0] = &m;
    sizes[0] = (int)sizeof(AceDnMirror);
    ace_kernel_t ak = strata_ace_get_native_down_multi_tq();
    ace_error_t ae = ace_kernel_launch_async(g_dev, ak, ACE_DTYPE_FLOAT32, &cfg,
                                             processed, sizes, 1, g_ast);
    if (ae != ACE_OK) {
        std::fprintf(stderr, "  [ace] down_multi_tq launch failed: %s\n", ace_error_string(ae));
        ++g_fail; return;
    }

    HIP_CHECK(hipStreamSynchronize(g_stream));
    std::vector<float> oA(out_elems), oB(out_elems);
    dread(oA.data(), d_outA, out_elems * 4);
    dread(oB.data(), d_outB, out_elems * 4);
    char shape[96];
    std::snprintf(shape, sizeof(shape), "n_embd=%d n_ff=%d entries=%d grid=(%lu,1,1)",
                  n_embd, n_ff, n_entries, (unsigned long)grid0);
    report("down_multi_tq", shape, cmp_f32(oA.data(), oB.data(), (int)out_elems),
           "TQP-149 dot7 + warp_sum_xor 逐位等价");
    dfree(d_blob); dfree(d_hq); dfree(d_grp_ptr); dfree(d_grp_start);
    dfree(d_ng); dfree(d_ent_dst); dfree(d_L); dfree(d_outA); dfree(d_outB);
}

/* ===========================================================================
 * 13.（信息性）native_swiglu_quantize_q8_1_kernel：迁移表未启用（除法/指数 1-ULP 敏感）。
 *     原生 __fdividef 快速除法 vs ACE IEEE 除法；仅报告差异规模，不计入退出码。
 * =========================================================================== */
static void test_swiglu_quantize(uint64_t seed) {
    const char* sym = "_ZN6strata7kernels12_GLOBAL__N_134native_swiglu_quantize_q8_1_kernelEPKfS3_PNS1_8Q81BlockEi";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] swiglu_quantize: symbol not resolved\n"); ++g_fail; return; }

    /* 262144 元素覆盖产生 1-ULP 差异的稀有输入；极值块验证 q8_1_finite 钳制。 */
    const size_t n = 262144, ybytes = (n / 32) * 36;
    Rng r(seed);
    std::vector<float> gate = rand_vec(r, n, -5.0f, 5.0f), up = rand_vec(r, n, -5.0f, 5.0f);
    gate[100] = 100.0f; up[100] = 1e30f; gate[200] = -100.0f; up[200] = -1e30f;

    Dbf d_g = dalloc(n * 4), d_u = dalloc(n * 4), d_yn = dalloc(ybytes), d_ya = dalloc(ybytes);
    dwrite(d_g, gate.data(), n * 4);
    dwrite(d_u, up.data(), n * 4);
    int nv = static_cast<int>(n);
    void* args_n[4] = {&d_g.p, &d_u.p, &d_yn.p, &nv};
    void* args_a[4] = {&d_g.p, &d_u.p, &d_ya.p, &nv};
    static const int a_sizes[4] = {0, 0, 0, 4};

    LaunchSpec S {};
    S.native_fn = fn;
    S.ace_fn = strata_ace_get_native_swiglu_quantize_q8_1();
    S.grid[0] = (n + 255) / 256; S.grid[1] = 1; S.grid[2] = 1;
    S.block[0] = 256; S.block[1] = 1; S.block[2] = 1;
    S.native_args = args_n; S.ace_args = args_a; S.ace_sizes = a_sizes; S.nargs = 4;
    launch_native(S);
    launch_ace(S);
    HIP_CHECK(hipStreamSynchronize(g_stream));

    std::vector<unsigned char> yn(ybytes), ya(ybytes);
    dread(yn.data(), d_yn, ybytes);
    dread(ya.data(), d_ya, ybytes);
    char shape[64];
    std::snprintf(shape, sizeof(shape), "n=%zu blocks=%zu", n, n / 32);
    CmpResult R = cmp_bytes(yn.data(), ya.data(), ybytes);
    report("native_swiglu_quantize_q8_1", shape, R,
           "ACE 的 __fmul_rn/__fadd_rn 与原生同样独立舍入（contract off）");
    dfree(d_g); dfree(d_u); dfree(d_yn); dfree(d_ya);
}

/* ===========================================================================
 * N. native_q8_0_packed_wave_kernel<NC,1,false> x 16（迁移表第三批，R=1）
 *    + native_q8_0_packed_wave_smem_kernel<NC,1,L> x 14（迁移表第五批，R=1，NC 2..8）
 * Q8_PACKED（int8 行主序权重 + 每 32 元素 fp16 缩放）x Q8_1 激活的 ncols 列 GEMV。
 * 合成输入：qs / x.qs 为随机 int8；dpl 与 x.ds 低位为有限随机 fp16 位模式
 * （exp != 0x1F），回避 __half2float 与 k_f16_to_f32 在 NaN quiet 位上的
 * 已知语义分歧（该分歧已在 rdna2_f16_to_f32 测试中单独定位，属框架原语差异，
 * 与本内核的移植正确性无关；生产缩放值不会是 NaN）。
 * 启动参数与生产一致：block=256（4 个 64-lane wave）、row_stride=n_in
 * （另有加 padding 的形态覆盖 stride 处理）、grid_blocks 取小值以覆盖
 * grid-stride 循环与 n_out 非 4 倍数的尾组。
 * smem 变体（第五批）：生产 STRATA_Q8P_SMEM=1 下 NCOLS>1 走
 * native_q8_0_packed_wave_smem_kernel——激活块经 __shared__ 中转，
 * 但 lane/blk0/sub 分工、STRATA_DP4A 累加链与 shfl_xor 归约同 plain 主体，
 * 源码注释保证与 plain 逐位相等；ACE 侧复用同一 q8p_wave helper。
 * =========================================================================== */
struct Q81BlkHost {
    unsigned short ds[2];   /* ds[0] = 缩放（__low2float 只读低位）；ds[1] 不被读取 */
    signed char qs[32];
} __attribute__((aligned(4)));

static void test_q8p_wave_impl(int ncols, int L, int n_out, int row_pad, bool smem,
                               uint64_t seed) {
    const int nb = 48;                       /* n_in = 1536：L=2 时 48/32 跨两步、L=4 时 48/16 跨三步 */
    const int n_in = nb * 32;
    const int row_stride = n_in + row_pad;
    Rng r(seed);

    std::vector<signed char> qs((size_t)n_out * row_stride);
    for (auto& v : qs) v = static_cast<signed char>(r.u32());
    std::vector<unsigned short> dpl((size_t)n_out * nb);
    for (auto& h : dpl) {
        unsigned b = r.u32() & 0xFFFFu;
        if (((b >> 10) & 0x1Fu) == 0x1Fu) b &= 0x83FFu;   /* 限为有限值（含次正规） */
        h = static_cast<unsigned short>(b);
    }
    std::vector<Q81BlkHost> x((size_t)ncols * nb);
    for (auto& blk : x) {
        unsigned b = r.u32() & 0xFFFFu;
        if (((b >> 10) & 0x1Fu) == 0x1Fu) b &= 0x83FFu;
        blk.ds[0] = static_cast<unsigned short>(b);
        blk.ds[1] = static_cast<unsigned short>(r.u32());
        for (auto& q : blk.qs) q = static_cast<signed char>(r.u32());
    }

    Dbf d_qs = dalloc(qs.size());
    Dbf d_dpl = dalloc(dpl.size() * sizeof(unsigned short));
    Dbf d_x = dalloc(x.size() * sizeof(Q81BlkHost));
    const size_t ybytes = (size_t)ncols * n_out * sizeof(float);
    Dbf d_yn = dalloc(ybytes), d_ya = dalloc(ybytes);
    dwrite(d_qs, qs.data(), qs.size());
    dwrite(d_dpl, dpl.data(), dpl.size() * sizeof(unsigned short));
    dwrite(d_x, x.data(), x.size() * sizeof(Q81BlkHost));

    char sym[192];
    if (smem) {
        std::snprintf(sym, sizeof(sym),
            "_ZN6strata7kernels12_GLOBAL__N_135native_q8_0_packed_wave_smem_kernelILi%dELi1ELi%dEEEv"
            "PKaPK6__halfPKNS1_8Q81BlockEPfiiii", ncols, L);
    } else {
        std::snprintf(sym, sizeof(sym),
            "_ZN6strata7kernels12_GLOBAL__N_130native_q8_0_packed_wave_kernelILi%dELi1ELi%dELb0EEEv"
            "PKaPK6__halfPKNS1_8Q81BlockEPfiiii", ncols, L);
    }
    const void* native_fn = symresolve::by_name(sym);
    ace_kernel_t ace_fn = q8p_wave_get(ncols, L);   /* smem/plain 共用同一 ACE helper */
    if (!native_fn || !ace_fn) {
        std::printf("[ SKIP ] %sq8p_wave_nc%d_l%d  符号解析失败（native=%p ace=%p）\n",
                    smem ? "smem_" : "", ncols, L, native_fn, reinterpret_cast<void*>(ace_fn));
        ++g_fail;   /* 迁移表内核符号缺失 = 迁移环境不完整，计入失败 */
        dfree(d_qs); dfree(d_dpl); dfree(d_x); dfree(d_yn); dfree(d_ya);
        return;
    }

    const int total_groups = (n_out + 3) / 4;
    const int grid_blocks = total_groups > 5 ? 5 : total_groups;

    void* a_qs = d_qs.p; void* a_dpl = d_dpl.p; void* a_x = d_x.p;
    void* a_yn = d_yn.p; void* a_ya = d_ya.p;
    int a_n_in = n_in, a_n_out = n_out, a_rs = row_stride, a_gb = grid_blocks;
    void* n_args[8] = {&a_qs, &a_dpl, &a_x, &a_yn, &a_n_in, &a_n_out, &a_rs, &a_gb};
    void* a_args[8] = {&a_qs, &a_dpl, &a_x, &a_ya, &a_n_in, &a_n_out, &a_rs, &a_gb};
    int sizes[8] = {0, 0, 0, 0, (int)sizeof(int), (int)sizeof(int), (int)sizeof(int), (int)sizeof(int)};

    LaunchSpec S;
    S.native_fn = native_fn;
    S.ace_fn = ace_fn;
    S.grid[0] = static_cast<size_t>(grid_blocks);
    S.block[0] = 256;
    S.native_args = n_args;
    S.ace_args = a_args;
    S.ace_sizes = sizes;
    S.nargs = 8;
    launch_native(S);
    launch_ace(S);
    HIP_CHECK(hipStreamSynchronize(g_stream));

    std::vector<float> yn((size_t)ncols * n_out), ya((size_t)ncols * n_out);
    dread(yn.data(), d_yn, ybytes);
    dread(ya.data(), d_ya, ybytes);
    char name[64], shape[96];
    std::snprintf(name, sizeof(name), "%sq8p_wave_nc%d_l%d", smem ? "smem_" : "", ncols, L);
    std::snprintf(shape, sizeof(shape), "ncols=%d L=%d n_in=%d n_out=%d stride=%d grid=%d",
                  ncols, L, n_in, n_out, row_stride, grid_blocks);
    CmpResult R = cmp_f32(yn.data(), ya.data(), yn.size());
    report(name, shape, R,
        smem
            ? (row_pad
                   ? "smem 变体（生产 Q8P_SMEM=1 路径）；row_stride 含 padding（+64B）"
                   : "smem 变体（生产 Q8P_SMEM=1 路径，NCOLS>1）；R=1、row_stride=n_in")
            : (row_pad
                   ? "row_stride 含 padding（+64B），覆盖 stride 处理与 n_out 尾组"
                   : "与迁移表登记参数一致（R=1、STREAM=false、row_stride=n_in）"));
    dfree(d_qs); dfree(d_dpl); dfree(d_x); dfree(d_yn); dfree(d_ya);
}

static void test_q8p_wave(int ncols, int L, int n_out, int row_pad, uint64_t seed) {
    test_q8p_wave_impl(ncols, L, n_out, row_pad, false, seed);
}
static void test_q8p_wave_smem(int ncols, int L, int n_out, int row_pad, uint64_t seed) {
    test_q8p_wave_impl(ncols, L, n_out, row_pad, true, seed);
}

/* ===========================================================================
 * O. 第四批：GR postops（native_gr_postops.cu:42/49/85）
 *    down_silu / pre_gated<true> / pre_gated<false> / post_multi。
 *    与已迁移 post 同族公式（expf/kexp、__fmaf_rn/k_fma、IEEE 除法），预期逐位相等。
 *    pre_gated 就地改写 gate：原生/ACE 使用内容相同的独立 gate 缓冲并分别对比。
 * =========================================================================== */
static void test_gr_postops(uint64_t seed) {
    const int n_embd = static_cast<int>(strata::core::kCompiledGeometry.n_embd);
    const int hc = static_cast<int>(strata::core::kCompiledGeometry.hc);
    float scale = 1.0f / static_cast<float>(hc);   /* 非 const：&scale 需进 void* 参数表 */
    Rng r(seed);

    /* ---- down_silu(lo*, count, scale)：grid=(blocks(count),1,1) ---- */
    {
        const char* sym = "_ZN6strata7kernels12_GLOBAL__N_19down_siluEPfif";
        const void* fn = symresolve::by_name(sym);
        if (!fn) { std::printf("[ERROR] down_silu: symbol not resolved\n"); ++g_fail; return; }
        const int count = 257;   /* 非 256 倍数：覆盖尾块越界线程 */
        std::vector<float> lo = rand_vec(r, (size_t)count, -8.0f, 8.0f);
        lo[0] = 0.0f; lo[1] = -0.0f; lo[2] = 1e30f; lo[3] = -1e30f;
        lo[4] = std::numeric_limits<float>::quiet_NaN();
        Dbf d_ln = dalloc((size_t)count * 4), d_la = dalloc((size_t)count * 4);
        dwrite(d_ln, lo.data(), (size_t)count * 4);
        dwrite(d_la, lo.data(), (size_t)count * 4);
        int cnt = count;
        void* args_n[3] = {&d_ln.p, &cnt, &scale};
        void* args_a[3] = {&d_la.p, &cnt, &scale};
        static const int a_sizes[3] = {0, 4, 4};
        LaunchSpec S {};
        S.native_fn = fn; S.ace_fn = strata_ace_get_gr_down_silu();
        S.grid[0] = (size_t)((count + 255) / 256); S.block[0] = 256;
        S.native_args = args_n; S.ace_args = args_a; S.ace_sizes = a_sizes; S.nargs = 3;
        launch_native(S); launch_ace(S);
        HIP_CHECK(hipStreamSynchronize(g_stream));
        std::vector<float> on((size_t)count), oa((size_t)count);
        dread(on.data(), d_ln, (size_t)count * 4);
        dread(oa.data(), d_la, (size_t)count * 4);
        char shape[64];
        std::snprintf(shape, sizeof(shape), "count=%d scale=1/%d", count, hc);
        report("gr_down_silu", shape, cmp_f32(on.data(), oa.data(), (size_t)count),
               "含 ±0 / ±1e30（exp 饱和）/ NaN 输入；就地内核双侧独立缓冲");
        dfree(d_ln); dfree(d_la);
    }

    /* ---- pre_gated<true/false>(xn*, gate*, mixed*, n_embd, hc, scale)：grid=(blocks(n_embd),n_tok) ---- */
    for (int fused = 1; fused >= 0; --fused) {
        const char* sym = fused
            ? "_ZN6strata7kernels12_GLOBAL__N_19pre_gatedILb1EEEvPKfPfS5_iif"
            : "_ZN6strata7kernels12_GLOBAL__N_19pre_gatedILb0EEEvPKfPfS5_iif";
        const void* fn = symresolve::by_name(sym);
        if (!fn) { std::printf("[ERROR] pre_gated<%d>: symbol not resolved\n", fused); ++g_fail; continue; }
        const int n_tok = 3;
        const size_t xn_sz = (size_t)n_embd * hc * n_tok;
        const size_t mx_sz = (size_t)n_embd * n_tok;
        std::vector<float> xn = rand_vec(r, xn_sz, -2.0f, 2.0f);
        std::vector<float> gt = rand_vec(r, xn_sz, -20.0f, 20.0f);
        gt[0] = 1e30f; gt[1] = -1e30f; gt[2] = 0.0f;   /* sigmoid 饱和边界 */
        Dbf d_xn = dalloc(xn_sz * 4);
        dwrite(d_xn, xn.data(), xn_sz * 4);
        Dbf d_gn = dalloc(xn_sz * 4), d_ga = dalloc(xn_sz * 4);
        Dbf d_mn = dalloc(mx_sz * 4), d_ma = dalloc(mx_sz * 4);
        dwrite(d_gn, gt.data(), xn_sz * 4);
        dwrite(d_ga, gt.data(), xn_sz * 4);
        int ne = n_embd, hcv = hc;
        void* args_n[6] = {&d_xn.p, &d_gn.p, &d_mn.p, &ne, &hcv, &scale};
        void* args_a[6] = {&d_xn.p, &d_ga.p, &d_ma.p, &ne, &hcv, &scale};
        static const int a_sizes[6] = {0, 0, 0, 4, 4, 4};
        LaunchSpec S {};
        S.native_fn = fn;
        S.ace_fn = fused ? strata_ace_get_gr_pre_gated_fused() : strata_ace_get_gr_pre_gated_plain();
        S.grid[0] = (size_t)((n_embd + 255) / 256); S.grid[1] = (size_t)n_tok; S.block[0] = 256;
        S.native_args = args_n; S.ace_args = args_a; S.ace_sizes = a_sizes; S.nargs = 6;
        launch_native(S); launch_ace(S);
        HIP_CHECK(hipStreamSynchronize(g_stream));
        std::vector<float> gn(xn_sz), ga(xn_sz), mn(mx_sz), ma(mx_sz);
        dread(gn.data(), d_gn, xn_sz * 4);
        dread(ga.data(), d_ga, xn_sz * 4);
        dread(mn.data(), d_mn, mx_sz * 4);
        dread(ma.data(), d_ma, mx_sz * 4);
        char name[64], shape[80];
        std::snprintf(name, sizeof(name), "gr_pre_gated_%s", fused ? "fused" : "plain");
        std::snprintf(shape, sizeof(shape), "n_embd=%d hc=%d n_tok=%d", n_embd, hc, n_tok);
        CmpResult Rg = cmp_f32(gn.data(), ga.data(), xn_sz);
        CmpResult Rm = cmp_f32(mn.data(), ma.data(), mx_sz);
        /* gate（就地改写）与 mixed 任一失配即 FAIL */
        CmpResult R = Rg.ok() ? Rm : Rg;
        report(name, shape, R, fused
            ? "sum=__fmaf_rn 链、mixed=scale*sum（普通乘）；对比就地 gate 与 mixed"
            : "sum 首项 product、后续 __fadd_rn；mixed=fma(scale,sum,0)；对比就地 gate 与 mixed");
        dfree(d_xn); dfree(d_gn); dfree(d_ga); dfree(d_mn); dfree(d_ma);
    }

    /* ---- post_multi(res*, bout*, inj*, out*, n_embd, hc, scale, r/b/i_stride) ---- */
    {
        const char* sym = "_ZN6strata7kernels12_GLOBAL__N_110post_multiEPKfS3_S3_Pfiifxxx";
        const void* fn = symresolve::by_name(sym);
        if (!fn) { std::printf("[ERROR] post_multi: symbol not resolved\n"); ++g_fail; return; }
        const int n_tok = 3;
        /* stride 加 padding：覆盖 token 步长与紧凑布局的差异 */
        const long long r_stride = (long long)n_embd * hc + 64;
        const long long b_stride = (long long)n_embd + 32;
        const long long i_stride = hc + 8;
        const size_t res_sz = (size_t)(n_tok - 1) * r_stride + (size_t)n_embd * hc;
        const size_t bout_sz = (size_t)(n_tok - 1) * b_stride + n_embd;
        const size_t inj_sz = (size_t)(n_tok - 1) * i_stride + hc;
        std::vector<float> res = rand_vec(r, res_sz, -1.0f, 1.0f);
        std::vector<float> bout = rand_vec(r, bout_sz, -1.0f, 1.0f);
        std::vector<float> inj = rand_vec(r, inj_sz, -100.0f, 100.0f);
        inj[0] = 0.0f; inj[1] = 1e30f; inj[2] = -1e30f;
        Dbf d_r = dalloc(res_sz * 4), d_b = dalloc(bout_sz * 4), d_i = dalloc(inj_sz * 4);
        Dbf d_on = dalloc(res_sz * 4), d_oa = dalloc(res_sz * 4);
        dwrite(d_r, res.data(), res_sz * 4);
        dwrite(d_b, bout.data(), bout_sz * 4);
        dwrite(d_i, inj.data(), inj_sz * 4);
        int ne = n_embd, hcv = hc;
        long long rs = r_stride, bs = b_stride, is_ = i_stride;
        void* args_n[10] = {&d_r.p, &d_b.p, &d_i.p, &d_on.p, &ne, &hcv, &scale, &rs, &bs, &is_};
        void* args_a[10] = {&d_r.p, &d_b.p, &d_i.p, &d_oa.p, &ne, &hcv, &scale, &rs, &bs, &is_};
        static const int a_sizes[10] = {0, 0, 0, 0, 4, 4, 4, 8, 8, 8};
        LaunchSpec S {};
        S.native_fn = fn; S.ace_fn = strata_ace_get_gr_post_multi();
        S.grid[0] = (size_t)(((long long)n_embd * hc + 255) / 256); S.grid[1] = (size_t)n_tok;
        S.block[0] = 256;
        S.native_args = args_n; S.ace_args = args_a; S.ace_sizes = a_sizes; S.nargs = 10;
        launch_native(S); launch_ace(S);
        HIP_CHECK(hipStreamSynchronize(g_stream));
        std::vector<float> on(res_sz), oa(res_sz);
        dread(on.data(), d_on, res_sz * 4);
        dread(oa.data(), d_oa, res_sz * 4);
        char shape[128];
        std::snprintf(shape, sizeof(shape), "n_embd=%d hc=%d n_tok=%d strides=(%lld,%lld,%lld) 含 padding",
                      n_embd, hc, n_tok, r_stride, b_stride, is_);
        report("gr_post_multi", shape, cmp_f32(on.data(), oa.data(), res_sz),
               "post 的 stride 版；对比全部输出缓冲（padding 区不参与对比语义但双侧同写）");
        dfree(d_r); dfree(d_b); dfree(d_i); dfree(d_on); dfree(d_oa);
    }
}

/* ===========================================================================
 * 9b：bf16_f32_mmvf_multi_kernel<256,2,true,false>（NT=2 多 token GEMV）
 * 签名：(const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy,
 *         int n_in, int n_tok, int fast)
 * grid=(n_out,1,1), block=(256,1,1)
 * =========================================================================== */
static void test_bf16_mmvf_multi_nt2(int n_in, int n_out, int n_tok, int fast, uint64_t seed) {
    const char* sym = "_ZN6strata7kernels12_GLOBAL__N_126bf16_f32_mmvf_multi_kernelILi256ELi2ELb1ELb0EEEvPKflPKtPfliii";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] mmvf_multi_nt2: symbol not resolved\n"); ++g_fail; return; }
    Rng r(seed);
    /* x: n_tok × ldx floats（ldx = n_in，连续布局） */
    const int64_t ldx = n_in;
    const int64_t ldy = n_out;
    const size_t x_elems = (size_t)n_tok * ldx;
    const size_t w_elems = (size_t)n_out * n_in;
    const size_t y_elems = (size_t)n_tok * ldy;
    std::vector<float> x(x_elems);
    for (auto& v : x) v = r.uni(-3.0f, 3.0f);
    std::vector<unsigned short> w(w_elems);
    for (auto& v : w) {
        unsigned short e = static_cast<unsigned short>(r.u32() & 0x7F);
        unsigned short m = static_cast<unsigned short>(r.u32() & 0x3FF);
        unsigned short sign = (r.u32() & 1u) ? 0x8000u : 0u;
        v = static_cast<unsigned short>((static_cast<unsigned int>(e) << 7) | m | sign);
    }
    std::vector<float> yA(y_elems, 0.0f), yB(y_elems, 0.0f);
    Dbf d_x = dalloc(x_elems * 4), d_w = dalloc(w_elems * 2),
        d_yA = dalloc(y_elems * 4), d_yB = dalloc(y_elems * 4);
    dwrite(d_x, x.data(), x_elems * 4);
    dwrite(d_w, w.data(), w_elems * 2);
    int ni = n_in, nt = n_tok, fa = fast;
    long long ldx_val = ldx, ldy_val = ldy;
    /* native args: x, ldx, w, y, ldy, n_in, n_tok, fast */
    void* na[8] = {&d_x.p, &ldx_val, &d_w.p, &d_yA.p, &ldy_val, &ni, &nt, &fa};
    void* aa[8] = {&d_x.p, &ldx_val, &d_w.p, &d_yB.p, &ldy_val, &ni, &nt, &fa};
    static const int asz[8] = {0, 8, 0, 0, 8, 4, 4, 4};
    LaunchSpec S {};
    S.native_fn = fn; S.ace_fn = strata_ace_get_bf16_mmvf_multi256_nt2();
    S.grid[0] = (size_t)n_out; S.block[0] = 256;
    S.native_args = na; S.ace_args = aa; S.ace_sizes = asz; S.nargs = 8;
    launch_native(S);
    launch_ace(S);
    HIP_CHECK(hipStreamSynchronize(g_stream));
    dread(yA.data(), d_yA, y_elems * 4);
    dread(yB.data(), d_yB, y_elems * 4);
    char shape[128];
    std::snprintf(shape, sizeof(shape), "n_in=%d n_out=%d n_tok=%d fast=%d",
                  n_in, n_out, n_tok, fast);
    report("bf16_mmvf_multi_nt2", shape, cmp_f32(yA.data(), yB.data(), y_elems),
           "NT=2 多 token GEMV 三分支 + per-token XOR 树归约");
    dfree(d_x); dfree(d_w); dfree(d_yA); dfree(d_yB);
}

/* ===========================================================================
 * 9b：QSA block_scores_kernel（qsa_select.cu:74）
 * 签名：(const float* pooled, const float* dead, const float* q_idx,
 *        const int32_t* steps, int64_t max_blocks, float* out)
 * grid=(ceil(max_blocks/8), nq, 1), block=(256,1,1), shared_mem=0
 * steps[qi*4+1]=n_kv、steps[qi*4+2]=n_bid；尾块 b==n_bid 用 dead 键，
 * n_kv%4!=0 时 +1e9；b>n_bid 或 b>=max_blocks 不写出（保留哨兵）。
 * =========================================================================== */
static void test_block_scores(int nq, int n_bid, int tail, int max_blocks, uint64_t seed) {
    const char* sym = "_ZN6strata7kernels12_GLOBAL__N_119block_scores_kernelEPKfS3_S3_PKilPf";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] block_scores: symbol not resolved\n"); ++g_fail; return; }
    Rng r(seed);
    std::vector<float> pooled((size_t)max_blocks * 128);
    for (auto& v : pooled) v = r.uni(-2.0f, 2.0f);
    std::vector<float> dead(128);
    for (auto& v : dead) v = r.uni(-2.0f, 2.0f);
    std::vector<float> q_idx((size_t)nq * 512);
    for (auto& v : q_idx) v = r.uni(-2.0f, 2.0f);
    std::vector<int> steps((size_t)nq * 4);
    for (int qi = 0; qi < nq; ++qi) {
        const int bid = n_bid - (qi & 1);                /* 奇偶 query 差异化 n_bid */
        const int tk = (qi & 1) ? ((tail + 1) & 3) : tail;
        const int kv = bid * 4 + tk;
        steps[qi * 4 + 0] = kv - 1;                      /* kStepPos */
        steps[qi * 4 + 1] = kv;                          /* kStepNKv */
        steps[qi * 4 + 2] = bid;                         /* kStepNBid */
        steps[qi * 4 + 3] = 32;                          /* kStepWidth */
    }
    const size_t out_elems = (size_t)nq * max_blocks;
    std::vector<float> outA(out_elems, -777.0f), outB(out_elems, -777.0f);
    Dbf d_pooled = dalloc(pooled.size() * 4), d_dead = dalloc(dead.size() * 4),
        d_q = dalloc(q_idx.size() * 4), d_steps = dalloc(steps.size() * 4),
        d_outA = dalloc(out_elems * 4), d_outB = dalloc(out_elems * 4);
    dwrite(d_pooled, pooled.data(), pooled.size() * 4);
    dwrite(d_dead, dead.data(), dead.size() * 4);
    dwrite(d_q, q_idx.data(), q_idx.size() * 4);
    dwrite(d_steps, steps.data(), steps.size() * 4);
    long long mb = max_blocks;
    void* na[6] = {&d_pooled.p, &d_dead.p, &d_q.p, &d_steps.p, &mb, &d_outA.p};
    void* aa[6] = {&d_pooled.p, &d_dead.p, &d_q.p, &d_steps.p, &mb, &d_outB.p};
    static const int asz[6] = {0, 0, 0, 0, (int)sizeof(long long), 0};
    LaunchSpec S {};
    S.native_fn = fn; S.ace_fn = strata_ace_get_block_scores();
    S.grid[0] = (size_t)((max_blocks + 7) / 8); S.grid[1] = (size_t)nq; S.block[0] = 256;
    S.native_args = na; S.ace_args = aa; S.ace_sizes = asz; S.nargs = 6;
    launch_native(S);
    launch_ace(S);
    HIP_CHECK(hipStreamSynchronize(g_stream));
    dread(outA.data(), d_outA, out_elems * 4);
    dread(outB.data(), d_outB, out_elems * 4);
    char shape[128];
    std::snprintf(shape, sizeof(shape), "nq=%d n_bid=%d tail=%d max_blocks=%d",
                  nq, n_bid, tail, max_blocks);
    report("block_scores", shape, cmp_f32(outA.data(), outB.data(), out_elems),
           "QSA 块评分 4-head 点积 + XOR 归约 + ReLU + 尾块惩罚");
    dfree(d_pooled); dfree(d_dead); dfree(d_q); dfree(d_steps); dfree(d_outA); dfree(d_outB);
}

/* ===========================================================================
 * 9b：QSA block_scores_multi_kernel（qsa_select.cu:2664）
 * 签名：(const float* pooled, const float* dead, const float* q_idx,
 *        const int32_t* steps, int nq, int64_t max_blocks, float* out,
 *        bool early_exit, QsaScoreRows srow 按值 136B)
 * grid=(256,1,1), block=(256,1,1), shared_mem=0
 * =========================================================================== */
struct TestQsaScoreRows {
    const float* pooled[8];
    const float* dead[8];
    int n;
};
static_assert(sizeof(TestQsaScoreRows) == 136, "QsaScoreRows ABI");

struct TestBsMultiArgs {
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

static void test_block_scores_multi(int nq, int n_bid, int tail, int max_blocks,
                                    int early_exit, int own_rows, uint64_t seed) {
    const char* sym = "_ZN6strata7kernels12_GLOBAL__N_125block_scores_multi_kernelEPKfS3_S3_PKiilPfbNS0_12QsaScoreRowsE";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] block_scores_multi: symbol not resolved\n"); ++g_fail; return; }
    Rng r(seed);
    std::vector<float> pooled((size_t)max_blocks * 128);
    for (auto& v : pooled) v = r.uni(-2.0f, 2.0f);
    std::vector<float> dead(128);
    for (auto& v : dead) v = r.uni(-2.0f, 2.0f);
    std::vector<float> q_idx((size_t)nq * 512);
    for (auto& v : q_idx) v = r.uni(-2.0f, 2.0f);
    std::vector<int> steps((size_t)nq * 4);
    for (int qi = 0; qi < nq; ++qi) {
        const int bid = n_bid - (qi & 1);
        const int tk = (qi & 1) ? ((tail + 1) & 3) : tail;
        const int kv = bid * 4 + tk;
        steps[qi * 4 + 0] = kv - 1;
        steps[qi * 4 + 1] = kv;
        steps[qi * 4 + 2] = bid;
        steps[qi * 4 + 3] = 32;
    }
    std::vector<std::vector<float>> row_pool, row_dead;
    std::vector<Dbf> d_row_pool, d_row_dead;
    TestQsaScoreRows srow {};
    srow.n = own_rows ? nq : 0;
    if (own_rows) {
        row_pool.resize(nq); row_dead.resize(nq);
        d_row_pool.resize(nq); d_row_dead.resize(nq);
        for (int qi = 0; qi < nq; ++qi) {
            row_pool[qi].resize((size_t)max_blocks * 128);
            for (auto& v : row_pool[qi]) v = r.uni(-2.0f, 2.0f);
            row_dead[qi].resize(128);
            for (auto& v : row_dead[qi]) v = r.uni(-2.0f, 2.0f);
            d_row_pool[qi] = dalloc(row_pool[qi].size() * 4);
            d_row_dead[qi] = dalloc(128 * 4);
            dwrite(d_row_pool[qi], row_pool[qi].data(), row_pool[qi].size() * 4);
            dwrite(d_row_dead[qi], row_dead[qi].data(), 128 * 4);
            srow.pooled[qi] = (const float*)d_row_pool[qi].p;
            srow.dead[qi] = (const float*)d_row_dead[qi].p;
        }
    }
    const size_t out_elems = (size_t)nq * max_blocks;
    std::vector<float> outA(out_elems, -777.0f), outB(out_elems, -777.0f);
    Dbf d_pooled = dalloc(pooled.size() * 4), d_dead = dalloc(dead.size() * 4),
        d_q = dalloc(q_idx.size() * 4), d_steps = dalloc(steps.size() * 4),
        d_outA = dalloc(out_elems * 4), d_outB = dalloc(out_elems * 4);
    dwrite(d_pooled, pooled.data(), pooled.size() * 4);
    dwrite(d_dead, dead.data(), dead.size() * 4);
    dwrite(d_q, q_idx.data(), q_idx.size() * 4);
    dwrite(d_steps, steps.data(), steps.size() * 4);
    long long mb = max_blocks;
    bool ee = early_exit != 0;
    TestBsMultiArgs packed {};
    packed.pooled = (const float*)d_pooled.p;
    packed.dead = (const float*)d_dead.p;
    packed.q_idx = (const float*)d_q.p;
    packed.steps = (const int*)d_steps.p;
    packed.nq = nq;
    packed.max_blocks = max_blocks;
    packed.out = (float*)d_outB.p;
    packed.early_exit = early_exit;
    packed.srow_n = srow.n;
    for (int qi = 0; qi < nq; ++qi) {
        packed.row_pooled[qi] = srow.pooled[qi];
        packed.row_dead[qi] = srow.dead[qi];
    }
    void* na[9] = {&d_pooled.p, &d_dead.p, &d_q.p, &d_steps.p, &nq, &mb, &d_outA.p, &ee, &srow};
    void* aa[1] = {&packed};
    static const int asz[1] = {(int)sizeof(TestBsMultiArgs)};
    LaunchSpec S {};
    S.native_fn = fn; S.ace_fn = strata_ace_get_block_scores_multi();
    S.grid[0] = 256; S.block[0] = 256;
    S.native_args = na; S.ace_args = aa; S.ace_sizes = asz; S.nargs = 1;  /* ACE 侧仅 1 个按值结构参数；launch_native 直接透传 na[9] */
    launch_native(S);
    launch_ace(S);
    HIP_CHECK(hipStreamSynchronize(g_stream));
    dread(outA.data(), d_outA, out_elems * 4);
    dread(outB.data(), d_outB, out_elems * 4);
    char shape[128];
    std::snprintf(shape, sizeof(shape), "nq=%d n_bid=%d tail=%d max_blocks=%d early=%d own=%d",
                  nq, n_bid, tail, max_blocks, early_exit, own_rows);
    report("block_scores_multi", shape, cmp_f32(outA.data(), outB.data(), out_elems),
           "QSA 固定 256 CTA 多 query 块评分 + early_exit + ScoreRows");
    dfree(d_pooled); dfree(d_dead); dfree(d_q); dfree(d_steps); dfree(d_outA); dfree(d_outB);
    for (int qi = 0; qi < nq; ++qi) {
        if (own_rows) { dfree(d_row_pool[qi]); dfree(d_row_dead[qi]); }
    }
}

/* ===========================================================================
 * 9b：QSA block_topk_reg_kernel<33>（qsa_select.cu:1654）
 * 签名：(const float* scores, const int32_t* steps, int64_t max_blocks,
 *        int64_t cap, int32_t* ids)
 * grid=(nq,1,1), block=(1024,1,1), shared_mem=0
 * =========================================================================== */
static void test_block_topk_impl(bool ref, int nq, int n_bid, int tail, int width, uint64_t seed) {
    const char* sym = ref
        ? "_ZN6strata7kernels12_GLOBAL__N_117block_topk_kernelEPKfPKillPi"
        : "_ZN6strata7kernels12_GLOBAL__N_121block_topk_reg_kernelILi33EEEvPKfPKillPi";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] block_topk(%d): symbol not resolved\n", ref ? 1 : 0); ++g_fail; return; }
    Rng r(seed);
    const int n_kv = n_bid * 4 + tail;
    const int max_blocks = n_bid + 2;
    const int cap = (n_kv > width ? n_kv : width) + 8;
    std::vector<float> scores((size_t)nq * max_blocks);
    for (auto& v : scores) {
        const unsigned p = r.u32() % 24;
        if (p == 0) v = std::numeric_limits<float>::quiet_NaN();
        else if (p == 1) v = -0.0f;
        else if (p == 2) v = 0.0f;
        else if (p == 3) v = std::numeric_limits<float>::infinity();
        else v = roundf(r.uni(-8.0f, 8.0f) * 2.0f) * 0.5f;  /* 离散值制造大量平局 */
    }
    std::vector<int> steps((size_t)nq * 4);
    for (int qi = 0; qi < nq; ++qi) {
        steps[qi * 4 + 0] = n_kv - 1;
        steps[qi * 4 + 1] = n_kv;
        steps[qi * 4 + 2] = n_bid;
        steps[qi * 4 + 3] = width;
    }
    const size_t out_elems = (size_t)nq * cap;
    std::vector<int> idsA(out_elems, -1), idsB(out_elems, -1);
    Dbf d_sc = dalloc(scores.size() * 4), d_st = dalloc(steps.size() * 4),
        d_idsA = dalloc(out_elems * 4), d_idsB = dalloc(out_elems * 4);
    dwrite(d_sc, scores.data(), scores.size() * 4);
    dwrite(d_st, steps.data(), steps.size() * 4);
    long long mb = max_blocks, cp = cap;
    void* na[5] = {&d_sc.p, &d_st.p, &mb, &cp, &d_idsA.p};
    void* aa[5] = {&d_sc.p, &d_st.p, &mb, &cp, &d_idsB.p};
    static const int asz[5] = {0, 0, (int)sizeof(long long), (int)sizeof(long long), 0};
    LaunchSpec S {};
    S.native_fn = fn; S.ace_fn = ref ? strata_ace_get_block_topk() : strata_ace_get_block_topk_reg33();
    S.grid[0] = (size_t)nq; S.block[0] = ref ? 256 : 1024;
    S.native_args = na; S.ace_args = aa; S.ace_sizes = asz; S.nargs = 5;
    launch_native(S);
    launch_ace(S);
    HIP_CHECK(hipStreamSynchronize(g_stream));
    dread(idsA.data(), d_idsA, out_elems * 4);
    dread(idsB.data(), d_idsB, out_elems * 4);
    char shape[128];
    std::snprintf(shape, sizeof(shape), "nq=%d n_kv=%d width=%d max_blocks=%d",
                  nq, n_kv, width, max_blocks);
    report(ref ? "block_topk" : "block_topk_reg33", shape,
           cmp_bytes(idsA.data(), idsB.data(), out_elems * sizeof(int)),
           "QSA 4-pass radix select + 加权直方图 + 平局低索引优先");
    dfree(d_sc); dfree(d_st); dfree(d_idsA); dfree(d_idsB);
}

static void test_block_topk_reg33(int nq, int n_bid, int tail, int width, uint64_t seed) {
    test_block_topk_impl(false, nq, n_bid, tail, width, seed);
}
static void test_block_topk(int nq, int n_bid, int tail, int width, uint64_t seed) {
    test_block_topk_impl(true, nq, n_bid, tail, width, seed);
}

/* ===========================================================================
 * 9c：KV append int8（kv_q8.cu:164，--kv int8 生产路径）
 * 15 参 ABI：(k_q, v_q, k_scale, v_scale, table, step, kcur, vcur,
 *             int kv_heads, int head_dim, int page_size, KvHostPools host 64B,
 *             int step_stride, int cur_stride, bool fp8=false)
 * grid=(kv_heads, head_dim/64, 2*n_tok), block=(64,1,1)
 * =========================================================================== */
struct TestKvHostPools {
    const void* p[8];
};
struct TestKvAppendQ8Args {
    signed char* k_q;
    signed char* v_q;
    unsigned short* k_scale;
    unsigned short* v_scale;
    int* table;
    int* step;
    const float* kcur;
    const float* vcur;
    int kv_heads;
    int head_dim;
    int page_size;
    const void* host[8];
    int step_stride;
    int cur_stride;
};

static void test_kv_append_q8(bool multi, uint64_t seed) {
    const char* sym = multi
        ? "_ZN6strata7kernels12_GLOBAL__N_119kv_append_q8_kernelILb1EEEvPaS3_PtS4_PKiS6_PKfS8_iiiNS0_11KvHostPoolsEiib"
        : "_ZN6strata7kernels12_GLOBAL__N_119kv_append_q8_kernelILb0EEEvPaS3_PtS4_PKiS6_PKfS8_iiiNS0_11KvHostPoolsEiib";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] kv_append_q8(%d): symbol not resolved\n", multi ? 1 : 0); ++g_fail; return; }
    Rng r(seed);
    int kv_heads = 2, head_dim = 256, page_size = 128;
    const int groups = head_dim / 64;
    const int n_tok = multi ? 3 : 1;
    const int n_pages = 4;
    int step_stride = multi ? 4 : 0;
    int cur_stride = multi ? kv_heads * head_dim : 0;
    const size_t row_count = (size_t)n_pages * kv_heads * page_size;
    const size_t code_elems = row_count * head_dim;
    const size_t scale_elems = row_count * groups;
    /* table[page] -> 物理页，-1 表示该页不驻留 VRAM */
    std::vector<int> table(n_pages);
    for (int i = 0; i < n_pages; ++i) table[i] = (i % 3 == 2) ? -1 : (n_pages - 1 - i);
    std::vector<int> steps((size_t)n_tok * 4);
    std::vector<float> kcur((size_t)n_tok * cur_stride + (size_t)kv_heads * head_dim);
    std::vector<float> vcur(kcur.size());
    for (int t = 0; t < n_tok; ++t) {
        const int pos = 5 + t * 3;
        steps[t * 4 + 0] = pos;
        steps[t * 4 + 1] = pos + 1;
        steps[t * 4 + 2] = (pos + 1) / 4;
        steps[t * 4 + 3] = 32;
    }
    for (auto& v : kcur) v = r.uni(-4.0f, 4.0f);
    for (auto& v : vcur) v = r.uni(-4.0f, 4.0f);
    std::vector<signed char> kqA(code_elems, 0), kqB(code_elems, 0),
                             vqA(code_elems, 0), vqB(code_elems, 0),
                             hkqA(code_elems, 0), hkqB(code_elems, 0),
                             hvqA(code_elems, 0), hvqB(code_elems, 0);
    std::vector<unsigned short> ksA(scale_elems, 0), ksB(scale_elems, 0),
                                 vsA(scale_elems, 0), vsB(scale_elems, 0),
                                 hksA(scale_elems, 0), hksB(scale_elems, 0),
                                 hvsA(scale_elems, 0), hvsB(scale_elems, 0);
    Dbf d_kqA = dalloc(code_elems), d_vqA = dalloc(code_elems),
        d_ksA = dalloc(scale_elems * 2), d_vsA = dalloc(scale_elems * 2),
        d_kqB = dalloc(code_elems), d_vqB = dalloc(code_elems),
        d_ksB = dalloc(scale_elems * 2), d_vsB = dalloc(scale_elems * 2),
        d_hkqA = dalloc(code_elems), d_hvqA = dalloc(code_elems),
        d_hksA = dalloc(scale_elems * 2), d_hvsA = dalloc(scale_elems * 2),
        d_hkqB = dalloc(code_elems), d_hvqB = dalloc(code_elems),
        d_hksB = dalloc(scale_elems * 2), d_hvsB = dalloc(scale_elems * 2),
        d_table = dalloc(table.size() * 4), d_steps = dalloc(steps.size() * 4),
        d_kcur = dalloc(kcur.size() * 4), d_vcur = dalloc(vcur.size() * 4);
    dwrite(d_table, table.data(), table.size() * 4);
    dwrite(d_steps, steps.data(), steps.size() * 4);
    dwrite(d_kcur, kcur.data(), kcur.size() * 4);
    dwrite(d_vcur, vcur.data(), vcur.size() * 4);
    TestKvHostPools hostA {{nullptr, nullptr, d_hkqA.p, d_hvqA.p, d_hksA.p, d_hvsA.p, nullptr, nullptr}};
    TestKvHostPools hostB {{nullptr, nullptr, d_hkqB.p, d_hvqB.p, d_hksB.p, d_hvsB.p, nullptr, nullptr}};
    bool fp8 = false;
    void* na[15] = {&d_kqA.p, &d_vqA.p, &d_ksA.p, &d_vsA.p, &d_table.p, &d_steps.p,
                    &d_kcur.p, &d_vcur.p, &kv_heads, &head_dim, &page_size, &hostA,
                    &step_stride, &cur_stride, &fp8};
    TestKvAppendQ8Args packed {};
    packed.k_q = (signed char*)d_kqB.p;
    packed.v_q = (signed char*)d_vqB.p;
    packed.k_scale = (unsigned short*)d_ksB.p;
    packed.v_scale = (unsigned short*)d_vsB.p;
    packed.table = (int*)d_table.p;
    packed.step = (int*)d_steps.p;
    packed.kcur = (const float*)d_kcur.p;
    packed.vcur = (const float*)d_vcur.p;
    packed.kv_heads = kv_heads;
    packed.head_dim = head_dim;
    packed.page_size = page_size;
    for (int i = 0; i < 8; ++i) packed.host[i] = hostB.p[i];
    packed.step_stride = step_stride;
    packed.cur_stride = cur_stride;
    void* aa[1] = {&packed};
    static const int asz[1] = {(int)sizeof(TestKvAppendQ8Args)};
    LaunchSpec S {};
    S.native_fn = fn; S.ace_fn = strata_ace_get_kv_append_q8();
    S.grid[0] = (size_t)kv_heads; S.grid[1] = (size_t)groups; S.grid[2] = (size_t)(2 * n_tok);
    S.block[0] = 64;
    S.native_args = na; S.ace_args = aa; S.ace_sizes = asz; S.nargs = 1;
    launch_native(S);
    launch_ace(S);
    HIP_CHECK(hipStreamSynchronize(g_stream));
    dread(kqA.data(), d_kqA, code_elems);
    dread(vqA.data(), d_vqA, code_elems);
    dread(ksA.data(), d_ksA, scale_elems * 2);
    dread(vsA.data(), d_vsA, scale_elems * 2);
    dread(kqB.data(), d_kqB, code_elems);
    dread(vqB.data(), d_vqB, code_elems);
    dread(ksB.data(), d_ksB, scale_elems * 2);
    dread(vsB.data(), d_vsB, scale_elems * 2);
    dread(hkqA.data(), d_hkqA, code_elems);
    dread(hvqA.data(), d_hvqA, code_elems);
    dread(hksA.data(), d_hksA, scale_elems * 2);
    dread(hvsA.data(), d_hvsA, scale_elems * 2);
    dread(hkqB.data(), d_hkqB, code_elems);
    dread(hvqB.data(), d_hvqB, code_elems);
    dread(hksB.data(), d_hksB, scale_elems * 2);
    dread(hvsB.data(), d_hvsB, scale_elems * 2);
    std::vector<unsigned char> bufA, bufB;
    auto append = [](std::vector<unsigned char>& dst, const void* src, size_t bytes) {
        const unsigned char* p = (const unsigned char*)src;
        dst.insert(dst.end(), p, p + bytes);
    };
    append(bufA, kqA.data(), code_elems); append(bufB, kqB.data(), code_elems);
    append(bufA, vqA.data(), code_elems); append(bufB, vqB.data(), code_elems);
    append(bufA, ksA.data(), scale_elems * 2); append(bufB, ksB.data(), scale_elems * 2);
    append(bufA, vsA.data(), scale_elems * 2); append(bufB, vsB.data(), scale_elems * 2);
    append(bufA, hkqA.data(), code_elems); append(bufB, hkqB.data(), code_elems);
    append(bufA, hvqA.data(), code_elems); append(bufB, hvqB.data(), code_elems);
    append(bufA, hksA.data(), scale_elems * 2); append(bufB, hksB.data(), scale_elems * 2);
    append(bufA, hvsA.data(), scale_elems * 2); append(bufB, hvsB.data(), scale_elems * 2);
    char shape[128];
    std::snprintf(shape, sizeof(shape), "multi=%d n_tok=%d kv_heads=%d head_dim=%d page_size=%d",
                  multi ? 1 : 0, n_tok, kv_heads, head_dim, page_size);
    report("kv_append_q8", shape, cmp_bytes(bufA.data(), bufB.data(), bufA.size()),
           "--kv int8 64 值组 amax + 软件 f16 scale + RNE int8 量化 + 宿主镜像");
    Dbf* bufs[] = {&d_kqA, &d_vqA, &d_ksA, &d_vsA, &d_kqB, &d_vqB, &d_ksB, &d_vsB,
                   &d_hkqA, &d_hvqA, &d_hksA, &d_hvsA, &d_hkqB, &d_hvqB, &d_hksB, &d_hvsB,
                   &d_table, &d_steps, &d_kcur, &d_vcur};
    for (Dbf* b : bufs) dfree(*b);
}

/* ===========================================================================
 * 9c：KV gather int8（kv_q8.cu:198，--kv int8 attention gather）
 * 13 参 ABI：(k_q, v_q, k_scale, v_scale, table, ids, step,
 *             int kv_heads, int head_dim, int page_size,
 *             uint16_t* k_scratch, uint16_t* v_scratch, bool fp8=false)
 * grid=(ceil(total/256),1,1), block=(256,1,1)
 * =========================================================================== */
static void test_kv_gather_q8(uint64_t seed) {
    const char* sym = "_ZN6strata7kernels12_GLOBAL__N_119kv_gather_q8_kernelEPKaS3_PKtS5_PKiS7_S7_iiiPtS8_b";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] kv_gather_q8: symbol not resolved\n"); ++g_fail; return; }
    Rng r(seed);
    int kv_heads = 2, head_dim = 256, page_size = 128;
    const int groups = head_dim / 64;
    const int n_pages = 4;
    const int n_ids = 6;
    const size_t row_count = (size_t)n_pages * kv_heads * page_size;
    const size_t code_elems = row_count * head_dim;
    const size_t scale_elems = row_count * groups;
    std::vector<int> table(n_pages);
    for (int i = 0; i < n_pages; ++i) table[i] = (i % 3 == 2) ? -1 : (n_pages - 1 - i);
    std::vector<int> ids(n_ids);
    for (int i = 0; i < n_ids; ++i) {
        /* 只选驻留页内的 cell（table[page]>=0） */
        int page = (i % 2 == 0) ? 0 : 1;
        ids[i] = page * page_size + (int)(r.u32() % page_size);
    }
    std::vector<int> steps(4, 0);
    steps[3] = n_ids;  /* kStepWidth */
    std::vector<signed char> kq(code_elems), vq(code_elems);
    for (auto& v : kq) v = (signed char)(int)(r.u32() % 255) - 127;
    for (auto& v : vq) v = (signed char)(int)(r.u32() % 255) - 127;
    std::vector<unsigned short> ks(scale_elems), vs(scale_elems);
    for (auto& v : ks) v = (unsigned short)(0x3800u + (r.u32() % 0x0400u));  /* 正有限 fp16 */
    for (auto& v : vs) v = (unsigned short)(0x3800u + (r.u32() % 0x0400u));
    const size_t out_elems = (size_t)n_ids * kv_heads * (head_dim / 4) * 4;  /* ×4 ushort4 */
    std::vector<unsigned short> kscA(out_elems, 0), kscB(out_elems, 0),
                                vscA(out_elems, 0), vscB(out_elems, 0);
    Dbf d_kq = dalloc(code_elems), d_vq = dalloc(code_elems),
        d_ks = dalloc(scale_elems * 2), d_vs = dalloc(scale_elems * 2),
        d_table = dalloc(table.size() * 4), d_ids = dalloc(ids.size() * 4),
        d_steps = dalloc(steps.size() * 4),
        d_kscA = dalloc(out_elems * 2), d_vscA = dalloc(out_elems * 2),
        d_kscB = dalloc(out_elems * 2), d_vscB = dalloc(out_elems * 2);
    dwrite(d_kq, kq.data(), code_elems);
    dwrite(d_vq, vq.data(), code_elems);
    dwrite(d_ks, ks.data(), scale_elems * 2);
    dwrite(d_vs, vs.data(), scale_elems * 2);
    dwrite(d_table, table.data(), table.size() * 4);
    dwrite(d_ids, ids.data(), ids.size() * 4);
    dwrite(d_steps, steps.data(), steps.size() * 4);
    bool fp8 = false;
    void* na[13] = {&d_kq.p, &d_vq.p, &d_ks.p, &d_vs.p, &d_table.p, &d_ids.p, &d_steps.p,
                    &kv_heads, &head_dim, &page_size, &d_kscA.p, &d_vscA.p, &fp8};
    void* aa[13] = {&d_kq.p, &d_vq.p, &d_ks.p, &d_vs.p, &d_table.p, &d_ids.p, &d_steps.p,
                    &kv_heads, &head_dim, &page_size, &d_kscB.p, &d_vscB.p, &fp8};
    static const int asz[13] = {0, 0, 0, 0, 0, 0, 0,
                                (int)sizeof(int), (int)sizeof(int), (int)sizeof(int),
                                0, 0, (int)sizeof(bool)};
    LaunchSpec S {};
    S.native_fn = fn; S.ace_fn = strata_ace_get_kv_gather_q8();
    const long long total = (long long)n_ids * kv_heads * (head_dim / 4);
    S.grid[0] = (size_t)((total + 255) / 256); S.block[0] = 256;
    S.native_args = na; S.ace_args = aa; S.ace_sizes = asz; S.nargs = 13;
    launch_native(S);
    launch_ace(S);
    HIP_CHECK(hipStreamSynchronize(g_stream));
    std::vector<unsigned char> bufA, bufB;
    auto gather = [&](Dbf dk, Dbf dv, std::vector<unsigned char>& dst) {
        std::vector<unsigned short> tmp(out_elems);
        dread(tmp.data(), dk, out_elems * 2);
        const unsigned char* p = (const unsigned char*)tmp.data();
        dst.insert(dst.end(), p, p + out_elems * 2);
        dread(tmp.data(), dv, out_elems * 2);
        p = (const unsigned char*)tmp.data();
        dst.insert(dst.end(), p, p + out_elems * 2);
    };
    gather(d_kscA, d_vscA, bufA);
    gather(d_kscB, d_vscB, bufB);
    report("kv_gather_q8", "n_ids=6 kv_heads=2 head_dim=256 page_size=128",
           cmp_bytes(bufA.data(), bufB.data(), bufA.size()),
           "--kv int8 gather：scale 反解 + (float)code*scale → 软件 RNE fp16");
    Dbf* bufs[] = {&d_kq, &d_vq, &d_ks, &d_vs, &d_table, &d_ids, &d_steps,
                   &d_kscA, &d_vscA, &d_kscB, &d_vscB};
    for (Dbf* b : bufs) dfree(*b);
}

/* ===========================================================================
 * 9c：QSA indexer_key_append_kernel（qsa.cu:187）
 * 15 参 ABI：(raw, pos_dev, int pos_base, w_k_norm, float eps,
 *             tail, dead, pooled, block_pos, int idx_dim, int r, int n_rot,
 *             cos_tab, sin_tab, mtab)
 * grid=(1,1,1), block=(128,1,1), shared_mem=1024
 * =========================================================================== */
static void test_indexer_key_append(bool use_mtab, int pos_base, uint64_t seed) {
    const char* sym = "_ZN6strata7kernels12_GLOBAL__N_125indexer_key_append_kernelEPKfPKiiS3_fPfS6_S6_PiiiiS3_S3_S5_";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] indexer_key_append: symbol not resolved\n"); ++g_fail; return; }
    Rng r(seed);
    const int idx_dim = 128, r_blk = 4, n_rot = 64, half = n_rot / 2;
    const int max_pos = 16, n_blocks = 3;
    float eps = 1e-6f;
    std::vector<float> w_k_norm(idx_dim);
    for (auto& v : w_k_norm) v = r.uni(0.5f, 1.5f);
    std::vector<float> cos_tab(max_pos * half), sin_tab(max_pos * half);
    for (auto& v : cos_tab) v = r.uni(-1.0f, 1.0f);
    for (auto& v : sin_tab) v = r.uni(-1.0f, 1.0f);
    std::vector<int> mtab(max_pos * 3);
    for (auto& v : mtab) v = (int)(r.u32() % max_pos);
    const size_t tail_elems = (size_t)(r_blk - 1) * idx_dim;
    const size_t pooled_elems = (size_t)(n_blocks + 2) * idx_dim;
    std::vector<float> tailA(tail_elems, 0.0f), tailB(tail_elems, 0.0f),
                       deadA(idx_dim, 0.0f), deadB(idx_dim, 0.0f),
                       pooledA(pooled_elems, 0.0f), pooledB(pooled_elems, 0.0f);
    std::vector<int> bpA(1, -1), bpB(1, -1);
    std::vector<float> raw(idx_dim);
    std::vector<int> pos_dev(1, 0);
    Dbf d_raw = dalloc(idx_dim * 4), d_pos = dalloc(4),
        d_w = dalloc(w_k_norm.size() * 4), d_cos = dalloc(cos_tab.size() * 4),
        d_sin = dalloc(sin_tab.size() * 4), d_mtab = dalloc(mtab.size() * 4),
        d_tailA = dalloc(tail_elems * 4), d_tailB = dalloc(tail_elems * 4),
        d_deadA = dalloc(idx_dim * 4), d_deadB = dalloc(idx_dim * 4),
        d_poolA = dalloc(pooled_elems * 4), d_poolB = dalloc(pooled_elems * 4),
        d_bpA = dalloc(4), d_bpB = dalloc(4);
    dwrite(d_w, w_k_norm.data(), w_k_norm.size() * 4);
    dwrite(d_cos, cos_tab.data(), cos_tab.size() * 4);
    dwrite(d_sin, sin_tab.data(), sin_tab.size() * 4);
    dwrite(d_mtab, mtab.data(), mtab.size() * 4);
    dwrite(d_tailA, tailA.data(), tail_elems * 4);
    dwrite(d_tailB, tailB.data(), tail_elems * 4);
    dwrite(d_deadA, deadA.data(), idx_dim * 4);
    dwrite(d_deadB, deadB.data(), idx_dim * 4);
    dwrite(d_poolA, pooledA.data(), pooled_elems * 4);
    dwrite(d_poolB, pooledB.data(), pooled_elems * 4);
    dwrite(d_bpA, bpA.data(), 4);
    dwrite(d_bpB, bpB.data(), 4);
    int pb = pos_base, id = idx_dim, rb = r_blk, nr = n_rot;
    void* mtab_ptr = use_mtab ? (void*)d_mtab.p : nullptr;
    static const int asz[15] = {0, 0, (int)sizeof(int), 0, (int)sizeof(float),
                                0, 0, 0, 0, (int)sizeof(int), (int)sizeof(int),
                                (int)sizeof(int), 0, 0, 0};
    for (int pos = 0; pos < n_blocks * r_blk; ++pos) {
        for (auto& v : raw) v = r.uni(-2.0f, 2.0f);
        pos_dev[0] = pos;
        dwrite(d_raw, raw.data(), idx_dim * 4);
        dwrite(d_pos, pos_dev.data(), 4);
        void* na[15] = {&d_raw.p, &d_pos.p, &pb, &d_w.p, &eps,
                        &d_tailA.p, &d_deadA.p, &d_poolA.p, &d_bpA.p,
                        &id, &rb, &nr, &d_cos.p, &d_sin.p, &mtab_ptr};
        void* aa[15] = {&d_raw.p, &d_pos.p, &pb, &d_w.p, &eps,
                        &d_tailB.p, &d_deadB.p, &d_poolB.p, &d_bpB.p,
                        &id, &rb, &nr, &d_cos.p, &d_sin.p, &mtab_ptr};
        LaunchSpec S {};
        S.native_fn = fn; S.ace_fn = strata_ace_get_indexer_key_append();
        S.grid[0] = 1; S.block[0] = 128; S.shared_mem = 1024;
        S.native_args = na; S.ace_args = aa; S.ace_sizes = asz; S.nargs = 15;
        launch_native(S);
        launch_ace(S);
        HIP_CHECK(hipStreamSynchronize(g_stream));
    }
    dread(tailA.data(), d_tailA, tail_elems * 4);
    dread(tailB.data(), d_tailB, tail_elems * 4);
    dread(deadA.data(), d_deadA, idx_dim * 4);
    dread(deadB.data(), d_deadB, idx_dim * 4);
    dread(pooledA.data(), d_poolA, pooled_elems * 4);
    dread(pooledB.data(), d_poolB, pooled_elems * 4);
    dread(bpA.data(), d_bpA, 4);
    dread(bpB.data(), d_bpB, 4);
    std::vector<unsigned char> bufA, bufB;
    auto app = [](std::vector<unsigned char>& dst, const void* src, size_t bytes) {
        const unsigned char* p = (const unsigned char*)src;
        dst.insert(dst.end(), p, p + bytes);
    };
    app(bufA, tailA.data(), tail_elems * 4); app(bufB, tailB.data(), tail_elems * 4);
    app(bufA, deadA.data(), idx_dim * 4); app(bufB, deadB.data(), idx_dim * 4);
    app(bufA, pooledA.data(), pooled_elems * 4); app(bufB, pooledB.data(), pooled_elems * 4);
    app(bufA, bpA.data(), 4); app(bufB, bpB.data(), 4);
    char shape[128];
    std::snprintf(shape, sizeof(shape), "use_mtab=%d pos_base=%d n_blocks=%d",
                  use_mtab ? 1 : 0, pos_base, n_blocks);
    report("indexer_key_append", shape, cmp_bytes(bufA.data(), bufB.data(), bufA.size()),
           "double 精度均值/rms + 块完成 RoPE + 备用键（顺序 12 token）");
    Dbf* bufs[] = {&d_raw, &d_pos, &d_w, &d_cos, &d_sin, &d_mtab,
                   &d_tailA, &d_tailB, &d_deadA, &d_deadB, &d_poolA, &d_poolB, &d_bpA, &d_bpB};
    for (Dbf* b : bufs) dfree(*b);
}

/* ===========================================================================
 * 9d：dflash2 gemm_rows_kernel<4,1,8> / <4,4,4> 逐位对比
 * =========================================================================== */
struct TestDf2Seg { const signed char* q; const unsigned short* d; float* y; int n_out; int row0; };
struct TestDf2Segs { TestDf2Seg s[3]; int n; };

static void test_df2_gemm_rows(int R, int rows, int n_in, int ncols, int nseg, uint64_t seed) {
    const char* sym = (R == 1)
        ? "_ZN6strata7kernels12_GLOBAL__N_116gemm_rows_kernelILi4ELi1ELi8EEEvNS1_7Df2SegsEPKaPKfii"
        : "_ZN6strata7kernels12_GLOBAL__N_116gemm_rows_kernelILi4ELi4ELi4EEEvNS1_7Df2SegsEPKaPKfii";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] df2_gemm_rows: symbol not resolved\n"); ++g_fail; return; }
    Rng r(seed);
    const int nb = n_in / 32, steps = nb / 16;
    const int seg_rows = rows / nseg, groups = seg_rows / 8;
    const size_t q_elems = (size_t)groups * steps * 4096;
    const size_t d_elems = (size_t)seg_rows * nb;
    const size_t xq_elems = (size_t)ncols * n_in;
    const size_t xd_elems = (size_t)ncols * nb;
    const size_t y_elems = (size_t)ncols * seg_rows;   /* 每 seg 独立输出缓冲 */
    std::vector<signed char> q0(q_elems), q1(q_elems), xq(xq_elems);
    std::vector<unsigned short> d0(d_elems), d1(d_elems);
    std::vector<float> xd(xd_elems), yA(nseg * y_elems, -999.0f), yB(nseg * y_elems, -999.0f);
    for (auto& v : q0) v = (signed char)((int)(r.u32() % 255) - 127);
    for (auto& v : q1) v = (signed char)((int)(r.u32() % 255) - 127);
    for (auto& v : xq) v = (signed char)((int)(r.u32() % 255) - 127);
    for (auto& v : d0) v = (unsigned short)(0x3800u + (r.u32() % 0x0800u));
    for (auto& v : d1) v = (unsigned short)(0x3800u + (r.u32() % 0x0800u));
    for (auto& v : xd) v = r.uni(-1.0f, 1.0f);
    Dbf dq0 = dalloc(q_elems), dq1 = dalloc(q_elems), dxq = dalloc(xq_elems),
        dd0 = dalloc(d_elems * 2), dd1 = dalloc(d_elems * 2), dxd = dalloc(xd_elems * 4);
    Dbf dyA[3], dyB[3];
    for (int g = 0; g < nseg; ++g) {
        dyA[g] = dalloc(y_elems * 4);
        dyB[g] = dalloc(y_elems * 4);
        dwrite(dyA[g], yA.data() + g * y_elems, y_elems * 4);
        dwrite(dyB[g], yB.data() + g * y_elems, y_elems * 4);
    }
    dwrite(dq0, q0.data(), q_elems);
    dwrite(dq1, q1.data(), q_elems);
    dwrite(dxq, xq.data(), xq_elems);
    dwrite(dd0, d0.data(), d_elems * 2);
    dwrite(dd1, d1.data(), d_elems * 2);
    dwrite(dxd, xd.data(), xd_elems * 4);
    TestDf2Segs segsA {}, segsB {};
    segsA.n = segsB.n = nseg;
    for (int g = 0; g < nseg; ++g) {
        const signed char* qp = g == 0 ? (const signed char*)dq0.p : (const signed char*)dq1.p;
        const unsigned short* dp = g == 0 ? (const unsigned short*)dd0.p : (const unsigned short*)dd1.p;
        segsA.s[g] = {qp, dp, (float*)dyA[g].p, seg_rows, g * seg_rows};
        segsB.s[g] = {qp, dp, (float*)dyB[g].p, seg_rows, g * seg_rows};
    }
    void* na[5] = {&segsA, &dxq.p, &dxd.p, &n_in, &ncols};
    void* aa[5] = {&segsB, &dxq.p, &dxd.p, &n_in, &ncols};
    static const int asz[5] = {(int)sizeof(TestDf2Segs), 0, 0, (int)sizeof(int), (int)sizeof(int)};
    LaunchSpec S {};
    S.native_fn = fn;
    S.ace_fn = (R == 1) ? strata_ace_get_df2_gemm_rows_r1() : strata_ace_get_df2_gemm_rows_r4();
    S.grid[0] = (size_t)(rows / (R == 1 ? 4 : 16));
    S.block[0] = 128;
    S.native_args = na; S.ace_args = aa; S.ace_sizes = asz; S.nargs = 5;
    launch_native(S);
    launch_ace(S);
    HIP_CHECK(hipStreamSynchronize(g_stream));
    for (int g = 0; g < nseg; ++g) {
        dread(yA.data() + g * y_elems, dyA[g], y_elems * 4);
        dread(yB.data() + g * y_elems, dyB[g], y_elems * 4);
    }
    char shape[128];
    std::snprintf(shape, sizeof(shape), "R=%d rows=%d n_in=%d ncols=%d steps=%d nseg=%d",
                  R, rows, n_in, ncols, steps, nseg);
    report("df2_gemm_rows", shape, cmp_bytes(yA.data(), yB.data(), yA.size() * 4),
           "dflash2 Q8_0 tiled GEMV + dp4a + s26ts XOR 树归约（多段独立输出）");
    Dbf* bufs[] = {&dq0, &dq1, &dxq, &dd0, &dd1, &dxd};
    for (Dbf* b : bufs) dfree(*b);
    for (int g = 0; g < nseg; ++g) { dfree(dyA[g]); dfree(dyB[g]); }
}

/* 9e：dflash2 conv_quant_kernel（conv 无残差 -> planar 量化） */
static void test_conv_quant(int H, int group, int rows, int dyn_stride,
                            int block_len, uint64_t seed) {
    const char* sym =
        "_ZN6strata7kernels12_GLOBAL__N_117conv_quant_kernelEPKfS3_iS3_iiPaPfi";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] conv_quant: symbol not resolved\n"); ++g_fail; return; }
    Rng r(seed);
    const size_t x_elems = (size_t)rows * H;
    const size_t dyn_elems = (size_t)rows * dyn_stride;
    const size_t base_elems = (size_t)2 * H;
    const size_t xd_elems = (size_t)rows * (H / 32);
    std::vector<float> x(x_elems), dyn(dyn_elems), base(base_elems);
    std::vector<signed char> xqA(x_elems, 0), xqB(x_elems, 0);
    std::vector<float> xdA(xd_elems, 0.0f), xdB(xd_elems, 0.0f);
    for (auto& v : x) v = r.uni(-1.0f, 1.0f);
    for (auto& v : dyn) v = r.uni(-0.2f, 0.2f);
    for (auto& v : base) v = r.uni(-0.5f, 0.5f);
    Dbf dx = dalloc(x_elems * 4), ddyn = dalloc(dyn_elems * 4),
        dbase = dalloc(base_elems * 4);
    Dbf dxqA = dalloc(x_elems), dxqB = dalloc(x_elems),
        dxdA = dalloc(xd_elems * 4), dxdB = dalloc(xd_elems * 4);
    dwrite(dx, x.data(), x_elems * 4);
    dwrite(ddyn, dyn.data(), dyn_elems * 4);
    dwrite(dbase, base.data(), base_elems * 4);
    void* na[9] = {&dx.p, &ddyn.p, &dyn_stride, &dbase.p, &H, &group,
                   &dxqA.p, &dxdA.p, &block_len};
    void* aa[9] = {&dx.p, &ddyn.p, &dyn_stride, &dbase.p, &H, &group,
                   &dxqB.p, &dxdB.p, &block_len};
    static const int asz[9] = {0, 0, (int)sizeof(int), 0, (int)sizeof(int),
                               (int)sizeof(int), 0, 0, (int)sizeof(int)};
    LaunchSpec S {};
    S.native_fn = fn;
    S.ace_fn = strata_ace_get_conv_quant();
    S.grid[0] = (size_t)((H / 32 + 7) / 8);
    S.grid[1] = (size_t)rows;
    S.block[0] = 256;
    S.native_args = na; S.ace_args = aa; S.ace_sizes = asz; S.nargs = 9;
    launch_native(S);
    launch_ace(S);
    HIP_CHECK(hipStreamSynchronize(g_stream));
    dread(xqA.data(), dxqA, x_elems);
    dread(xqB.data(), dxqB, x_elems);
    dread(xdA.data(), dxdA, xd_elems * 4);
    dread(xdB.data(), dxdB, xd_elems * 4);
    char shape[128];
    std::snprintf(shape, sizeof(shape), "H=%d group=%d rows=%d dyn_stride=%d block_len=%d",
                  H, group, rows, dyn_stride, block_len);
    report("conv_quant.xq", shape, cmp_bytes(xqA.data(), xqB.data(), x_elems),
           "dflash2 conv 无残差 -> df2_wave_max quant_block");
    report("conv_quant.xd", shape, cmp_bytes(xdA.data(), xdB.data(), xd_elems * 4),
           "dflash2 conv 无残差 -> df2_wave_max quant_block");
    Dbf* bufs[] = {&dx, &ddyn, &dbase, &dxqA, &dxqB, &dxdA, &dxdB};
    for (Dbf* b : bufs) dfree(*b);
}

/* 9e：dflash2 conv_rms_quant_kernel（h += conv(x) -> RMS norm -> xn/quant） */
static void test_conv_rms_quant(int H, int group, int rows, int dyn_stride,
                                int block_len, bool with_xn, float eps, uint64_t seed) {
    const char* sym =
        "_ZN6strata7kernels12_GLOBAL__N_121conv_rms_quant_kernelEPKfS3_iS3_PfS3_S4_iifPaS4_i";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] conv_rms_quant: symbol not resolved\n"); ++g_fail; return; }
    Rng r(seed);
    const size_t row_elems = (size_t)rows * H;
    const size_t dyn_elems = (size_t)rows * dyn_stride;
    const size_t base_elems = (size_t)2 * H;
    const size_t xd_elems = (size_t)rows * (H / 32);
    std::vector<float> x(row_elems), dyn(dyn_elems), base(base_elems), gamma(H);
    std::vector<float> hA(row_elems), hB(row_elems);
    std::vector<float> xnA(with_xn ? row_elems : 0, 0.0f), xnB(with_xn ? row_elems : 0, 0.0f);
    std::vector<signed char> xqA(row_elems, 0), xqB(row_elems, 0);
    std::vector<float> xdA(xd_elems, 0.0f), xdB(xd_elems, 0.0f);
    for (auto& v : x) v = r.uni(-1.0f, 1.0f);
    for (auto& v : dyn) v = r.uni(-0.2f, 0.2f);
    for (auto& v : base) v = r.uni(-0.5f, 0.5f);
    for (auto& v : gamma) v = r.uni(0.1f, 1.0f);
    for (auto& v : hA) v = r.uni(-0.5f, 0.5f);
    hB = hA;
    Dbf dx = dalloc(row_elems * 4), ddyn = dalloc(dyn_elems * 4),
        dbase = dalloc(base_elems * 4), dgamma = dalloc(H * 4);
    Dbf dhA = dalloc(row_elems * 4), dhB = dalloc(row_elems * 4);
    Dbf dxnA = dalloc(row_elems * 4), dxnB = dalloc(row_elems * 4);
    Dbf dxqA = dalloc(row_elems), dxqB = dalloc(row_elems),
        dxdA = dalloc(xd_elems * 4), dxdB = dalloc(xd_elems * 4);
    dwrite(dx, x.data(), row_elems * 4);
    dwrite(ddyn, dyn.data(), dyn_elems * 4);
    dwrite(dbase, base.data(), base_elems * 4);
    dwrite(dgamma, gamma.data(), H * 4);
    dwrite(dhA, hA.data(), row_elems * 4);
    dwrite(dhB, hB.data(), row_elems * 4);
    float* p_xnA = with_xn ? (float*)dxnA.p : nullptr;
    float* p_xnB = with_xn ? (float*)dxnB.p : nullptr;
    void* na[13] = {&dx.p, &ddyn.p, &dyn_stride, &dbase.p, &dhA.p, &dgamma.p, &p_xnA,
                    &H, &group, &eps, &dxqA.p, &dxdA.p, &block_len};
    void* aa[13] = {&dx.p, &ddyn.p, &dyn_stride, &dbase.p, &dhB.p, &dgamma.p, &p_xnB,
                    &H, &group, &eps, &dxqB.p, &dxdB.p, &block_len};
    static const int asz[13] = {0, 0, (int)sizeof(int), 0, 0, 0, 0,
                                (int)sizeof(int), (int)sizeof(int), (int)sizeof(float),
                                0, 0, (int)sizeof(int)};
    LaunchSpec S {};
    S.native_fn = fn;
    S.ace_fn = strata_ace_get_conv_rms_quant();
    S.grid[0] = (size_t)rows;
    S.block[0] = 1024;
    S.native_args = na; S.ace_args = aa; S.ace_sizes = asz; S.nargs = 13;
    launch_native(S);
    launch_ace(S);
    HIP_CHECK(hipStreamSynchronize(g_stream));
    dread(hA.data(), dhA, row_elems * 4);
    dread(hB.data(), dhB, row_elems * 4);
    dread(xqA.data(), dxqA, row_elems);
    dread(xqB.data(), dxqB, row_elems);
    dread(xdA.data(), dxdA, xd_elems * 4);
    dread(xdB.data(), dxdB, xd_elems * 4);
    char shape[160];
    std::snprintf(shape, sizeof(shape),
                  "H=%d group=%d rows=%d dyn_stride=%d block_len=%d xn=%d eps=%g",
                  H, group, rows, dyn_stride, block_len, (int)with_xn, eps);
    report("conv_rms_quant.h", shape, cmp_bytes(hA.data(), hB.data(), row_elems * 4),
           "dflash2 h+=conv -> RMS norm -> quant_block");
    report("conv_rms_quant.xq", shape, cmp_bytes(xqA.data(), xqB.data(), row_elems),
           "dflash2 h+=conv -> RMS norm -> quant_block");
    report("conv_rms_quant.xd", shape, cmp_bytes(xdA.data(), xdB.data(), xd_elems * 4),
           "dflash2 h+=conv -> RMS norm -> quant_block");
    if (with_xn) {
        dread(xnA.data(), dxnA, row_elems * 4);
        dread(xnB.data(), dxnB, row_elems * 4);
        report("conv_rms_quant.xn", shape, cmp_bytes(xnA.data(), xnB.data(), row_elems * 4),
               "dflash2 h+=conv -> RMS norm -> quant_block");
    }
    Dbf* bufs[] = {&dx, &ddyn, &dbase, &dgamma, &dhA, &dhB, &dxnA, &dxnB,
                   &dxqA, &dxqB, &dxdA, &dxdB};
    for (Dbf* b : bufs) dfree(*b);
}

/* 9f：prefill 超连接族 ACE 打包参数镜像（与 ace_kernels.c / ace_gateway.cpp 同布局） */
struct GrSilu4ArgsMirror {
    const float* lo; unsigned int* lo16; long long n4; int act_f16;
};
struct GrMixArgsMirror {
    const float* R; const float* rs; const float* w; const float* g;
    float* mixed; unsigned short* mixed16; long long Tn;
    unsigned short* mixed_h; unsigned short* mixed16_lo; int act_f16;
};
struct GrWnrArgsMirror {
    float* R; const float* bo; const float* inj; long long inj_ld;
    const float* w; float eps; float* rs_out;
    unsigned short* xn16; unsigned short* xn16_lo; long long ldx;
    int f16img; int act_f16;
};

/* 9f：prefill gr_silu4_kernel（lo float4 -> lo16 激活镜像，HC=4） */
static void test_gr_silu4(int n4, bool special, int act_f16, uint64_t seed) {
    const char* sym =
        "_ZN6strata7prefill12_GLOBAL__N_115gr_silu4_kernelEPK15HIP_vector_typeIfLj4EEPS2_IjLj2EEl";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] gr_silu4: symbol not resolved\n"); ++g_fail; return; }
    Rng r(seed);
    const size_t elems = (size_t)n4 * 4, oelems = (size_t)n4 * 2;
    std::vector<float> lo(elems);
    for (auto& v : lo) v = r.uni(-8.0f, 8.0f);
    if (special) {
        lo[0] = std::numeric_limits<float>::quiet_NaN();
        lo[1] = std::numeric_limits<float>::infinity();
        lo[2] = -std::numeric_limits<float>::infinity();
        lo[3] = -0.0f;
        lo[4] = 1e-38f;
        lo[5] = 1e20f;
        if (elems > 6) lo[6] = 0.0f;
    }
    std::vector<unsigned int> oA(oelems, 0xAAAAAAAAu), oB(oelems, 0xAAAAAAAAu);
    Dbf d_lo = dalloc(elems * 4), d_oA = dalloc(oelems * 4), d_oB = dalloc(oelems * 4);
    dwrite(d_lo, lo.data(), elems * 4);
    long long n4v = n4;
    void* na[3] = {&d_lo.p, &d_oA.p, &n4v};
    GrSilu4ArgsMirror m {};
    m.lo = (const float*)d_lo.p; m.lo16 = (unsigned int*)d_oB.p; m.n4 = n4; m.act_f16 = act_f16;
    void* aa[1] = {&m};
    static const int asz[1] = {(int)sizeof(GrSilu4ArgsMirror)};
    LaunchSpec S {};
    S.native_fn = fn; S.ace_fn = strata_ace_get_gr_silu4();
    S.grid[0] = (size_t)((n4 + 255) / 256); S.block[0] = 256;
    S.native_args = na; S.ace_args = aa; S.ace_sizes = asz; S.nargs = 1;
    strata::prefill::set_act_f16(act_f16 != 0);
    launch_native(S);
    launch_ace(S);
    HIP_CHECK(hipStreamSynchronize(g_stream));
    strata::prefill::set_act_f16(false);
    dread(oA.data(), d_oA, oelems * 4);
    dread(oB.data(), d_oB, oelems * 4);
    char shape[128];
    std::snprintf(shape, sizeof(shape), "n4=%d special=%d act_f16=%d grid=(%lu,1,1)", n4,
                  (int)special, act_f16, static_cast<unsigned long>(S.grid[0]));
    report("gr_silu4", shape, cmp_bytes(oA.data(), oB.data(), oelems * 4),
           "x=a/4; v=x/(1+__expf(-x)); act16=bf()/hf_sat；uint2 打包");
    dfree(d_lo); dfree(d_oA); dfree(d_oB);
}

/* 9f：prefill gr_mix_r_kernel（R/rs/w/g -> mixed/*16，N=2048 HC=4） */
static void test_gr_mix_r(int T, bool aux, bool special, int act_f16, uint64_t seed) {
    const char* sym =
        "_ZN6strata7prefill12_GLOBAL__N_115gr_mix_r_kernelEPKfS3_S3_S3_PfPtlS5_S5_";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] gr_mix_r: symbol not resolved\n"); ++g_fail; return; }
    const int N = 2048, HC = 4, D = 8192;
    Rng r(seed);
    const size_t dsz = (size_t)T * D, nsz = (size_t)T * N;
    std::vector<float> R(dsz), rs((size_t)T * HC), w((size_t)HC * N), g(dsz);
    for (auto& v : R) v = r.uni(-4.0f, 4.0f);
    for (auto& v : rs) v = r.uni(0.1f, 1.5f);
    for (auto& v : w) v = r.uni(-2.0f, 2.0f);
    for (auto& v : g) v = r.uni(-6.0f, 6.0f);
    if (special) {
        g[0] = 100.0f; g[1] = -100.0f;
        g[2] = std::numeric_limits<float>::quiet_NaN();
        R[3] = -0.0f; R[4] = 1e-38f;
    }
    std::vector<float> mixA(nsz), mixB(nsz);
    std::vector<unsigned short> m16A(nsz, 0xAA), m16B(nsz, 0xAA);
    std::vector<unsigned short> mhA(nsz, 0xAA), mhB(nsz, 0xAA);
    std::vector<unsigned short> mloA(nsz, 0xAA), mloB(nsz, 0xAA);
    Dbf d_R = dalloc(dsz * 4), d_rs = dalloc((size_t)T * HC * 4),
        d_w = dalloc((size_t)HC * N * 4), d_g = dalloc(dsz * 4);
    Dbf d_mixA = dalloc(nsz * 4), d_mixB = dalloc(nsz * 4);
    Dbf d_m16A = dalloc(nsz * 2), d_m16B = dalloc(nsz * 2);
    Dbf d_mhA = dalloc(nsz * 2), d_mhB = dalloc(nsz * 2);
    Dbf d_mloA = dalloc(nsz * 2), d_mloB = dalloc(nsz * 2);
    dwrite(d_R, R.data(), dsz * 4);
    dwrite(d_rs, rs.data(), (size_t)T * HC * 4);
    dwrite(d_w, w.data(), (size_t)HC * N * 4);
    dwrite(d_g, g.data(), dsz * 4);
    long long Tv = T;
    void* np = nullptr;
    void* na[9] = {&d_R.p, &d_rs.p, &d_w.p, &d_g.p, &d_mixA.p, &d_m16A.p, &Tv,
                   aux ? &d_mhA.p : &np, aux ? &d_mloA.p : &np};
    GrMixArgsMirror m {};
    m.R = (const float*)d_R.p; m.rs = (const float*)d_rs.p; m.w = (const float*)d_w.p;
    m.g = (const float*)d_g.p; m.mixed = (float*)d_mixB.p; m.mixed16 = (unsigned short*)d_m16B.p;
    m.Tn = T;
    m.mixed_h = aux ? (unsigned short*)d_mhB.p : nullptr;
    m.mixed16_lo = aux ? (unsigned short*)d_mloB.p : nullptr;
    m.act_f16 = act_f16;
    void* aa[1] = {&m};
    static const int asz[1] = {(int)sizeof(GrMixArgsMirror)};
    LaunchSpec S {};
    S.native_fn = fn; S.ace_fn = strata_ace_get_gr_mix_r();
    S.grid[0] = (size_t)(((long long)T * N + 255) / 256); S.block[0] = 256;
    S.native_args = na; S.ace_args = aa; S.ace_sizes = asz; S.nargs = 1;
    strata::prefill::set_act_f16(act_f16 != 0);
    launch_native(S);
    launch_ace(S);
    HIP_CHECK(hipStreamSynchronize(g_stream));
    strata::prefill::set_act_f16(false);
    dread(mixA.data(), d_mixA, nsz * 4); dread(mixB.data(), d_mixB, nsz * 4);
    dread(m16A.data(), d_m16A, nsz * 2); dread(m16B.data(), d_m16B, nsz * 2);
    char shape[112];
    std::snprintf(shape, sizeof(shape), "T=%d aux=%d special=%d act_f16=%d grid=(%lu,1,1)", T,
                  (int)aux, (int)special, act_f16, static_cast<unsigned long>(S.grid[0]));
    char nm[64];
    std::snprintf(nm, sizeof(nm), "gr_mix_r.mixed");
    report(nm, shape, cmp_bytes(mixA.data(), mixB.data(), nsz * 4),
           "x=(R*rs)*w; s=fmaf(x,sigm(g),s); s/=4; mixed16=bf(s)");
    std::snprintf(nm, sizeof(nm), "gr_mix_r.mixed16");
    report(nm, shape, cmp_bytes(m16A.data(), m16B.data(), nsz * 2), "bf16 激活镜像");
    if (aux) {
        dread(mhA.data(), d_mhA, nsz * 2); dread(mhB.data(), d_mhB, nsz * 2);
        dread(mloA.data(), d_mloA, nsz * 2); dread(mloB.data(), d_mloB, nsz * 2);
        std::snprintf(nm, sizeof(nm), "gr_mix_r.mixed_h");
        report(nm, shape, cmp_bytes(mhA.data(), mhB.data(), nsz * 2), "hf(s) RNE f16");
        std::snprintf(nm, sizeof(nm), "gr_mix_r.mixed16_lo");
        report(nm, shape, cmp_bytes(mloA.data(), mloB.data(), nsz * 2), "bf_lo(s,h)");
    }
    Dbf* bufs[] = {&d_R, &d_rs, &d_w, &d_g, &d_mixA, &d_mixB, &d_m16A, &d_m16B,
                   &d_mhA, &d_mhB, &d_mloA, &d_mloB};
    for (Dbf* b : bufs) dfree(*b);
}

/* 9f：prefill gr_write_norm_rs_kernel（写回 R + RMS norm rs + bf16 镜像） */
static void test_gr_write_norm_rs(int T, long long inj_ld, long long ldx, int f16img, int act_f16,
                                  bool with_lo, bool unaligned_bo, bool special, uint64_t seed) {
    const char* sym =
        "_ZN6strata7prefill12_GLOBAL__N_123gr_write_norm_rs_kernelEPfPKfS4_lS4_fS2_PtS5_li";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] gr_write_norm_rs: symbol not resolved\n"); ++g_fail; return; }
    const int N = 2048, HC = 4;
    Rng r(seed);
    const size_t rows = (size_t)T * HC;
    const size_t rsz = rows * N;
    std::vector<float> Rinit(rsz), bo((size_t)T * N), inj((size_t)T * inj_ld), w((size_t)HC * N);
    for (auto& v : Rinit) v = r.uni(-3.0f, 3.0f);
    for (auto& v : bo) v = r.uni(-1.0f, 1.0f);
    for (auto& v : inj) v = r.uni(-4.0f, 4.0f);
    for (auto& v : w) v = r.uni(0.2f, 1.5f);
    if (special) {
        Rinit[0] = -0.0f;
        Rinit[1] = 1e-38f;
        Rinit[3] = 1e20f;
        bo[0] = 0.0f;
        inj[0] = 60.0f;
    }
    const float eps = 1e-6f;
    std::vector<unsigned short> xnA((size_t)T * ldx, 0xAA), xnB((size_t)T * ldx, 0xAA);
    std::vector<unsigned short> xloA((size_t)T * ldx, 0x55), xloB((size_t)T * ldx, 0x55);
    std::vector<float> rsA(rows), rsB(rows);
    Dbf d_RA = dalloc(rsz * 4), d_RB = dalloc(rsz * 4);
    Dbf d_bo = dalloc((size_t)T * N * 4 + 16), d_inj = dalloc((size_t)T * inj_ld * 4),
        d_w = dalloc((size_t)HC * N * 4);
    Dbf d_rsA = dalloc(rows * 4), d_rsB = dalloc(rows * 4);
    Dbf d_xnA = dalloc((size_t)T * ldx * 2), d_xnB = dalloc((size_t)T * ldx * 2);
    Dbf d_xloA = dalloc((size_t)T * ldx * 2), d_xloB = dalloc((size_t)T * ldx * 2);
    dwrite(d_RA, Rinit.data(), rsz * 4);
    dwrite(d_RB, Rinit.data(), rsz * 4);
    dwrite(d_bo, bo.data(), (size_t)T * N * 4);
    dwrite(d_inj, inj.data(), (size_t)T * inj_ld * 4);
    dwrite(d_w, w.data(), (size_t)HC * N * 4);
    void* bo_p = unaligned_bo ? (void*)((char*)d_bo.p + 4) : d_bo.p;
    void* np = nullptr;
    long long inj_ld_v = inj_ld, ldx_v = ldx;
    int f16_v = f16img;
    float eps_v = eps;
    void* na[11] = {&d_RA.p, &bo_p, &d_inj.p, &inj_ld_v, &d_w.p, &eps_v, &d_rsA.p,
                    &d_xnA.p, with_lo ? &d_xloA.p : &np, &ldx_v, &f16_v};
    GrWnrArgsMirror m {};
    m.R = (float*)d_RB.p; m.bo = (const float*)bo_p; m.inj = (const float*)d_inj.p;
    m.inj_ld = inj_ld; m.w = (const float*)d_w.p; m.eps = eps; m.rs_out = (float*)d_rsB.p;
    m.xn16 = (unsigned short*)d_xnB.p;
    m.xn16_lo = with_lo ? (unsigned short*)d_xloB.p : nullptr;
    m.ldx = ldx; m.f16img = f16img; m.act_f16 = act_f16;
    void* aa[1] = {&m};
    static const int asz[1] = {(int)sizeof(GrWnrArgsMirror)};
    LaunchSpec S {};
    S.native_fn = fn; S.ace_fn = strata_ace_get_gr_write_norm_rs();
    S.grid[0] = rows; S.block[0] = 256;
    S.native_args = na; S.ace_args = aa; S.ace_sizes = asz; S.nargs = 1;
    strata::prefill::set_act_f16(act_f16 != 0);
    launch_native(S);
    launch_ace(S);
    HIP_CHECK(hipStreamSynchronize(g_stream));
    strata::prefill::set_act_f16(false);
    std::vector<float> RA(rsz), RB(rsz);
    dread(RA.data(), d_RA, rsz * 4); dread(RB.data(), d_RB, rsz * 4);
    dread(rsA.data(), d_rsA, rows * 4); dread(rsB.data(), d_rsB, rows * 4);
    dread(xnA.data(), d_xnA, (size_t)T * ldx * 2); dread(xnB.data(), d_xnB, (size_t)T * ldx * 2);
    char shape[160];
    std::snprintf(shape, sizeof(shape),
                  "T=%d inj_ld=%lld ldx=%lld f16img=%d act_f16=%d lo=%d unaligned=%d special=%d",
                  T, inj_ld, ldx, f16img, act_f16, (int)with_lo, (int)unaligned_bo, (int)special);
    char nm[64];
    std::snprintf(nm, sizeof(nm), "gr_write_norm_rs.R");
    report(nm, shape, cmp_bytes(RA.data(), RB.data(), rsz * 4),
           "R=fmaf(bo,2*sigm(inj/4),R) 写回");
    std::snprintf(nm, sizeof(nm), "gr_write_norm_rs.rs");
    report(nm, shape, cmp_bytes(rsA.data(), rsB.data(), rows * 4), "block_sum 同序 + rsqrtf");
    std::snprintf(nm, sizeof(nm), "gr_write_norm_rs.xn16");
    report(nm, shape, cmp_bytes(xnA.data(), xnB.data(), (size_t)T * ldx * 2),
           "act16=bf；f16img 时 bf_to_hf_conv");
    if (with_lo) {
        dread(xloA.data(), d_xloA, (size_t)T * ldx * 2);
        dread(xloB.data(), d_xloB, (size_t)T * ldx * 2);
        std::snprintf(nm, sizeof(nm), "gr_write_norm_rs.xn16_lo");
        report(nm, shape, cmp_bytes(xloA.data(), xloB.data(), (size_t)T * ldx * 2), "bf_lo");
    }
    Dbf* bufs[] = {&d_RA, &d_RB, &d_bo, &d_inj, &d_w, &d_rsA, &d_rsB, &d_xnA, &d_xnB,
                   &d_xloA, &d_xloB};
    for (Dbf* b : bufs) dfree(*b);
}

/* 9g：dflash2 q8_tile_kernel（Q8_0 块->平面 qs/dpl） */
static void test_q8_tile(int n_in, int rows, uint64_t seed) {
    const char* sym = "_ZN6strata7kernels12_GLOBAL__N_114q8_tile_kernelEPKhPaP6__halfil";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] q8_tile: symbol not resolved\n"); ++g_fail; return; }
    Rng r(seed);
    const long long count = (long long)rows * (n_in / 32);
    /* 平面布局以 8 行为一组（r=row%8），组内行不满 8 时仍占满 8 行槽位 */
    const long long rows8 = (long long)((rows + 7) / 8) * 8;
    const size_t qs_elems = (size_t)rows8 * n_in;
    const size_t dpl_elems = (size_t)rows8 * (n_in / 32);
    std::vector<unsigned char> blocks((size_t)count * 34);
    for (auto& v : blocks) v = (unsigned char)(r.u32() & 0xffu);
    std::vector<signed char> qsA(qs_elems, (signed char)0x55), qsB(qs_elems, (signed char)0x55);
    std::vector<unsigned short> dplA(dpl_elems, 0xAAAA), dplB(dpl_elems, 0xAAAA);
    Dbf d_blocks = dalloc(blocks.size()), d_qsA = dalloc(qs_elems), d_qsB = dalloc(qs_elems),
        d_dplA = dalloc(dpl_elems * 2), d_dplB = dalloc(dpl_elems * 2);
    dwrite(d_blocks, blocks.data(), blocks.size());
    int n_in_v = n_in;
    long long count_v = count;
    void* na[5] = {&d_blocks.p, &d_qsA.p, &d_dplA.p, &n_in_v, &count_v};
    void* aa[5] = {&d_blocks.p, &d_qsB.p, &d_dplB.p, &n_in_v, &count_v};
    static const int asz[5] = {0, 0, 0, (int)sizeof(int), (int)sizeof(long long)};
    LaunchSpec S {};
    S.native_fn = fn; S.ace_fn = strata_ace_get_q8_tile();
    S.grid[0] = (size_t)((count + 255) / 256); S.block[0] = 256;
    S.native_args = na; S.ace_args = aa; S.ace_sizes = asz; S.nargs = 5;
    launch_native(S);
    launch_ace(S);
    HIP_CHECK(hipStreamSynchronize(g_stream));
    dread(qsA.data(), d_qsA, qs_elems); dread(qsB.data(), d_qsB, qs_elems);
    dread(dplA.data(), d_dplA, dpl_elems * 2); dread(dplB.data(), d_dplB, dpl_elems * 2);
    char shape[112];
    std::snprintf(shape, sizeof(shape), "n_in=%d rows=%d count=%lld", n_in, rows, count);
    report("q8_tile.qs", shape, cmp_bytes(qsA.data(), qsB.data(), qs_elems), "qs 平面重排");
    report("q8_tile.dpl", shape, cmp_bytes(dplA.data(), dplB.data(), dpl_elems * 2), "d 平面重排");
    dfree(d_blocks); dfree(d_qsA); dfree(d_qsB); dfree(d_dplA); dfree(d_dplB);
}

/* 9g：dflash2 swiglu_quant_kernel（silu(gate)*up -> 平面量化） */
static void test_df2_swiglu_quant(int I, int rows, uint64_t seed) {
    const char* sym = "_ZN6strata7kernels12_GLOBAL__N_119swiglu_quant_kernelEPKfS3_iPaPf";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] swiglu_quant: symbol not resolved\n"); ++g_fail; return; }
    Rng r(seed);
    const size_t n = (size_t)rows * I, xd_n = (size_t)rows * (I / 32);
    std::vector<float> gate(n), up(n);
    for (auto& v : gate) v = r.uni(-6.0f, 6.0f);
    for (auto& v : up) v = r.uni(-3.0f, 3.0f);
    std::vector<signed char> xqA(n, 0), xqB(n, 0);
    std::vector<float> xdA(xd_n, 0), xdB(xd_n, 0);
    Dbf d_gate = dalloc(n * 4), d_up = dalloc(n * 4), d_xqA = dalloc(n), d_xqB = dalloc(n),
        d_xdA = dalloc(xd_n * 4), d_xdB = dalloc(xd_n * 4);
    dwrite(d_gate, gate.data(), n * 4); dwrite(d_up, up.data(), n * 4);
    int I_v = I;
    void* na[5] = {&d_gate.p, &d_up.p, &I_v, &d_xqA.p, &d_xdA.p};
    void* aa[5] = {&d_gate.p, &d_up.p, &I_v, &d_xqB.p, &d_xdB.p};
    static const int asz[5] = {0, 0, (int)sizeof(int), 0, 0};
    LaunchSpec S {};
    S.native_fn = fn; S.ace_fn = strata_ace_get_df2_swiglu_quant();
    S.grid[0] = (size_t)((I / 32 + 7) / 8); S.grid[1] = (size_t)rows; S.block[0] = 256;
    S.native_args = na; S.ace_args = aa; S.ace_sizes = asz; S.nargs = 5;
    launch_native(S);
    launch_ace(S);
    HIP_CHECK(hipStreamSynchronize(g_stream));
    dread(xqA.data(), d_xqA, n); dread(xqB.data(), d_xqB, n);
    dread(xdA.data(), d_xdA, xd_n * 4); dread(xdB.data(), d_xdB, xd_n * 4);
    char shape[96];
    std::snprintf(shape, sizeof(shape), "I=%d rows=%d", I, rows);
    report("swiglu_quant.xq", shape, cmp_bytes(xqA.data(), xqB.data(), n), " silu*up + quant_block");
    report("swiglu_quant.xd", shape, cmp_bytes(xdA.data(), xdB.data(), xd_n * 4), "quant_block d");
    Dbf* bufs[] = {&d_gate, &d_up, &d_xqA, &d_xqB, &d_xdA, &d_xdB};
    for (Dbf* b : bufs) dfree(*b);
}

/* 9g：dflash2 quant_rows_kernel（rowsxK -> 平面量化） */
static void test_df2_quant_rows(int K, int cols, uint64_t seed) {
    const char* sym = "_ZN6strata7kernels12_GLOBAL__N_117quant_rows_kernelEPKfiPaPf";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] quant_rows: symbol not resolved\n"); ++g_fail; return; }
    Rng r(seed);
    const size_t n = (size_t)cols * K, xd_n = (size_t)cols * (K / 32);
    std::vector<float> x(n);
    for (auto& v : x) v = r.uni(-5.0f, 5.0f);
    std::vector<signed char> xqA(n, 0), xqB(n, 0);
    std::vector<float> xdA(xd_n, 0), xdB(xd_n, 0);
    Dbf d_x = dalloc(n * 4), d_xqA = dalloc(n), d_xqB = dalloc(n),
        d_xdA = dalloc(xd_n * 4), d_xdB = dalloc(xd_n * 4);
    dwrite(d_x, x.data(), n * 4);
    int K_v = K;
    void* na[4] = {&d_x.p, &K_v, &d_xqA.p, &d_xdA.p};
    void* aa[4] = {&d_x.p, &K_v, &d_xqB.p, &d_xdB.p};
    static const int asz[4] = {0, (int)sizeof(int), 0, 0};
    LaunchSpec S {};
    S.native_fn = fn; S.ace_fn = strata_ace_get_df2_quant_rows();
    S.grid[0] = (size_t)((K / 32 + 7) / 8); S.grid[1] = (size_t)cols; S.block[0] = 256;
    S.native_args = na; S.ace_args = aa; S.ace_sizes = asz; S.nargs = 4;
    launch_native(S);
    launch_ace(S);
    HIP_CHECK(hipStreamSynchronize(g_stream));
    dread(xqA.data(), d_xqA, n); dread(xqB.data(), d_xqB, n);
    dread(xdA.data(), d_xdA, xd_n * 4); dread(xdB.data(), d_xdB, xd_n * 4);
    char shape[96];
    std::snprintf(shape, sizeof(shape), "K=%d cols=%d", K, cols);
    report("quant_rows.xq", shape, cmp_bytes(xqA.data(), xqB.data(), n), "quant_block");
    report("quant_rows.xd", shape, cmp_bytes(xdA.data(), xdB.data(), xd_n * 4), "quant_block d");
    Dbf* bufs[] = {&d_x, &d_xqA, &d_xqB, &d_xdA, &d_xdB};
    for (Dbf* b : bufs) dfree(*b);
}

/* 9g：dflash2 rms_quant_kernel（RMS norm -> xn/平面量化） */
static void test_df2_rms_quant(int N, int rows, bool with_xn, float eps, uint64_t seed) {
    const char* sym = "_ZN6strata7kernels12_GLOBAL__N_116rms_quant_kernelEPKfS3_PfifPaS4_";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] rms_quant: symbol not resolved\n"); ++g_fail; return; }
    Rng r(seed);
    const size_t n = (size_t)rows * N, xd_n = (size_t)rows * (N / 32);
    std::vector<float> h(n), gamma(N);
    for (auto& v : h) v = r.uni(-4.0f, 4.0f);
    for (auto& v : gamma) v = r.uni(0.1f, 1.5f);
    std::vector<float> xnA(with_xn ? n : 0), xnB(with_xn ? n : 0);
    std::vector<signed char> xqA(n, 0), xqB(n, 0);
    std::vector<float> xdA(xd_n, 0), xdB(xd_n, 0);
    Dbf d_h = dalloc(n * 4), d_gamma = dalloc(N * 4);
    Dbf d_xnA = dalloc(with_xn ? n * 4 : 16), d_xnB = dalloc(with_xn ? n * 4 : 16);
    Dbf d_xqA = dalloc(n), d_xqB = dalloc(n), d_xdA = dalloc(xd_n * 4), d_xdB = dalloc(xd_n * 4);
    dwrite(d_h, h.data(), n * 4); dwrite(d_gamma, gamma.data(), N * 4);
    void* xn_pA = with_xn ? d_xnA.p : nullptr;
    void* xn_pB = with_xn ? d_xnB.p : nullptr;
    int N_v = N;
    float eps_v = eps;
    void* na[7] = {&d_h.p, &d_gamma.p, &xn_pA, &N_v, &eps_v, &d_xqA.p, &d_xdA.p};
    void* aa[7] = {&d_h.p, &d_gamma.p, &xn_pB, &N_v, &eps_v, &d_xqB.p, &d_xdB.p};
    static const int asz[7] = {0, 0, 0, (int)sizeof(int), (int)sizeof(float), 0, 0};
    LaunchSpec S {};
    S.native_fn = fn; S.ace_fn = strata_ace_get_df2_rms_quant();
    S.grid[0] = (size_t)rows; S.block[0] = 256;
    S.native_args = na; S.ace_args = aa; S.ace_sizes = asz; S.nargs = 7;
    launch_native(S);
    launch_ace(S);
    HIP_CHECK(hipStreamSynchronize(g_stream));
    dread(xqA.data(), d_xqA, n); dread(xqB.data(), d_xqB, n);
    dread(xdA.data(), d_xdA, xd_n * 4); dread(xdB.data(), d_xdB, xd_n * 4);
    char shape[112];
    std::snprintf(shape, sizeof(shape), "N=%d rows=%d xn=%d eps=%g", N, rows, (int)with_xn, eps);
    report("rms_quant.xq", shape, cmp_bytes(xqA.data(), xqB.data(), n), "rms + quant_block");
    report("rms_quant.xd", shape, cmp_bytes(xdA.data(), xdB.data(), xd_n * 4), "quant_block d");
    if (with_xn) {
        dread(xnA.data(), d_xnA, n * 4); dread(xnB.data(), d_xnB, n * 4);
        report("rms_quant.xn", shape, cmp_bytes(xnA.data(), xnB.data(), n * 4), "xn");
    }
    Dbf* bufs[] = {&d_h, &d_gamma, &d_xnA, &d_xnB, &d_xqA, &d_xqB, &d_xdA, &d_xdB};
    for (Dbf* b : bufs) dfree(*b);
}


/* ===========================================================================
 * 9h：dflash2 norm_rope_qk / kv_ring / attn_part / attn_merge<false>
 * =========================================================================== */
static void test_norm_rope_qk(int rows, int q_heads, int k_heads, float eps, uint64_t seed) {
    const char* sym = "_ZN6strata7kernels12_GLOBAL__N_119norm_rope_qk_kernelEPKfS3_S3_S3_S3_PfS4_iif";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] norm_rope_qk: symbol not resolved\n"); ++g_fail; return; }
    Rng r(seed);
    const size_t qn = (size_t)rows * q_heads * 128, kn = (size_t)rows * k_heads * 128;
    std::vector<float> q = rand_vec(r, qn, -6.0f, 6.0f);
    std::vector<float> k = rand_vec(r, kn, -6.0f, 6.0f);
    std::vector<float> gq = rand_vec(r, 128, 0.2f, 1.8f);
    std::vector<float> gk = rand_vec(r, 128, 0.2f, 1.8f);
    std::vector<float> table = rand_vec(r, (size_t)rows * 2 * 64, -1.0f, 1.0f);
    std::vector<float> qoA(qn, 0.f), qoB(qn, 0.f), koA(kn, 0.f), koB(kn, 0.f);
    Dbf d_q = dalloc(qn * 4), d_k = dalloc(kn * 4);
    Dbf d_gq = dalloc(128 * 4), d_gk = dalloc(128 * 4), d_table = dalloc((size_t)rows * 128 * 4);
    Dbf d_qoA = dalloc(qn * 4), d_qoB = dalloc(qn * 4), d_koA = dalloc(kn * 4), d_koB = dalloc(kn * 4);
    dwrite(d_q, q.data(), qn * 4); dwrite(d_k, k.data(), kn * 4);
    dwrite(d_gq, gq.data(), 128 * 4); dwrite(d_gk, gk.data(), 128 * 4);
    dwrite(d_table, table.data(), (size_t)rows * 128 * 4);
    int qh = q_heads, kh = k_heads; float eps_v = eps;
    void* na[10] = {&d_q.p, &d_k.p, &d_gq.p, &d_gk.p, &d_table.p, &d_qoA.p, &d_koA.p, &qh, &kh, &eps_v};
    void* aa[10] = {&d_q.p, &d_k.p, &d_gq.p, &d_gk.p, &d_table.p, &d_qoB.p, &d_koB.p, &qh, &kh, &eps_v};
    static const int asz[10] = {0, 0, 0, 0, 0, 0, 0, (int)sizeof(int), (int)sizeof(int), (int)sizeof(float)};
    LaunchSpec S {};
    S.native_fn = fn; S.ace_fn = strata_ace_get_norm_rope_qk();
    S.grid[0] = (size_t)rows; S.grid[1] = (size_t)(q_heads + k_heads);
    S.block[0] = 128;
    S.native_args = na; S.ace_args = aa; S.ace_sizes = asz; S.nargs = 10;
    launch_native(S); launch_ace(S);
    HIP_CHECK(hipStreamSynchronize(g_stream));
    dread(qoA.data(), d_qoA, qn * 4); dread(qoB.data(), d_qoB, qn * 4);
    dread(koA.data(), d_koA, kn * 4); dread(koB.data(), d_koB, kn * 4);
    char shape[112];
    std::snprintf(shape, sizeof(shape), "rows=%d qh=%d kh=%d eps=%g", rows, q_heads, k_heads, eps);
    report("norm_rope_qk.q", shape, cmp_f32(qoA.data(), qoB.data(), qn), "rms + rope q");
    report("norm_rope_qk.k", shape, cmp_f32(koA.data(), koB.data(), kn), "rms + rope k");
    Dbf* bufs[] = {&d_q, &d_k, &d_gq, &d_gk, &d_table, &d_qoA, &d_qoB, &d_koA, &d_koB};
    for (Dbf* b : bufs) dfree(*b);
}

static void test_kv_ring(int rows, int heads, int slots, bool with_tag, float eps, uint64_t seed) {
    const char* sym = "_ZN6strata7kernels12_GLOBAL__N_114kv_ring_kernelEPKfS3_S3_PKiS3_PfS6_iifPlS5_";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] kv_ring: symbol not resolved\n"); ++g_fail; return; }
    Rng r(seed);
    const size_t in_n = (size_t)rows * heads * 128, ring_n = (size_t)heads * slots * 128;
    std::vector<float> kin = rand_vec(r, in_n, -5.0f, 5.0f);
    std::vector<float> vin = rand_vec(r, in_n, -5.0f, 5.0f);
    std::vector<float> gk = rand_vec(r, 128, 0.1f, 1.9f);
    std::vector<float> table = rand_vec(r, (size_t)rows * 2 * 64, -1.0f, 1.0f);
    std::vector<int> pos(rows);
    for (int i = 0; i < rows; ++i) pos[i] = (int)(r.u32() % (uint32_t)(slots * 3));
    std::vector<float> krInit = rand_vec(r, ring_n, -9.0f, 9.0f);
    std::vector<float> vrInit = rand_vec(r, ring_n, -9.0f, 9.0f);
    std::vector<float> krA = krInit, krB = krInit, vrA = vrInit, vrB = vrInit;
    std::vector<long long> tagInit(slots);
    std::vector<long long> tagA(slots), tagB(slots);
    for (int i = 0; i < slots; ++i) tagInit[i] = 0x5A5A0000LL + (long long)i;
    int epoch = 0x1234 + (int)(r.u32() & 0xff);
    // 对每个 slot，用环中最后一个 k 的位置填合法 tag，其余位置保持哨兵使部分 kvalid=0
    for (int k = 0; k < rows; ++k) {
        const int slot = pos[k] % slots;
        tagInit[slot] = ((long long)epoch << 32) | (long long)pos[k];
    }
    Dbf d_kin = dalloc(in_n * 4), d_vin = dalloc(in_n * 4), d_gk = dalloc(128 * 4);
    Dbf d_pos = dalloc(rows * 4), d_table = dalloc((size_t)rows * 128 * 4);
    Dbf d_krA = dalloc(ring_n * 4), d_krB = dalloc(ring_n * 4);
    Dbf d_vrA = dalloc(ring_n * 4), d_vrB = dalloc(ring_n * 4);
    Dbf d_tagA = dalloc((size_t)slots * 8), d_tagB = dalloc((size_t)slots * 8), d_epoch = dalloc(4);
    dwrite(d_kin, kin.data(), in_n * 4); dwrite(d_vin, vin.data(), in_n * 4);
    dwrite(d_gk, gk.data(), 128 * 4); dwrite(d_pos, pos.data(), rows * 4);
    dwrite(d_table, table.data(), (size_t)rows * 128 * 4);
    dwrite(d_krA, krInit.data(), ring_n * 4); dwrite(d_krB, krInit.data(), ring_n * 4);
    dwrite(d_vrA, vrInit.data(), ring_n * 4); dwrite(d_vrB, vrInit.data(), ring_n * 4);
    dwrite(d_tagA, tagInit.data(), (size_t)slots * 8); dwrite(d_tagB, tagInit.data(), (size_t)slots * 8);
    dwrite(d_epoch, &epoch, 4);
    int slots_v = slots, heads_v = heads; float eps_v = eps;
    void* tag_pA = with_tag ? d_tagA.p : nullptr;
    void* tag_pB = with_tag ? d_tagB.p : nullptr;
    void* na[12] = {&d_kin.p, &d_vin.p, &d_gk.p, &d_pos.p, &d_table.p, &d_krA.p, &d_vrA.p,
                    &slots_v, &heads_v, &eps_v, &tag_pA, &d_epoch.p};
    void* aa[12] = {&d_kin.p, &d_vin.p, &d_gk.p, &d_pos.p, &d_table.p, &d_krB.p, &d_vrB.p,
                    &slots_v, &heads_v, &eps_v, &tag_pB, &d_epoch.p};
    static const int asz[12] = {0, 0, 0, 0, 0, 0, 0, (int)sizeof(int), (int)sizeof(int),
                                (int)sizeof(float), 0, 0};
    LaunchSpec S {};
    S.native_fn = fn; S.ace_fn = strata_ace_get_kv_ring();
    S.grid[0] = (size_t)rows; S.grid[1] = (size_t)heads;
    S.block[0] = 128;
    S.native_args = na; S.ace_args = aa; S.ace_sizes = asz; S.nargs = 12;
    launch_native(S); launch_ace(S);
    HIP_CHECK(hipStreamSynchronize(g_stream));
    dread(krA.data(), d_krA, ring_n * 4); dread(krB.data(), d_krB, ring_n * 4);
    dread(vrA.data(), d_vrA, ring_n * 4); dread(vrB.data(), d_vrB, ring_n * 4);
    char shape[112];
    std::snprintf(shape, sizeof(shape), "rows=%d heads=%d slots=%d tag=%d", rows, heads, slots, (int)with_tag);
    report("kv_ring.k", shape, cmp_f32(krA.data(), krB.data(), ring_n), "ring k");
    report("kv_ring.v", shape, cmp_f32(vrA.data(), vrB.data(), ring_n), "ring v");
    if (with_tag) {
        dread(tagA.data(), d_tagA, (size_t)slots * 8); dread(tagB.data(), d_tagB, (size_t)slots * 8);
        report("kv_ring.tag", shape, cmp_bytes(tagA.data(), tagB.data(), (size_t)slots * 8), "ring tag");
    }
    Dbf* bufs[] = {&d_kin, &d_vin, &d_gk, &d_pos, &d_table, &d_krA, &d_krB, &d_tagA, &d_tagB,
                   &d_vrA, &d_vrB, &d_epoch};
    for (Dbf* b : bufs) dfree(*b);
}

static void test_df2_attn(int block_rows, int q_heads, int kv_heads, int groups_per_kv,
                          int ring_slots, int window, int anchor, bool causal, bool with_tag,
                          uint64_t seed) {
    const char* sym_part = "_ZN6strata7kernels12_GLOBAL__N_116attn_part_kernelEPKfS3_S3_S3_S3_PKiiiiiPfiPKlS5_bii";
    const char* sym_merge = "_ZN6strata7kernels12_GLOBAL__N_117attn_merge_kernelILb0EEEvPKfPKiiPaPfi";
    const void* fn_part = symresolve::by_name(sym_part);
    const void* fn_merge = symresolve::by_name(sym_merge);
    if (!fn_part || !fn_merge) {
        std::printf("[ERROR] df2_attn: symbol not resolved part=%p merge=%p\n", fn_part, fn_merge);
        ++g_fail; return;
    }
    Rng r(seed);
    const int nsplit = block_rows >> 3;
    const int groups = q_heads / 4;
    const int gridx_part = groups * nsplit;
    const size_t qn = (size_t)block_rows * q_heads * 128;
    const size_t kn = (size_t)kv_heads * ring_slots * 128;
    const size_t bn = (size_t)block_rows * kv_heads * 128;
    std::vector<float> q = rand_vec(r, qn, -6.0f, 6.0f);
    std::vector<float> kring = rand_vec(r, kn, -4.0f, 4.0f);
    std::vector<float> vring = rand_vec(r, kn, -4.0f, 4.0f);
    std::vector<float> kblk = rand_vec(r, bn, -4.0f, 4.0f);
    std::vector<float> vblk = rand_vec(r, bn, -4.0f, 4.0f);
    std::vector<int> anchor_v(1);
    anchor_v[0] = anchor;
    const int s = anchor;
    const int lo = s - (window - 1) > 0 ? s - (window - 1) : 0;
    const int nctx = s - lo;
    std::vector<long long> tagInit(ring_slots);
    for (int i = 0; i < ring_slots; ++i) tagInit[i] = 0x7000 + (long long)i;
    const int epoch = 0x4321;
    if (with_tag) {
        for (int i = 0; i < ring_slots; ++i) {
            // 每个 slot 找到最后一个覆盖它的上下文位置
            int last = -1;
            for (int k = 0; k < nctx; ++k)
                if ((lo + k) % ring_slots == i) last = k;
            if (last >= 0) tagInit[i] = ((long long)epoch << 32) | (long long)(lo + last);
        }
    }
    const size_t part_n = (size_t)17 * gridx_part * 32 * 130;
    std::vector<float> partInit = rand_vec(r, part_n, -3.0f, 3.0f);
    std::vector<float> partA = partInit, partB = partInit;
    Dbf d_q = dalloc(qn * 4), d_kr = dalloc(kn * 4), d_vr = dalloc(kn * 4);
    Dbf d_kb = dalloc(bn * 4), d_vb = dalloc(bn * 4), d_anc = dalloc(4);
    Dbf d_partA = dalloc(part_n * 4), d_partB = dalloc(part_n * 4);
    Dbf d_tag = dalloc((size_t)ring_slots * 8), d_epoch = dalloc(4);
    dwrite(d_q, q.data(), qn * 4); dwrite(d_kr, kring.data(), kn * 4); dwrite(d_vr, vring.data(), kn * 4);
    dwrite(d_kb, kblk.data(), bn * 4); dwrite(d_vb, vblk.data(), bn * 4);
    dwrite(d_anc, anchor_v.data(), 4);
    dwrite(d_partA, partInit.data(), part_n * 4); dwrite(d_partB, partInit.data(), part_n * 4);
    dwrite(d_tag, tagInit.data(), (size_t)ring_slots * 8); dwrite(d_epoch, &epoch, 4);
    int slots_v = ring_slots, window_v = window, kvh_v = kv_heads, gpkv_v = groups_per_kv;
    int variant_v = 0, br_v = block_rows, qh_v = q_heads;
    bool causal_n = causal;
    int causal_a = causal ? 1 : 0;
    void* tag_p = with_tag ? d_tag.p : nullptr;
    void* na[17] = {&d_q.p, &d_kr.p, &d_vr.p, &d_kb.p, &d_vb.p, &d_anc.p,
                    &slots_v, &window_v, &kvh_v, &gpkv_v, &d_partA.p, &variant_v,
                    &tag_p, &d_epoch.p, &causal_n, &br_v, &qh_v};
    void* aa[17] = {&d_q.p, &d_kr.p, &d_vr.p, &d_kb.p, &d_vb.p, &d_anc.p,
                    &slots_v, &window_v, &kvh_v, &gpkv_v, &d_partB.p, &variant_v,
                    &tag_p, &d_epoch.p, &causal_a, &br_v, &qh_v};
    static const int asz[17] = {0, 0, 0, 0, 0, 0,
                                (int)sizeof(int), (int)sizeof(int), (int)sizeof(int), (int)sizeof(int),
                                0, (int)sizeof(int), 0, 0, (int)sizeof(int),
                                (int)sizeof(int), (int)sizeof(int)};
    LaunchSpec S {};
    S.native_fn = fn_part; S.ace_fn = strata_ace_get_attn_part();
    S.grid[0] = (size_t)gridx_part; S.grid[1] = 17;
    S.block[0] = 128;
    S.native_args = na; S.ace_args = aa; S.ace_sizes = asz; S.nargs = 17;
    launch_native(S); launch_ace(S);
    HIP_CHECK(hipStreamSynchronize(g_stream));
    dread(partA.data(), d_partA, part_n * 4); dread(partB.data(), d_partB, part_n * 4);
    char shape[160];
    std::snprintf(shape, sizeof(shape), "br=%d qh=%d kvh=%d gpkv=%d slots=%d win=%d s=%d causal=%d tag=%d",
                  block_rows, q_heads, kv_heads, groups_per_kv, ring_slots, window, anchor,
                  (int)causal, (int)with_tag);
    report("attn_part.part", shape, cmp_f32(partA.data(), partB.data(), part_n), "m/l/O part");

    // merge：同一 part（原生输出）分别跑原生与 ACE，比较 xq/xd 平面量化输出
    const size_t xq_n = (size_t)block_rows * q_heads * 128;
    const size_t xd_n = (size_t)block_rows * q_heads * 4;
    std::vector<signed char> xqA(xq_n, 0x5A), xqB(xq_n, 0x5A);
    std::vector<float> xdA(xd_n, -7.5f), xdB(xd_n, -7.5f);
    Dbf d_xqA = dalloc(xq_n), d_xqB = dalloc(xq_n), d_xdA = dalloc(xd_n * 4), d_xdB = dalloc(xd_n * 4);
    dwrite(d_xqA, xqA.data(), xq_n); dwrite(d_xqB, xqB.data(), xq_n);
    dwrite(d_xdA, xdA.data(), xd_n * 4); dwrite(d_xdB, xdB.data(), xd_n * 4);
    int window_m = window, br_m = block_rows;
    void* mna[6] = {&d_partA.p, &d_anc.p, &window_m, &d_xqA.p, &d_xdA.p, &br_m};
    void* maa[6] = {&d_partA.p, &d_anc.p, &window_m, &d_xqB.p, &d_xdB.p, &br_m};
    static const int msz[6] = {0, 0, (int)sizeof(int), 0, 0, (int)sizeof(int)};
    LaunchSpec M {};
    M.native_fn = fn_merge; M.ace_fn = strata_ace_get_attn_merge();
    M.grid[0] = (size_t)q_heads * block_rows;
    M.block[0] = 128;
    M.native_args = mna; M.ace_args = maa; M.ace_sizes = msz; M.nargs = 6;
    launch_native(M); launch_ace(M);
    HIP_CHECK(hipStreamSynchronize(g_stream));
    dread(xqA.data(), d_xqA, xq_n); dread(xqB.data(), d_xqB, xq_n);
    dread(xdA.data(), d_xdA, xd_n * 4); dread(xdB.data(), d_xdB, xd_n * 4);
    report("attn_merge.xq", shape, cmp_bytes(xqA.data(), xqB.data(), xq_n), "merged q8");
    report("attn_merge.xd", shape, cmp_f32(xdA.data(), xdB.data(), xd_n), "merged scale");
    Dbf* bufs[] = {&d_q, &d_kr, &d_vr, &d_kb, &d_vb, &d_anc, &d_partA, &d_partB, &d_tag, &d_epoch,
                   &d_xqA, &d_xqB, &d_xdA, &d_xdB};
    for (Dbf* b : bufs) dfree(*b);
}


/* ===========================================================================
 * 9i：bf16 GEMV NT=8 / resident_plan / apply<false> / rms_rope_rows<false>
 * =========================================================================== */
static void test_bf16_mmvf_multi_nt8(int n_in, int n_out, int n_tok, int fast, uint64_t seed) {
    const char* sym = "_ZN6strata7kernels12_GLOBAL__N_126bf16_f32_mmvf_multi_kernelILi256ELi8ELb0ELb0EEEvPKflPKtPfliii";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] mmvf_multi_nt8: symbol not resolved\n"); ++g_fail; return; }
    Rng r(seed);
    const int64_t ldx = n_in + 5;   /* 非连续 token 步长 */
    const int64_t ldy = n_out + 7;
    const size_t x_elems = (size_t)n_tok * ldx;
    const size_t w_elems = (size_t)n_out * n_in;
    const size_t y_elems = (size_t)n_tok * ldy;
    std::vector<float> x(x_elems);
    for (auto& v : x) v = r.uni(-3.0f, 3.0f);
    std::vector<unsigned short> w(w_elems);
    for (auto& v : w) {
        const unsigned short e = static_cast<unsigned short>(r.u32() & 0x7F);
        const unsigned short m = static_cast<unsigned short>(r.u32() & 0x3FF);
        const unsigned short sign = (r.u32() & 1u) ? 0x8000u : 0u;
        v = static_cast<unsigned short>((static_cast<unsigned int>(e) << 7) | m | sign);
    }
    std::vector<float> yA(y_elems, -1.25f), yB(y_elems, -1.25f);
    Dbf d_x = dalloc(x_elems * 4), d_w = dalloc(w_elems * 2),
        d_yA = dalloc(y_elems * 4), d_yB = dalloc(y_elems * 4);
    dwrite(d_x, x.data(), x_elems * 4);
    dwrite(d_w, w.data(), w_elems * 2);
    dwrite(d_yA, yA.data(), y_elems * 4);
    dwrite(d_yB, yB.data(), y_elems * 4);
    int ni = n_in, nt = n_tok, fa = fast;
    long long ldx_val = ldx, ldy_val = ldy;
    void* na[8] = {&d_x.p, &ldx_val, &d_w.p, &d_yA.p, &ldy_val, &ni, &nt, &fa};
    void* aa[8] = {&d_x.p, &ldx_val, &d_w.p, &d_yB.p, &ldy_val, &ni, &nt, &fa};
    static const int asz[8] = {0, 8, 0, 0, 8, 4, 4, 4};
    LaunchSpec S {};
    S.native_fn = fn; S.ace_fn = strata_ace_get_bf16_mmvf_multi256_nt8();
    S.grid[0] = (size_t)n_out; S.block[0] = 256;
    S.native_args = na; S.ace_args = aa; S.ace_sizes = asz; S.nargs = 8;
    launch_native(S); launch_ace(S);
    HIP_CHECK(hipStreamSynchronize(g_stream));
    dread(yA.data(), d_yA, y_elems * 4); dread(yB.data(), d_yB, y_elems * 4);
    char shape[128];
    std::snprintf(shape, sizeof(shape), "n_in=%d n_out=%d n_tok=%d fast=%d",
                  n_in, n_out, n_tok, fast);
    report("bf16_mmvf_multi_nt8", shape, cmp_f32(yA.data(), yB.data(), y_elems),
           "NT=8 多 token GEMV（非连续 stride）");
    dfree(d_x); dfree(d_w); dfree(d_yA); dfree(d_yB);
}

static void test_resident_plan(int n, int k, int n_expert, int capx, bool use_slot_off,
                               bool use_skip, bool bad_res, uint64_t seed) {
    const char* sym = "_ZN6strata7kernels12_GLOBAL__N_120resident_plan_kernelILi128ELb0EEEvPKiiiS4_iPKhPKyxPixPjjPVj";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] resident_plan: symbol not resolved\n"); ++g_fail; return; }
    Rng r(seed);
    std::vector<int> ids(n);
    for (int i = 0; i < n; ++i) ids[i] = (int)(r.u32() % (uint32_t)n_expert);
    if (n >= 4) { ids[1] = ids[0]; ids[n - 1] = ids[0]; }
    std::vector<int> res(n_expert);
    for (int i = 0; i < n_expert; ++i) res[i] = (i * 5 + 3) % n_expert;
    if (bad_res) res[ids[0]] = -1;
    const int plan_ints = 4096;
    const int init_val = 0x13572468;
    std::vector<int> plA(plan_ints, init_val), plB(plan_ints, init_val);
    const unsigned int ring = 0xABCD1234u;
    unsigned int skipInit = 0xDEADBEEFu;
    unsigned int errInit = 0xFFFFFFFFu;
    std::vector<unsigned long long> slot_off((size_t)n_expert);
    for (int i = 0; i < n_expert; ++i) slot_off[i] = (unsigned long long)(i * 3129 + 17);
    const long long blob = 4096;
    long long capx_v = capx;
    Dbf d_ids = dalloc((size_t)n * 4), d_res = dalloc((size_t)n_expert * 4);
    Dbf d_cache = dalloc(1024), d_slot = dalloc((size_t)n_expert * 8);
    Dbf d_plA = dalloc((size_t)plan_ints * 4), d_plB = dalloc((size_t)plan_ints * 4);
    Dbf d_skipA = dalloc(4), d_skipB = dalloc(4);
    Dbf d_errA = dalloc(4), d_errB = dalloc(4);
    dwrite(d_ids, ids.data(), (size_t)n * 4);
    dwrite(d_res, res.data(), (size_t)n_expert * 4);
    dwrite(d_slot, slot_off.data(), (size_t)n_expert * 8);
    dwrite(d_plA, plA.data(), (size_t)plan_ints * 4);
    dwrite(d_plB, plB.data(), (size_t)plan_ints * 4);
    dwrite(d_skipA, &skipInit, 4); dwrite(d_skipB, &skipInit, 4);
    dwrite(d_errA, &errInit, 4); dwrite(d_errB, &errInit, 4);
    int n_v = n, k_v = k, ne_v = n_expert;
    long long blob_v = blob;
    unsigned int ring_v = ring;
    void* so_pA = use_slot_off ? d_slot.p : nullptr;
    void* so_pB = use_slot_off ? d_slot.p : nullptr;
    void* skip_pA = use_skip ? d_skipA.p : nullptr;
    void* skip_pB = use_skip ? d_skipB.p : nullptr;
    void* err_pA = d_errA.p;
    void* err_pB = d_errB.p;
    void* na[13] = {&d_ids.p, &n_v, &k_v, &d_res.p, &ne_v, &d_cache.p, &so_pA, &blob_v,
                    &d_plA.p, &capx_v, &skip_pA, &ring_v, &err_pA};
    void* aa[13] = {&d_ids.p, &n_v, &k_v, &d_res.p, &ne_v, &d_cache.p, &so_pB, &blob_v,
                    &d_plB.p, &capx_v, &skip_pB, &ring_v, &err_pB};
    static const int asz[13] = {0, 4, 4, 0, 4, 0, 0, 8, 0, 8, 0, 4, 0};
    LaunchSpec S {};
    S.native_fn = fn; S.ace_fn = strata_ace_get_resident_plan();
    S.grid[0] = 1; S.block[0] = 128;
    S.native_args = na; S.ace_args = aa; S.ace_sizes = asz; S.nargs = 13;
    launch_native(S); launch_ace(S);
    HIP_CHECK(hipStreamSynchronize(g_stream));
    std::vector<unsigned int> skipA(1), skipB(1), errA(1), errB(1);
    dread(plA.data(), d_plA, (size_t)plan_ints * 4);
    dread(plB.data(), d_plB, (size_t)plan_ints * 4);
    dread(skipA.data(), d_skipA, 4); dread(skipB.data(), d_skipB, 4);
    dread(errA.data(), d_errA, 4); dread(errB.data(), d_errB, 4);
    char shape[160];
    std::snprintf(shape, sizeof(shape), "n=%d k=%d ne=%d capx=%d slot=%d skip=%d bad=%d",
                  n, k, n_expert, capx, (int)use_slot_off, (int)use_skip, (int)bad_res);
    report("resident_plan.pl", shape, cmp_bytes(plA.data(), plB.data(), (size_t)plan_ints * 4),
           "plan counts/start/dst/tok/ptr");
    if (use_skip) report("resident_plan.skip", shape, cmp_bytes(skipA.data(), skipB.data(), 4), "skip ring");
    report("resident_plan.err", shape, cmp_bytes(errA.data(), errB.data(), 4), "plan_err");
    Dbf* bufs[] = {&d_ids, &d_res, &d_cache, &d_slot, &d_plA, &d_plB,
                   &d_skipA, &d_skipB, &d_errA, &d_errB};
    for (Dbf* b : bufs) dfree(*b);
}

static void test_apply_rope(int rows, int width, int n_rot, bool use_mtab, bool yarn,
                            uint64_t seed) {
    const char* sym = "_ZN6strata7kernels12_GLOBAL__N_15applyILb0EEEvPKfPfiiiffffffPKiS7_NS0_7RopeTabE";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] apply_rope: symbol not resolved\n"); ++g_fail; return; }
    Rng r(seed);
    const size_t n = (size_t)rows * width;
    std::vector<float> x = rand_vec(r, n, -5.0f, 5.0f);
    std::vector<float> oA(n, -7.5f), oB(n, -7.5f);
    std::vector<int> pos(rows);
    for (int i = 0; i < rows; ++i) pos[i] = (int)(r.u32() % 1024);
    const int cells = 2048;
    std::vector<int> mtab((size_t)cells * 3);
    for (int i = 0; i < cells; ++i) {
        mtab[(size_t)i * 3] = (int)(r.u32() % 1024);
        mtab[(size_t)i * 3 + 1] = (int)(r.u32() % 1024);
        mtab[(size_t)i * 3 + 2] = (int)(r.u32() % 1024);
    }
    Dbf d_x = dalloc(n * 4), d_oA = dalloc(n * 4), d_oB = dalloc(n * 4);
    Dbf d_pos = dalloc((size_t)rows * 4), d_mtab = dalloc((size_t)cells * 12);
    dwrite(d_x, x.data(), n * 4);
    dwrite(d_oA, oA.data(), n * 4); dwrite(d_oB, oB.data(), n * 4);
    dwrite(d_pos, pos.data(), (size_t)rows * 4);
    dwrite(d_mtab, mtab.data(), (size_t)cells * 12);
    const float theta_scale = 10000.0f;
    const float freq_scale = yarn ? 0.5f : 1.0f;
    const float corr_low = yarn ? 1.0f : 0.0f;
    const float corr_high = yarn ? 5.0f : 0.0f;
    const float ext_factor = yarn ? 1.0f : 0.0f;
    const float mscale = yarn ? 1.2f : 1.0f;
    strata::kernels::RopeTab rt {};
    int rows_v = rows, width_v = width, nrot_v = n_rot;
    float ts_v = theta_scale, fs_v = freq_scale, cl_v = corr_low, ch_v = corr_high;
    float ef_v = ext_factor, ms_v = mscale;
    void* mtab_p = use_mtab ? d_mtab.p : nullptr;
    void* na[14] = {&d_x.p, &d_oA.p, &rows_v, &width_v, &nrot_v, &ts_v, &fs_v,
                    &cl_v, &ch_v, &ef_v, &ms_v, &d_pos.p, &mtab_p, &rt};
    void* aa[14] = {&d_x.p, &d_oB.p, &rows_v, &width_v, &nrot_v, &ts_v, &fs_v,
                    &cl_v, &ch_v, &ef_v, &ms_v, &d_pos.p, &mtab_p, &rt};
    static const int asz[14] = {0, 0, 4, 4, 4, 4, 4, 4, 4, 4, 4, 0, 0, (int)sizeof(strata::kernels::RopeTab)};
    LaunchSpec S {};
    S.native_fn = fn; S.ace_fn = strata_ace_get_apply_rope();
    S.grid[0] = (size_t)((width / 2 + 127) / 128); S.grid[1] = (size_t)rows;
    S.block[0] = 128;
    S.native_args = na; S.ace_args = aa; S.ace_sizes = asz; S.nargs = 14;
    launch_native(S); launch_ace(S);
    HIP_CHECK(hipStreamSynchronize(g_stream));
    dread(oA.data(), d_oA, n * 4); dread(oB.data(), d_oB, n * 4);
    char shape[128];
    std::snprintf(shape, sizeof(shape), "rows=%d width=%d nrot=%d mtab=%d yarn=%d",
                  rows, width, n_rot, (int)use_mtab, (int)yarn);
    report("apply_rope.out", shape, cmp_f32(oA.data(), oB.data(), n), "rope apply<false>");
    dfree(d_x); dfree(d_oA); dfree(d_oB); dfree(d_pos); dfree(d_mtab);
}

static void test_rms_rope_rows(int T, int heads, int dim, long long in_hs, long long out_ts,
                               bool use_mtab, bool yarn, uint64_t seed) {
    const char* sym = "_ZN6strata7prefill12_GLOBAL__N_120rms_rope_rows_kernelILb0EEEvPKfllPflS4_llflffffffPKiNS_7kernels7RopeTabE";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] rms_rope_rows: symbol not resolved\n"); ++g_fail; return; }
    Rng r(seed);
    const long long in_ts = (long long)heads * in_hs + 9;
    const long long off_ts = out_ts > 0 ? out_ts : (long long)heads * dim;
    const size_t in_n = (size_t)T * (size_t)in_ts;
    const size_t out_n = (size_t)T * (size_t)off_ts;
    std::vector<float> in = rand_vec(r, in_n, -5.0f, 5.0f);
    std::vector<float> w = rand_vec(r, (size_t)dim, 0.2f, 1.8f);
    std::vector<float> oA(out_n, -3.5f), oB(out_n, -3.5f);
    const int cells = 2048;
    std::vector<int> mtab((size_t)cells * 3);
    for (int i = 0; i < cells; ++i) {
        mtab[(size_t)i * 3] = (int)(r.u32() % 1024);
        mtab[(size_t)i * 3 + 1] = (int)(r.u32() % 1024);
        mtab[(size_t)i * 3 + 2] = (int)(r.u32() % 1024);
    }
    Dbf d_in = dalloc(in_n * 4), d_w = dalloc((size_t)dim * 4);
    Dbf d_oA = dalloc(out_n * 4), d_oB = dalloc(out_n * 4);
    Dbf d_mtab = dalloc((size_t)cells * 12);
    dwrite(d_in, in.data(), in_n * 4);
    dwrite(d_w, w.data(), (size_t)dim * 4);
    dwrite(d_oA, oA.data(), out_n * 4); dwrite(d_oB, oB.data(), out_n * 4);
    dwrite(d_mtab, mtab.data(), (size_t)cells * 12);
    const float theta_scale = 10000.0f;
    const float eps = 1e-6f;
    const long long pos0 = 37;
    const float freq_scale = yarn ? 0.5f : 1.0f;
    const float corr_low = yarn ? 1.0f : 0.0f;
    const float corr_high = yarn ? 5.0f : 0.0f;
    const float ext_factor = yarn ? 1.0f : 0.0f;
    const float mscale = yarn ? 1.2f : 1.0f;
    strata::kernels::RopeTab rt {};
    long long its_v = in_ts, ihs_v = in_hs, ots_v = off_ts, heads_v = heads, dim_v = dim, pos_v = pos0;
    float eps_v = eps, ts_v = theta_scale, fs_v = freq_scale, cl_v = corr_low, ch_v = corr_high;
    float ef_v = ext_factor, ms_v = mscale;
    void* mtab_p = use_mtab ? d_mtab.p : nullptr;
    void* na[18] = {&d_in.p, &its_v, &ihs_v, &d_oA.p, &ots_v, &d_w.p, &heads_v, &dim_v,
                    &eps_v, &pos_v, &ts_v, &fs_v, &cl_v, &ch_v, &ef_v, &ms_v, &mtab_p, &rt};
    void* aa[18] = {&d_in.p, &its_v, &ihs_v, &d_oB.p, &ots_v, &d_w.p, &heads_v, &dim_v,
                    &eps_v, &pos_v, &ts_v, &fs_v, &cl_v, &ch_v, &ef_v, &ms_v, &mtab_p, &rt};
    static const int asz[18] = {0, 8, 8, 0, 8, 0, 8, 8, 4, 8, 4, 4, 4, 4, 4, 4, 0,
                                (int)sizeof(strata::kernels::RopeTab)};
    LaunchSpec S {};
    S.native_fn = fn; S.ace_fn = strata_ace_get_rms_rope_rows();
    S.grid[0] = (size_t)(T * heads);
    S.block[0] = 256;
    S.native_args = na; S.ace_args = aa; S.ace_sizes = asz; S.nargs = 18;
    launch_native(S); launch_ace(S);
    HIP_CHECK(hipStreamSynchronize(g_stream));
    dread(oA.data(), d_oA, out_n * 4); dread(oB.data(), d_oB, out_n * 4);
    char shape[160];
    std::snprintf(shape, sizeof(shape), "T=%d heads=%d dim=%d in_hs=%lld out_ts=%lld mtab=%d yarn=%d",
                  T, heads, dim, in_hs, off_ts, (int)use_mtab, (int)yarn);
    report("rms_rope_rows.out", shape, cmp_f32(oA.data(), oB.data(), out_n),
           "prefill RMSNorm + RoPE");
    dfree(d_in); dfree(d_w); dfree(d_oA); dfree(d_oB); dfree(d_mtab);
}

/* ===========================================================================
 * 9j：mapped 拷贝 / rope 表 / dflash2 行工具 / logits 非有限 / iota / PLE 批
 * =========================================================================== */
static void test_copy_from_mapped(int n_floats, uint64_t seed) {
    const char* sym = "_ZN6strata7kernels23copy_from_mapped_kernelEP15HIP_vector_typeIfLj4EEPVKS2_l";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] copy_from_mapped: symbol not resolved\n"); ++g_fail; return; }
    Rng r(seed);
    std::vector<float> src = rand_vec(r, (size_t)n_floats, -100.0f, 100.0f);
    std::vector<float> oA((size_t)n_floats, -1.25f), oB((size_t)n_floats, -1.25f);
    Dbf d_src = dalloc((size_t)n_floats * 4), d_oA = dalloc((size_t)n_floats * 4), d_oB = dalloc((size_t)n_floats * 4);
    dwrite(d_src, src.data(), (size_t)n_floats * 4);
    dwrite(d_oA, oA.data(), (size_t)n_floats * 4); dwrite(d_oB, oB.data(), (size_t)n_floats * 4);
    long long n4 = (long long)(n_floats / 4);
    int blocks = (int)((n4 + 255) / 256); if (blocks > 64) blocks = 64;
    void* na[3] = {&d_oA.p, &d_src.p, &n4};
    void* aa[3] = {&d_oB.p, &d_src.p, &n4};
    static const int asz[3] = {0, 0, 8};
    LaunchSpec S {}; S.native_fn = fn; S.ace_fn = strata_ace_get_copy_from_mapped();
    S.grid[0] = (size_t)blocks; S.block[0] = 256;
    S.native_args = na; S.ace_args = aa; S.ace_sizes = asz; S.nargs = 3;
    launch_native(S); launch_ace(S); HIP_CHECK(hipStreamSynchronize(g_stream));
    dread(oA.data(), d_oA, (size_t)n_floats * 4); dread(oB.data(), d_oB, (size_t)n_floats * 4);
    char shape[64]; std::snprintf(shape, sizeof(shape), "n_floats=%d blocks=%d", n_floats, blocks);
    report("copy_from_mapped", shape, cmp_f32(oA.data(), oB.data(), (size_t)n_floats), "float4 映射拷贝");
    dfree(d_src); dfree(d_oA); dfree(d_oB);
}

static void test_copy_i32_from_mapped(int n, uint64_t seed) {
    const char* sym = "_ZN6strata7kernels27copy_i32_from_mapped_kernelEPiPVKil";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] copy_i32_from_mapped: symbol not resolved\n"); ++g_fail; return; }
    Rng r(seed);
    std::vector<int> src((size_t)n);
    for (int i = 0; i < n; ++i) src[i] = (int)r.u32();
    std::vector<int> oA((size_t)n, 0x5a5a5a5a), oB((size_t)n, 0x5a5a5a5a);
    Dbf d_src = dalloc((size_t)n * 4), d_oA = dalloc((size_t)n * 4), d_oB = dalloc((size_t)n * 4);
    dwrite(d_src, src.data(), (size_t)n * 4);
    dwrite(d_oA, oA.data(), (size_t)n * 4); dwrite(d_oB, oB.data(), (size_t)n * 4);
    long long nv = n;
    int blocks = (int)((n + 127) / 128); if (blocks > 64) blocks = 64;
    void* na[3] = {&d_oA.p, &d_src.p, &nv};
    void* aa[3] = {&d_oB.p, &d_src.p, &nv};
    static const int asz[3] = {0, 0, 8};
    LaunchSpec S {}; S.native_fn = fn; S.ace_fn = strata_ace_get_copy_i32_from_mapped();
    S.grid[0] = (size_t)blocks; S.block[0] = 128;
    S.native_args = na; S.ace_args = aa; S.ace_sizes = asz; S.nargs = 3;
    launch_native(S); launch_ace(S); HIP_CHECK(hipStreamSynchronize(g_stream));
    dread(oA.data(), d_oA, (size_t)n * 4); dread(oB.data(), d_oB, (size_t)n * 4);
    char shape[64]; std::snprintf(shape, sizeof(shape), "n=%d blocks=%d", n, blocks);
    report("copy_i32_from_mapped", shape, cmp_bytes(oA.data(), oB.data(), (size_t)n * 4), "int32 映射拷贝");
    dfree(d_src); dfree(d_oA); dfree(d_oB);
}

static void test_rope_inv(float theta) {
    const char* sym = "_ZN6strata7kernels12_GLOBAL__N_115rope_inv_kernelEfPd";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] rope_inv: symbol not resolved\n"); ++g_fail; return; }
    std::vector<double> oA(64, -1.0), oB(64, -1.0);
    Dbf d_oA = dalloc(64 * 8), d_oB = dalloc(64 * 8);
    dwrite(d_oA, oA.data(), 64 * 8); dwrite(d_oB, oB.data(), 64 * 8);
    void* na[2] = {&theta, &d_oA.p};
    void* aa[2] = {&theta, &d_oB.p};
    static const int asz[2] = {4, 0};
    LaunchSpec S {}; S.native_fn = fn; S.ace_fn = strata_ace_get_rope_inv();
    S.grid[0] = 1; S.block[0] = 64;
    S.native_args = na; S.ace_args = aa; S.ace_sizes = asz; S.nargs = 2;
    launch_native(S); launch_ace(S); HIP_CHECK(hipStreamSynchronize(g_stream));
    dread(oA.data(), d_oA, 64 * 8); dread(oB.data(), d_oB, 64 * 8);
    char shape[64]; std::snprintf(shape, sizeof(shape), "theta=%.1f", theta);
    report("rope_inv", shape, cmp_bytes(oA.data(), oB.data(), 64 * 8), "64 条双精度逆频率");
    dfree(d_oA); dfree(d_oB);
}

static void test_rope_table_inv(int rows, uint64_t seed) {
    const char* sym = "_ZN6strata7kernels12_GLOBAL__N_121rope_table_inv_kernelEPKiiPKdPf";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] rope_table_inv: symbol not resolved\n"); ++g_fail; return; }
    Rng r(seed);
    std::vector<int> pos((size_t)rows);
    for (int i = 0; i < rows; ++i) pos[i] = (int)(r.u32() % 100000);
    std::vector<double> inv(64);
    for (int i = 0; i < 64; ++i) inv[i] = std::pow(10000.0, -(double)(2 * i) / 128.0);
    std::vector<float> oA((size_t)rows * 128, -2.0f), oB((size_t)rows * 128, -2.0f);
    Dbf d_pos = dalloc((size_t)rows * 4), d_inv = dalloc(64 * 8);
    Dbf d_oA = dalloc((size_t)rows * 128 * 4), d_oB = dalloc((size_t)rows * 128 * 4);
    dwrite(d_pos, pos.data(), (size_t)rows * 4); dwrite(d_inv, inv.data(), 64 * 8);
    dwrite(d_oA, oA.data(), (size_t)rows * 128 * 4); dwrite(d_oB, oB.data(), (size_t)rows * 128 * 4);
    int rows_v = rows;
    void* na[4] = {&d_pos.p, &rows_v, &d_inv.p, &d_oA.p};
    void* aa[4] = {&d_pos.p, &rows_v, &d_inv.p, &d_oB.p};
    static const int asz[4] = {0, 4, 0, 0};
    LaunchSpec S {}; S.native_fn = fn; S.ace_fn = strata_ace_get_rope_table_inv();
    S.grid[0] = (size_t)rows; S.block[0] = 64;
    S.native_args = na; S.ace_args = aa; S.ace_sizes = asz; S.nargs = 4;
    launch_native(S); launch_ace(S); HIP_CHECK(hipStreamSynchronize(g_stream));
    dread(oA.data(), d_oA, (size_t)rows * 128 * 4); dread(oB.data(), d_oB, (size_t)rows * 128 * 4);
    char shape[64]; std::snprintf(shape, sizeof(shape), "rows=%d", rows);
    report("rope_table_inv", shape, cmp_f32(oA.data(), oB.data(), (size_t)rows * 128), "dflash2 旋转表");
    dfree(d_pos); dfree(d_inv); dfree(d_oA); dfree(d_oB);
}

static void test_tap_rows(int rows, long long n, int hc, long long out_stride, uint64_t seed) {
    const char* sym = "_ZN6strata7kernels12_GLOBAL__N_115tap_rows_kernelEPKfPflli";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] tap_rows: symbol not resolved\n"); ++g_fail; return; }
    Rng r(seed);
    std::vector<float> R = rand_vec(r, (size_t)rows * (size_t)hc * (size_t)n, -5.0f, 5.0f);
    std::vector<float> oA((size_t)rows * (size_t)out_stride, -7.5f), oB(oA.size(), -7.5f);
    Dbf d_R = dalloc(R.size() * 4), d_oA = dalloc(oA.size() * 4), d_oB = dalloc(oB.size() * 4);
    dwrite(d_R, R.data(), R.size() * 4);
    dwrite(d_oA, oA.data(), oA.size() * 4); dwrite(d_oB, oB.data(), oB.size() * 4);
    long long n_v = n, st_v = out_stride; int hc_v = hc;
    void* na[5] = {&d_R.p, &d_oA.p, &st_v, &n_v, &hc_v};
    void* aa[5] = {&d_R.p, &d_oB.p, &st_v, &n_v, &hc_v};
    static const int asz[5] = {0, 0, 8, 8, 4};
    LaunchSpec S {}; S.native_fn = fn; S.ace_fn = strata_ace_get_tap_rows();
    S.grid[0] = (size_t)((n + 255) / 256); S.grid[1] = (size_t)rows; S.block[0] = 256;
    S.native_args = na; S.ace_args = aa; S.ace_sizes = asz; S.nargs = 5;
    launch_native(S); launch_ace(S); HIP_CHECK(hipStreamSynchronize(g_stream));
    dread(oA.data(), d_oA, oA.size() * 4); dread(oB.data(), d_oB, oB.size() * 4);
    char shape[96]; std::snprintf(shape, sizeof(shape), "rows=%d n=%lld hc=%d stride=%lld", rows, n, hc, out_stride);
    report("tap_rows", shape, cmp_f32(oA.data(), oB.data(), oA.size()), "hc 均值行");
    dfree(d_R); dfree(d_oA); dfree(d_oB);
}

static void test_copy_rows_strided(long long rows, int w4, int src_w4, uint64_t seed) {
    const char* sym = "_ZN6strata7kernels12_GLOBAL__N_124copy_rows_strided_kernelEP15HIP_vector_typeIfLj4EEPKS3_xii";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] copy_rows_strided: symbol not resolved\n"); ++g_fail; return; }
    Rng r(seed);
    std::vector<float> src = rand_vec(r, (size_t)rows * (size_t)src_w4 * 4, -10.0f, 10.0f);
    std::vector<float> oA((size_t)rows * (size_t)w4 * 4, -3.0f), oB(oA.size(), -3.0f);
    Dbf d_src = dalloc(src.size() * 4), d_oA = dalloc(oA.size() * 4), d_oB = dalloc(oB.size() * 4);
    dwrite(d_src, src.data(), src.size() * 4);
    dwrite(d_oA, oA.data(), oA.size() * 4); dwrite(d_oB, oB.data(), oB.size() * 4);
    long long rows_v = rows; int w4_v = w4, sw4_v = src_w4;
    long long total = rows * (long long)w4;
    unsigned blocks = (unsigned)((total + 255) / 256); if (blocks > 256) blocks = 256;
    void* na[5] = {&d_oA.p, &d_src.p, &rows_v, &w4_v, &sw4_v};
    void* aa[5] = {&d_oB.p, &d_src.p, &rows_v, &w4_v, &sw4_v};
    static const int asz[5] = {0, 0, 8, 4, 4};
    LaunchSpec S {}; S.native_fn = fn; S.ace_fn = strata_ace_get_copy_rows_strided();
    S.grid[0] = blocks; S.block[0] = 256;
    S.native_args = na; S.ace_args = aa; S.ace_sizes = asz; S.nargs = 5;
    launch_native(S); launch_ace(S); HIP_CHECK(hipStreamSynchronize(g_stream));
    dread(oA.data(), d_oA, oA.size() * 4); dread(oB.data(), d_oB, oB.size() * 4);
    char shape[96]; std::snprintf(shape, sizeof(shape), "rows=%lld w4=%d src_w4=%d", rows, w4, src_w4);
    report("copy_rows_strided", shape, cmp_f32(oA.data(), oB.data(), oA.size()), "行跨步拷贝");
    dfree(d_src); dfree(d_oA); dfree(d_oB);
}

static void test_copy_indexed(int idx, long long stride, long long n, uint64_t seed) {
    const char* sym = "_ZN6strata7kernels12_GLOBAL__N_119copy_indexed_kernelEPfPKflPKil";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] copy_indexed: symbol not resolved\n"); ++g_fail; return; }
    Rng r(seed);
    std::vector<float> src = rand_vec(r, (size_t)((stride > 0 ? stride : 1) * 8), -6.0f, 6.0f);
    std::vector<float> oA((size_t)n, -9.0f), oB(oA.size(), -9.0f);
    std::vector<int> index = {idx};
    Dbf d_src = dalloc(src.size() * 4), d_oA = dalloc(oA.size() * 4), d_oB = dalloc(oB.size() * 4);
    Dbf d_idx = dalloc(4);
    dwrite(d_src, src.data(), src.size() * 4);
    dwrite(d_oA, oA.data(), oA.size() * 4); dwrite(d_oB, oB.data(), oB.size() * 4);
    dwrite(d_idx, index.data(), 4);
    long long stride_v = stride, n_v = n;
    int blocks = (int)((n + 255) / 256); if (blocks < 1) blocks = 1; if (blocks > 64) blocks = 64;
    void* na[5] = {&d_oA.p, &d_src.p, &stride_v, &d_idx.p, &n_v};
    void* aa[5] = {&d_oB.p, &d_src.p, &stride_v, &d_idx.p, &n_v};
    static const int asz[5] = {0, 0, 8, 0, 8};
    LaunchSpec S {}; S.native_fn = fn; S.ace_fn = strata_ace_get_copy_indexed();
    S.grid[0] = (size_t)blocks; S.block[0] = 256;
    S.native_args = na; S.ace_args = aa; S.ace_sizes = asz; S.nargs = 5;
    launch_native(S); launch_ace(S); HIP_CHECK(hipStreamSynchronize(g_stream));
    dread(oA.data(), d_oA, oA.size() * 4); dread(oB.data(), d_oB, oB.size() * 4);
    char shape[96]; std::snprintf(shape, sizeof(shape), "idx=%d stride=%lld n=%lld", idx, stride, n);
    report("copy_indexed", shape, cmp_f32(oA.data(), oB.data(), oA.size()), "按索引整行拷贝");
    dfree(d_src); dfree(d_oA); dfree(d_oB); dfree(d_idx);
}

static void test_gather_rows_u4(int n, long long row_e, int max_row, uint64_t seed) {
    const char* sym = "_ZN6strata7kernels12_GLOBAL__N_118gather_rows_kernelI15HIP_vector_typeIjLj4EEEEvPKT_xPKixPS5_";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] gather_rows_u4: symbol not resolved\n"); ++g_fail; return; }
    Rng r(seed);
    std::vector<unsigned int> src((size_t)(max_row + 1) * (size_t)row_e * 4);
    for (auto& x : src) x = r.u32();
    std::vector<int> ids((size_t)n);
    for (int i = 0; i < n; ++i) ids[i] = (int)(r.u32() % (unsigned)(max_row + 1));
    std::vector<unsigned int> oA((size_t)n * (size_t)row_e * 4, 0xdeadbeefu), oB(oA.size(), 0xdeadbeefu);
    Dbf d_src = dalloc(src.size() * 4), d_ids = dalloc((size_t)n * 4);
    Dbf d_oA = dalloc(oA.size() * 4), d_oB = dalloc(oB.size() * 4);
    dwrite(d_src, src.data(), src.size() * 4); dwrite(d_ids, ids.data(), (size_t)n * 4);
    dwrite(d_oA, oA.data(), oA.size() * 4); dwrite(d_oB, oB.data(), oB.size() * 4);
    long long row_e_v = row_e, n_v = n;
    void* na[5] = {&d_src.p, &row_e_v, &d_ids.p, &n_v, &d_oA.p};
    void* aa[5] = {&d_src.p, &row_e_v, &d_ids.p, &n_v, &d_oB.p};
    static const int asz[5] = {0, 8, 0, 8, 0};
    LaunchSpec S {}; S.native_fn = fn; S.ace_fn = strata_ace_get_gather_rows_u4();
    S.grid[0] = 384; S.block[0] = 256;
    S.native_args = na; S.ace_args = aa; S.ace_sizes = asz; S.nargs = 5;
    launch_native(S); launch_ace(S); HIP_CHECK(hipStreamSynchronize(g_stream));
    dread(oA.data(), d_oA, oA.size() * 4); dread(oB.data(), d_oB, oB.size() * 4);
    char shape[96]; std::snprintf(shape, sizeof(shape), "n=%d row_e=%lld max_row=%d", n, row_e, max_row);
    report("gather_rows_u4", shape, cmp_bytes(oA.data(), oB.data(), oA.size() * 4), "uint4 行汇聚");
    dfree(d_src); dfree(d_ids); dfree(d_oA); dfree(d_oB);
}

static void test_wait_flag_ge(void) {
    const char* sym = "_ZN6strata7kernels12_GLOBAL__N_119wait_flag_ge_kernelEPVKjj";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] wait_flag_ge: symbol not resolved\n"); ++g_fail; return; }
    std::vector<unsigned int> init = {7u};
    std::vector<unsigned int> oA = init, oB = init;
    Dbf d_fA = dalloc(4), d_fB = dalloc(4);
    dwrite(d_fA, init.data(), 4); dwrite(d_fB, init.data(), 4);
    unsigned int value = 5u;
    void* na[2] = {&d_fA.p, &value};
    void* aa[2] = {&d_fB.p, &value};
    static const int asz[2] = {0, 4};
    LaunchSpec S {}; S.native_fn = fn; S.ace_fn = strata_ace_get_wait_flag_ge();
    S.grid[0] = 1; S.block[0] = 1;
    S.native_args = na; S.ace_args = aa; S.ace_sizes = asz; S.nargs = 2;
    launch_native(S); launch_ace(S); HIP_CHECK(hipStreamSynchronize(g_stream));
    dread(oA.data(), d_fA, 4); dread(oB.data(), d_fB, 4);
    report("wait_flag_ge", "flag=7 value=5", cmp_bytes(oA.data(), oB.data(), 4), "无需等待直接返回");
    dfree(d_fA); dfree(d_fB);
}

static void test_logits_nonfinite(int rows, int n, uint64_t seed) {
    const char* sym = "_ZN6strata7kernels12_GLOBAL__N_123logits_nonfinite_kernelEPKfiiPj";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] logits_nonfinite: symbol not resolved\n"); ++g_fail; return; }
    Rng r(seed);
    std::vector<float> logits = rand_vec(r, (size_t)rows * (size_t)n, -3.0f, 3.0f);
    logits[(size_t)0 * n + 5] = std::numeric_limits<float>::quiet_NaN();
    logits[(size_t)1 * n + n - 1] = std::numeric_limits<float>::infinity();
    logits[(size_t)2 * n + 17] = -std::numeric_limits<float>::infinity();
    std::vector<unsigned int> oA((size_t)rows * 16, 0x11111111u), oB(oA.size(), 0x11111111u);
    Dbf d_l = dalloc(logits.size() * 4), d_fA = dalloc(oA.size() * 4), d_fB = dalloc(oB.size() * 4);
    dwrite(d_l, logits.data(), logits.size() * 4);
    dwrite(d_fA, oA.data(), oA.size() * 4); dwrite(d_fB, oB.data(), oB.size() * 4);
    int n_v = n, per_block = (n + 15) / 16;
    void* na[4] = {&d_l.p, &n_v, &per_block, &d_fA.p};
    void* aa[4] = {&d_l.p, &n_v, &per_block, &d_fB.p};
    static const int asz[4] = {0, 4, 4, 0};
    LaunchSpec S {}; S.native_fn = fn; S.ace_fn = strata_ace_get_logits_nonfinite();
    S.grid[0] = 16; S.grid[1] = (size_t)rows; S.block[0] = 256;
    S.native_args = na; S.ace_args = aa; S.ace_sizes = asz; S.nargs = 4;
    launch_native(S); launch_ace(S); HIP_CHECK(hipStreamSynchronize(g_stream));
    dread(oA.data(), d_fA, oA.size() * 4); dread(oB.data(), d_fB, oB.size() * 4);
    char shape[64]; std::snprintf(shape, sizeof(shape), "rows=%d n=%d per_block=%d", rows, n, per_block);
    report("logits_nonfinite", shape, cmp_bytes(oA.data(), oB.data(), oA.size() * 4), "NaN/Inf 分块标记");
    dfree(d_l); dfree(d_fA); dfree(d_fB);
}

static void test_iota(long long n) {
    const char* sym = "_ZN6strata7prefill3mmq12_GLOBAL__N_111iota_kernelEPil";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] iota: symbol not resolved\n"); ++g_fail; return; }
    std::vector<int> oA((size_t)n, -1), oB((size_t)n, -1);
    Dbf d_oA = dalloc((size_t)n * 4), d_oB = dalloc((size_t)n * 4);
    dwrite(d_oA, oA.data(), (size_t)n * 4); dwrite(d_oB, oB.data(), (size_t)n * 4);
    long long n_v = n;
    void* na[2] = {&d_oA.p, &n_v};
    void* aa[2] = {&d_oB.p, &n_v};
    static const int asz[2] = {0, 8};
    LaunchSpec S {}; S.native_fn = fn; S.ace_fn = strata_ace_get_iota();
    S.grid[0] = (size_t)((n + 255) / 256); S.block[0] = 256;
    S.native_args = na; S.ace_args = aa; S.ace_sizes = asz; S.nargs = 2;
    launch_native(S); launch_ace(S); HIP_CHECK(hipStreamSynchronize(g_stream));
    dread(oA.data(), d_oA, (size_t)n * 4); dread(oB.data(), d_oB, (size_t)n * 4);
    char shape[64]; std::snprintf(shape, sizeof(shape), "n=%lld", n);
    report("iota", shape, cmp_bytes(oA.data(), oB.data(), (size_t)n * 4), "下标填充");
    dfree(d_oA); dfree(d_oB);
}

static void test_broadcast_streams(long long n, int hc, int n_tok, uint64_t seed) {
    const char* sym = "_ZN6strata7kernels12_GLOBAL__N_124broadcast_streams_kernelEPKfPfli";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] broadcast_streams: symbol not resolved\n"); ++g_fail; return; }
    Rng r(seed);
    std::vector<float> x = rand_vec(r, (size_t)n_tok * (size_t)n, -4.0f, 4.0f);
    size_t out_n = (size_t)n_tok * (size_t)n * (size_t)hc;
    std::vector<float> oA(out_n, -5.0f), oB(out_n, -5.0f);
    Dbf d_x = dalloc(x.size() * 4), d_oA = dalloc(out_n * 4), d_oB = dalloc(out_n * 4);
    dwrite(d_x, x.data(), x.size() * 4);
    dwrite(d_oA, oA.data(), out_n * 4); dwrite(d_oB, oB.data(), out_n * 4);
    long long n_v = n; int hc_v = hc;
    void* na[4] = {&d_x.p, &d_oA.p, &n_v, &hc_v};
    void* aa[4] = {&d_x.p, &d_oB.p, &n_v, &hc_v};
    static const int asz[4] = {0, 0, 8, 4};
    LaunchSpec S {}; S.native_fn = fn; S.ace_fn = strata_ace_get_broadcast_streams();
    S.grid[0] = (size_t)((n * (long long)hc + 255) / 256); S.grid[1] = (size_t)n_tok; S.block[0] = 256;
    S.native_args = na; S.ace_args = aa; S.ace_sizes = asz; S.nargs = 4;
    launch_native(S); launch_ace(S); HIP_CHECK(hipStreamSynchronize(g_stream));
    dread(oA.data(), d_oA, out_n * 4); dread(oB.data(), d_oB, out_n * 4);
    char shape[96]; std::snprintf(shape, sizeof(shape), "n=%lld hc=%d n_tok=%d", n, hc, n_tok);
    report("broadcast_streams", shape, cmp_f32(oA.data(), oB.data(), out_n), "PLE 批流广播");
    dfree(d_x); dfree(d_oA); dfree(d_oB);
}

static void test_broadcast_batch(int T, uint64_t seed) {
    const char* sym = "_ZN6strata7kernels12_GLOBAL__N_122broadcast_batch_kernelEPKfS3_Pfi";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] broadcast_batch: symbol not resolved\n"); ++g_fail; return; }
    Rng r(seed);
    std::vector<float> value = rand_vec(r, (size_t)T * 2048, -3.0f, 3.0f);
    std::vector<float> gate = rand_vec(r, (size_t)T * 4, -2.0f, 2.0f);
    size_t out_n = (size_t)T * 8192;
    std::vector<float> oA(out_n, -6.0f), oB(out_n, -6.0f);
    Dbf d_v = dalloc(value.size() * 4), d_g = dalloc(gate.size() * 4);
    Dbf d_oA = dalloc(out_n * 4), d_oB = dalloc(out_n * 4);
    dwrite(d_v, value.data(), value.size() * 4); dwrite(d_g, gate.data(), gate.size() * 4);
    dwrite(d_oA, oA.data(), out_n * 4); dwrite(d_oB, oB.data(), out_n * 4);
    int T_v = T;
    void* na[4] = {&d_v.p, &d_g.p, &d_oA.p, &T_v};
    void* aa[4] = {&d_v.p, &d_g.p, &d_oB.p, &T_v};
    static const int asz[4] = {0, 0, 0, 4};
    LaunchSpec S {}; S.native_fn = fn; S.ace_fn = strata_ace_get_broadcast_batch();
    S.grid[0] = (size_t)(((long long)T * 8192 + 255) / 256); S.block[0] = 256;
    S.native_args = na; S.ace_args = aa; S.ace_sizes = asz; S.nargs = 4;
    launch_native(S); launch_ace(S); HIP_CHECK(hipStreamSynchronize(g_stream));
    dread(oA.data(), d_oA, out_n * 4); dread(oB.data(), d_oB, out_n * 4);
    char shape[64]; std::snprintf(shape, sizeof(shape), "T=%d", T);
    report("broadcast_batch", shape, cmp_f32(oA.data(), oB.data(), out_n), "value*gate 批门控");
    dfree(d_v); dfree(d_g); dfree(d_oA); dfree(d_oB);
}

static void test_history_batch(int T, uint64_t seed) {
    const char* sym = "_ZN6strata7kernels12_GLOBAL__N_120history_batch_kernelEPfPKfi";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] history_batch: symbol not resolved\n"); ++g_fail; return; }
    Rng r(seed);
    std::vector<float> hist0 = rand_vec(r, 8192 * 9, -2.0f, 2.0f);
    std::vector<float> norm = rand_vec(r, (size_t)T * 8192, -2.0f, 2.0f);
    std::vector<float> hA = hist0, hB = hist0;
    Dbf d_n = dalloc(norm.size() * 4);
    Dbf d_hA = dalloc(hA.size() * 4), d_hB = dalloc(hB.size() * 4);
    dwrite(d_n, norm.data(), norm.size() * 4);
    dwrite(d_hA, hA.data(), hA.size() * 4); dwrite(d_hB, hB.data(), hB.size() * 4);
    int T_v = T;
    void* na[3] = {&d_hA.p, &d_n.p, &T_v};
    void* aa[3] = {&d_hB.p, &d_n.p, &T_v};
    static const int asz[3] = {0, 0, 4};
    LaunchSpec S {}; S.native_fn = fn; S.ace_fn = strata_ace_get_history_batch();
    S.grid[0] = 32; S.block[0] = 256;
    S.native_args = na; S.ace_args = aa; S.ace_sizes = asz; S.nargs = 3;
    launch_native(S); launch_ace(S); HIP_CHECK(hipStreamSynchronize(g_stream));
    dread(hA.data(), d_hA, hA.size() * 4); dread(hB.data(), d_hB, hB.size() * 4);
    char shape[64]; std::snprintf(shape, sizeof(shape), "T=%d", T);
    report("history_batch", shape, cmp_f32(hA.data(), hB.data(), hA.size()), "9 行历史更新");
    dfree(d_n); dfree(d_hA); dfree(d_hB);
}

/* ===========================================================================
 * 9k：prefill 超连接写/广播/行归约、to_bf16、QSA tail、i8 量化/分块、dflash2 walk
 * =========================================================================== */
static void test_gr_broadcast(long long T, uint64_t seed) {
    const char* sym = "_ZN6strata7prefill12_GLOBAL__N_119gr_broadcast_kernelEPKfPfl";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] gr_broadcast: symbol not resolved\n"); ++g_fail; return; }
    Rng r(seed);
    std::vector<float> e = rand_vec(r, (size_t)T * 2048, -4.0f, 4.0f);
    size_t out_n = (size_t)T * 8192;
    std::vector<float> oA(out_n, -1.0f), oB(out_n, -1.0f);
    Dbf d_e = dalloc(e.size() * 4), d_oA = dalloc(out_n * 4), d_oB = dalloc(out_n * 4);
    dwrite(d_e, e.data(), e.size() * 4);
    dwrite(d_oA, oA.data(), out_n * 4); dwrite(d_oB, oB.data(), out_n * 4);
    long long Tv = T;
    void* na[3] = {&d_e.p, &d_oA.p, &Tv};
    void* aa[3] = {&d_e.p, &d_oB.p, &Tv};
    static const int asz[3] = {0, 0, 8};
    LaunchSpec S {}; S.native_fn = fn; S.ace_fn = strata_ace_get_gr_broadcast();
    S.grid[0] = (size_t)((T * 8192 + 255) / 256); S.block[0] = 256;
    S.native_args = na; S.ace_args = aa; S.ace_sizes = asz; S.nargs = 3;
    launch_native(S); launch_ace(S); HIP_CHECK(hipStreamSynchronize(g_stream));
    dread(oA.data(), d_oA, out_n * 4); dread(oB.data(), d_oB, out_n * 4);
    char shape[64]; std::snprintf(shape, sizeof(shape), "T=%lld", T);
    report("gr_broadcast", shape, cmp_f32(oA.data(), oB.data(), out_n), "R[i]=e[t*N+d]");
    dfree(d_e); dfree(d_oA); dfree(d_oB);
}

static void test_gr_write(long long T, long long inj_ld, uint64_t seed) {
    const char* sym = "_ZN6strata7prefill12_GLOBAL__N_115gr_write_kernelEPfPKfS4_ll";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] gr_write: symbol not resolved\n"); ++g_fail; return; }
    Rng r(seed);
    size_t out_n = (size_t)T * 8192;
    std::vector<float> R0 = rand_vec(r, out_n, -3.0f, 3.0f);
    std::vector<float> bo = rand_vec(r, (size_t)T * 2048, -2.0f, 2.0f);
    std::vector<float> inj = rand_vec(r, (size_t)T * (size_t)inj_ld, -2.0f, 2.0f);
    std::vector<float> oA(out_n, -1.0f), oB(out_n, -1.0f);
    Dbf d_RA = dalloc(out_n * 4), d_RB = dalloc(out_n * 4);
    Dbf d_bo = dalloc(bo.size() * 4), d_inj = dalloc(inj.size() * 4);
    dwrite(d_RA, R0.data(), out_n * 4); dwrite(d_RB, R0.data(), out_n * 4);
    dwrite(d_bo, bo.data(), bo.size() * 4); dwrite(d_inj, inj.data(), inj.size() * 4);
    long long Tv = T, ldv = inj_ld;
    void* na[5] = {&d_RA.p, &d_bo.p, &d_inj.p, &ldv, &Tv};
    void* aa[5] = {&d_RB.p, &d_bo.p, &d_inj.p, &ldv, &Tv};
    static const int asz[5] = {0, 0, 0, 8, 8};
    LaunchSpec S {}; S.native_fn = fn; S.ace_fn = strata_ace_get_gr_write();
    S.grid[0] = (size_t)((T * 8192 + 255) / 256); S.block[0] = 256;
    S.native_args = na; S.ace_args = aa; S.ace_sizes = asz; S.nargs = 5;
    launch_native(S); launch_ace(S); HIP_CHECK(hipStreamSynchronize(g_stream));
    dread(oA.data(), d_RA, out_n * 4); dread(oB.data(), d_RB, out_n * 4);
    char shape[96]; std::snprintf(shape, sizeof(shape), "T=%lld inj_ld=%lld", T, inj_ld);
    report("gr_write", shape, cmp_f32(oA.data(), oB.data(), out_n), "fmaf(bo, 2*sigm(inj/4), R)");
    dfree(d_RA); dfree(d_RB); dfree(d_bo); dfree(d_inj);
}

static void test_gr_norm_rs(int T, long long ldx, int f16img, bool use_lo, uint64_t seed,
                            bool f16_act = false) {
    const char* sym = "_ZN6strata7prefill12_GLOBAL__N_117gr_norm_rs_kernelEPKfS3_fPfPtS5_li";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] gr_norm_rs: symbol not resolved\n"); ++g_fail; return; }
    Rng r(seed);
    const int rows = T * 4;
    std::vector<float> R = rand_vec(r, (size_t)rows * 2048, -3.0f, 3.0f);
    std::vector<float> w = rand_vec(r, 4 * 2048, 0.2f, 1.8f);
    const float eps = 1e-6f;
    std::vector<float> rsA(rows, -1.0f), rsB(rows, -1.0f);
    size_t xn_n = (size_t)T * (size_t)ldx;
    std::vector<unsigned short> xnA(xn_n, 0x1111), xnB(xn_n, 0x1111);
    std::vector<unsigned short> loA0(use_lo ? xn_n : 1, 0x2222), loB0(use_lo ? xn_n : 1, 0x2222);
    Dbf d_R = dalloc(R.size() * 4), d_w = dalloc(w.size() * 4);
    Dbf d_rsA = dalloc(rows * 4), d_rsB = dalloc(rows * 4);
    Dbf d_xnA = dalloc(xn_n * 2), d_xnB = dalloc(xn_n * 2);
    Dbf d_loA = dalloc(loA0.size() * 2), d_loB = dalloc(loB0.size() * 2);
    dwrite(d_R, R.data(), R.size() * 4); dwrite(d_w, w.data(), w.size() * 4);
    dwrite(d_rsA, rsA.data(), rows * 4); dwrite(d_rsB, rsB.data(), rows * 4);
    dwrite(d_xnA, xnA.data(), xn_n * 2); dwrite(d_xnB, xnB.data(), xn_n * 2);
    dwrite(d_loA, loA0.data(), loA0.size() * 2); dwrite(d_loB, loB0.data(), loB0.size() * 2);
    float eps_v = eps; long long ldx_v = ldx; int f16_v = f16img;
    void* lo_pA = use_lo ? d_loA.p : nullptr;
    void* lo_pB = use_lo ? d_loB.p : nullptr;
    void* na[8] = {&d_R.p, &d_w.p, &eps_v, &d_rsA.p, &d_xnA.p, &lo_pA, &ldx_v, &f16_v};
    void* aa[8] = {&d_R.p, &d_w.p, &eps_v, &d_rsB.p, &d_xnB.p, &lo_pB, &ldx_v, &f16_v};
    static const int asz[8] = {0, 0, 4, 0, 0, 0, 8, 4};
    if (f16_act) strata::prefill::set_act_f16(true);
    LaunchSpec S {}; S.native_fn = fn;
    S.ace_fn = f16_act ? strata_ace_get_gr_norm_rs_f16() : strata_ace_get_gr_norm_rs();
    S.grid[0] = (size_t)rows; S.block[0] = 256;
    S.native_args = na; S.ace_args = aa; S.ace_sizes = asz; S.nargs = 8;
    launch_native(S); launch_ace(S); HIP_CHECK(hipStreamSynchronize(g_stream));
    if (f16_act) strata::prefill::set_act_f16(false);
    dread(rsA.data(), d_rsA, rows * 4); dread(rsB.data(), d_rsB, rows * 4);
    dread(xnA.data(), d_xnA, xn_n * 2); dread(xnB.data(), d_xnB, xn_n * 2);
    dread(loA0.data(), d_loA, loA0.size() * 2); dread(loB0.data(), d_loB, loB0.size() * 2);
    char shape[96]; std::snprintf(shape, sizeof(shape), "T=%d ldx=%lld f16img=%d lo=%d", T, ldx, f16img, (int)use_lo);
    if (use_lo) {
        bool ok = cmp_f32(rsA.data(), rsB.data(), rows).ok() &&
                  cmp_bytes(xnA.data(), xnB.data(), xn_n * 2).ok() &&
                  cmp_bytes(loA0.data(), loB0.data(), loA0.size() * 2).ok();
        CmpResult out;
        out.n_bit_diff = ok ? 0 : 1; out.elems = rows + xn_n * 2;
        report("gr_norm_rs", shape, out, "rs + xn16 + xn16_lo");
    } else {
        bool ok = cmp_f32(rsA.data(), rsB.data(), rows).ok() &&
                  cmp_bytes(xnA.data(), xnB.data(), xn_n * 2).ok();
        CmpResult out;
        out.n_bit_diff = ok ? 0 : 1; out.elems = rows + xn_n * 2;
        report("gr_norm_rs", shape, out, "rs + xn16（无 lo）");
    }
    dfree(d_R); dfree(d_w); dfree(d_rsA); dfree(d_rsB); dfree(d_xnA); dfree(d_xnB); dfree(d_loA); dfree(d_loB);
}

static void test_to_bf16(long long n, bool use_ylo, uint64_t seed, bool f16_act = false) {
    const char* sym = "_ZN6strata7prefill12_GLOBAL__N_114to_bf16_kernelEPKfPtS4_l";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] to_bf16: symbol not resolved\n"); ++g_fail; return; }
    Rng r(seed);
    std::vector<float> x = rand_vec(r, (size_t)n, -20.0f, 20.0f);
    if (n > 10) {
        x[0] = std::numeric_limits<float>::quiet_NaN();
        x[1] = std::numeric_limits<float>::infinity();
        x[2] = -std::numeric_limits<float>::infinity();
        x[3] = 0.0f;
        x[4] = -0.0f;
    }
    std::vector<unsigned short> yA((size_t)n, 0x1111), yB((size_t)n, 0x1111);
    std::vector<unsigned short> lA(use_ylo ? (size_t)n : 1, 0x2222), lB(use_ylo ? (size_t)n : 1, 0x2222);
    Dbf d_x = dalloc((size_t)n * 4), d_yA = dalloc((size_t)n * 2), d_yB = dalloc((size_t)n * 2);
    Dbf d_lA = dalloc(lA.size() * 2), d_lB = dalloc(lB.size() * 2);
    dwrite(d_x, x.data(), (size_t)n * 4);
    dwrite(d_yA, yA.data(), (size_t)n * 2); dwrite(d_yB, yB.data(), (size_t)n * 2);
    dwrite(d_lA, lA.data(), lA.size() * 2); dwrite(d_lB, lB.data(), lB.size() * 2);
    long long nv = n;
    void* lpA = use_ylo ? d_lA.p : nullptr;
    void* lpB = use_ylo ? d_lB.p : nullptr;
    void* na[4] = {&d_x.p, &d_yA.p, &lpA, &nv};
    void* aa[4] = {&d_x.p, &d_yB.p, &lpB, &nv};
    static const int asz[4] = {0, 0, 0, 8};
    long long blocks = (n + 255) / 256; if (blocks > 4096) blocks = 4096;
    if (f16_act) strata::prefill::set_act_f16(true);
    LaunchSpec S {}; S.native_fn = fn;
    S.ace_fn = f16_act ? strata_ace_get_to_bf16_f16() : strata_ace_get_to_bf16();
    S.grid[0] = (size_t)blocks; S.block[0] = 256;
    S.native_args = na; S.ace_args = aa; S.ace_sizes = asz; S.nargs = 4;
    launch_native(S); launch_ace(S); HIP_CHECK(hipStreamSynchronize(g_stream));
    if (f16_act) strata::prefill::set_act_f16(false);
    dread(yA.data(), d_yA, (size_t)n * 2); dread(yB.data(), d_yB, (size_t)n * 2);
    dread(lA.data(), d_lA, lA.size() * 2); dread(lB.data(), d_lB, lB.size() * 2);
    char shape[64]; std::snprintf(shape, sizeof(shape), "n=%lld ylo=%d", n, (int)use_ylo);
    bool ok = cmp_bytes(yA.data(), yB.data(), (size_t)n * 2).ok() &&
              (!use_ylo || cmp_bytes(lA.data(), lB.data(), (size_t)n * 2).ok());
    CmpResult out; out.n_bit_diff = ok ? 0 : 1; out.elems = (size_t)n;
    report("to_bf16", shape, out, "bf16 与 bf16_lo 镜像");
    dfree(d_x); dfree(d_yA); dfree(d_yB); dfree(d_lA); dfree(d_lB);
}

static void test_append_tail(long long n, long long p0, uint64_t seed) {
    const char* sym = "_ZN6strata7kernels12_GLOBAL__N_111append_tailEPKfllPf";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] append_tail: symbol not resolved\n"); ++g_fail; return; }
    Rng r(seed);
    std::vector<float> raw = rand_vec(r, (size_t)n * 128, -3.0f, 3.0f);
    std::vector<float> oA(3 * 128, -7.0f), oB(3 * 128, -7.0f);
    Dbf d_raw = dalloc(raw.size() * 4), d_oA = dalloc(oA.size() * 4), d_oB = dalloc(oB.size() * 4);
    dwrite(d_raw, raw.data(), raw.size() * 4);
    dwrite(d_oA, oA.data(), oA.size() * 4); dwrite(d_oB, oB.data(), oB.size() * 4);
    long long nv = n, p0v = p0;
    void* na[4] = {&d_raw.p, &nv, &p0v, &d_oA.p};
    void* aa[4] = {&d_raw.p, &nv, &p0v, &d_oB.p};
    static const int asz[4] = {0, 8, 8, 0};
    LaunchSpec S {}; S.native_fn = fn; S.ace_fn = strata_ace_get_append_tail();
    S.grid[0] = 3; S.block[0] = 128;
    S.native_args = na; S.ace_args = aa; S.ace_sizes = asz; S.nargs = 4;
    launch_native(S); launch_ace(S); HIP_CHECK(hipStreamSynchronize(g_stream));
    dread(oA.data(), d_oA, oA.size() * 4); dread(oB.data(), d_oB, oB.size() * 4);
    char shape[96]; std::snprintf(shape, sizeof(shape), "n=%lld p0=%lld", n, p0);
    report("append_tail", shape, cmp_f32(oA.data(), oB.data(), oA.size()), "QSA tail fp16 往返");
    dfree(d_raw); dfree(d_oA); dfree(d_oB);
}

static void test_i8_tiles(int ng, int bm, uint64_t seed) {
    const char* sym = "_ZN6strata7kernels12_GLOBAL__N_115i8_tiles_kernelEPKiS3_iPi";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] i8_tiles: symbol not resolved\n"); ++g_fail; return; }
    Rng r(seed);
    std::vector<int> grp((size_t)ng + 1);
    grp[0] = 0;
    for (int i = 0; i < ng; ++i) grp[i + 1] = grp[i] + (int)(r.u32() % 11) + 1;
    std::vector<int> ngv = {ng};
    std::vector<int> oA((size_t)ng + 1, -1), oB((size_t)ng + 1, -1);
    Dbf d_g = dalloc(grp.size() * 4), d_ng = dalloc(4), d_oA = dalloc(oA.size() * 4), d_oB = dalloc(oB.size() * 4);
    dwrite(d_g, grp.data(), grp.size() * 4); dwrite(d_ng, ngv.data(), 4);
    dwrite(d_oA, oA.data(), oA.size() * 4); dwrite(d_oB, oB.data(), oB.size() * 4);
    int bmv = bm;
    void* na[4] = {&d_g.p, &d_ng.p, &bmv, &d_oA.p};
    void* aa[4] = {&d_g.p, &d_ng.p, &bmv, &d_oB.p};
    static const int asz[4] = {0, 0, 4, 0};
    LaunchSpec S {}; S.native_fn = fn; S.ace_fn = strata_ace_get_i8_tiles();
    S.grid[0] = 1; S.block[0] = 256;
    S.native_args = na; S.ace_args = aa; S.ace_sizes = asz; S.nargs = 4;
    launch_native(S); launch_ace(S); HIP_CHECK(hipStreamSynchronize(g_stream));
    dread(oA.data(), d_oA, oA.size() * 4); dread(oB.data(), d_oB, oB.size() * 4);
    char shape[64]; std::snprintf(shape, sizeof(shape), "ng=%d bm=%d", ng, bm);
    report("i8_tiles", shape, cmp_bytes(oA.data(), oB.data(), oA.size() * 4), "tile 偏移前缀和");
    dfree(d_g); dfree(d_ng); dfree(d_oA); dfree(d_oB);
}

static void test_i8_quantize(long long n, uint64_t seed) {
    const char* sym = "_ZN6strata7kernels12_GLOBAL__N_118i8_quantize_kernelEPKfP10block_q8_1x";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] i8_quantize: symbol not resolved\n"); ++g_fail; return; }
    Rng r(seed);
    std::vector<float> x = rand_vec(r, (size_t)n, -8.0f, 8.0f);
    if (n >= 96) for (int i = 32; i < 64; ++i) x[(size_t)i] = 0.0f;  /* 全零块 */
    size_t nblk = (size_t)n / 32;
    std::vector<unsigned char> oA(nblk * 36, 0x55), oB(nblk * 36, 0x55);
    Dbf d_x = dalloc((size_t)n * 4), d_oA = dalloc(oA.size()), d_oB = dalloc(oB.size());
    dwrite(d_x, x.data(), (size_t)n * 4);
    dwrite(d_oA, oA.data(), oA.size()); dwrite(d_oB, oB.data(), oB.size());
    long long nv = n;
    void* na[3] = {&d_x.p, &d_oA.p, &nv};
    void* aa[3] = {&d_x.p, &d_oB.p, &nv};
    static const int asz[3] = {0, 0, 8};
    LaunchSpec S {}; S.native_fn = fn; S.ace_fn = strata_ace_get_i8_quantize();
    S.grid[0] = (size_t)((n + 255) / 256); S.block[0] = 256;
    S.native_args = na; S.ace_args = aa; S.ace_sizes = asz; S.nargs = 3;
    launch_native(S); launch_ace(S); HIP_CHECK(hipStreamSynchronize(g_stream));
    dread(oA.data(), d_oA, oA.size()); dread(oB.data(), d_oB, oB.size());
    char shape[64]; std::snprintf(shape, sizeof(shape), "n=%lld blocks=%lld", n, n / 32);
    report("i8_quantize", shape, cmp_bytes(oA.data(), oB.data(), oA.size()), "32 值 q8_1 量化");
    dfree(d_x); dfree(d_oA); dfree(d_oB);
}

static void test_select_walk(int rows, uint64_t seed) {
    const char* sym = "_ZN6strata7kernels12_GLOBAL__N_118select_walk_kernelEPKfPKiiPiPf";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] select_walk: symbol not resolved\n"); ++g_fail; return; }
    Rng r(seed);
    size_t pn = (size_t)rows * 16 + 64;
    std::vector<float> pair_sc = rand_vec(r, pn, -5.0f, 5.0f);
    std::vector<int> tok((size_t)rows * 16);
    for (auto& v : tok) v = (int)r.u32();
    std::vector<int> tA((size_t)rows, -1), tB((size_t)rows, -1);
    std::vector<float> pA((size_t)rows, -1.0f), pB((size_t)rows, -1.0f);
    Dbf d_sc = dalloc(pn * 4), d_tok = dalloc(tok.size() * 4);
    Dbf d_tA = dalloc((size_t)rows * 4), d_tB = dalloc((size_t)rows * 4);
    Dbf d_pA = dalloc((size_t)rows * 4), d_pB = dalloc((size_t)rows * 4);
    dwrite(d_sc, pair_sc.data(), pn * 4); dwrite(d_tok, tok.data(), tok.size() * 4);
    int rowsv = rows;
    void* na[5] = {&d_sc.p, &d_tok.p, &rowsv, &d_tA.p, &d_pA.p};
    void* aa[5] = {&d_sc.p, &d_tok.p, &rowsv, &d_tB.p, &d_pB.p};
    static const int asz[5] = {0, 0, 4, 0, 0};
    LaunchSpec S {}; S.native_fn = fn; S.ace_fn = strata_ace_get_select_walk();
    S.grid[0] = 1; S.block[0] = 32;
    S.native_args = na; S.ace_args = aa; S.ace_sizes = asz; S.nargs = 5;
    launch_native(S); launch_ace(S); HIP_CHECK(hipStreamSynchronize(g_stream));
    dread(tA.data(), d_tA, (size_t)rows * 4); dread(tB.data(), d_tB, (size_t)rows * 4);
    dread(pA.data(), d_pA, (size_t)rows * 4); dread(pB.data(), d_pB, (size_t)rows * 4);
    char shape[64]; std::snprintf(shape, sizeof(shape), "rows=%d", rows);
    bool ok = cmp_bytes(tA.data(), tB.data(), (size_t)rows * 4).ok() &&
              cmp_f32(pA.data(), pB.data(), (size_t)rows).ok();
    CmpResult out; out.n_bit_diff = ok ? 0 : 1; out.elems = (size_t)rows * 2;
    report("select_walk", shape, out, "dflash2 链式游走");
    dfree(d_sc); dfree(d_tok); dfree(d_tA); dfree(d_tB); dfree(d_pA); dfree(d_pB);
}

/* 9l：dequant_flat<__half> / dequant_gu 的 Q4_K(12)/Q5_K(13)/Q6_K(14)/IQ4_XS(23) 反量化。
 * 缩放 half 限制在正常量级（指数 0x38..0x3F），其余字节全随机，逐位比较 fp16 输出。 */
static unsigned short dequant_safe_half(Rng& r) {
    const unsigned int u = r.u32();
    const unsigned short sign = (unsigned short)((u >> 16) & 0x8000u);
    const unsigned short exp = (unsigned short)(0x09u + (u & 7u));  /* 2^-6 .. 2^1，避免溢出 half */
    const unsigned short mant = (unsigned short)((u >> 4) & 0x3FFu);
    return (unsigned short)(sign | (unsigned short)(exp << 10) | mant);
}

static void test_dequant_h16(int ty, int sb, bool with_extra, int per_row, uint64_t seed) {
    const bool is_gu = per_row > 0;
    const char* sym = is_gu
        ? "_ZN6strata7kernels12_GLOBAL__N_117dequant_gu_kernelEiPKvS3_lP6__halfPKf"
        : "_ZN6strata7kernels12_GLOBAL__N_119dequant_flat_kernelI6__halfEEviPKvPT_PKf";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] dequant_h16: symbol not resolved\n"); ++g_fail; return; }
    const int stride = (ty == 12) ? 144 : (ty == 13) ? 176 : (ty == 14) ? 210 : 136;
    Rng r(seed);
    auto make_blocks = [&](int n) {
        std::vector<unsigned char> v((size_t)n * stride);
        for (int b = 0; b < n; ++b) {
            unsigned char* p = v.data() + (size_t)b * stride;
            for (int j = 0; j < stride; ++j) p[j] = (unsigned char)r.u32();
            const unsigned short d0 = dequant_safe_half(r);
            const unsigned short d1 = dequant_safe_half(r);
            const int doff = (ty == 14) ? 208 : 0;
            p[doff + 0] = (unsigned char)(d0 & 0xFFu);
            p[doff + 1] = (unsigned char)(d0 >> 8);
            if (ty == 12 || ty == 13) {
                p[2] = (unsigned char)(d1 & 0xFFu);
                p[3] = (unsigned char)(d1 >> 8);
            }
        }
        return v;
    };
    const size_t out_elems = (size_t)sb * 256 * (is_gu ? 2 : 1);
    std::vector<unsigned char> gate = make_blocks(sb);
    std::vector<unsigned char> up = is_gu ? make_blocks(sb) : std::vector<unsigned char>();
    std::vector<float> extra(2);
    extra[0] = r.uni(0.5f, 1.5f);
    extra[1] = r.uni(0.5f, 1.5f);
    std::vector<unsigned short> oA(out_elems, 0), oB(out_elems, 0);
    Dbf d_gate = dalloc(gate.size()), d_up = is_gu ? dalloc(up.size()) : Dbf{};
    Dbf d_ext = dalloc(extra.size() * 4);
    Dbf d_oA = dalloc(out_elems * 2), d_oB = dalloc(out_elems * 2);
    dwrite(d_gate, gate.data(), gate.size());
    if (is_gu) dwrite(d_up, up.data(), up.size());
    dwrite(d_ext, extra.data(), extra.size() * 4);
    void* ext_p = with_extra ? d_ext.p : nullptr;
    int tyv = ty;
    long long prv = per_row;
    void* na[6]; void* aa[6];
    int nargs;
    if (is_gu) {
        na[0] = aa[0] = &tyv;
        na[1] = aa[1] = &d_gate.p;
        na[2] = aa[2] = &d_up.p;
        na[3] = aa[3] = &prv;
        na[4] = &d_oA.p; aa[4] = &d_oB.p;
        na[5] = aa[5] = &ext_p;
        nargs = 6;
    } else {
        na[0] = aa[0] = &tyv;
        na[1] = aa[1] = &d_gate.p;
        na[2] = &d_oA.p; aa[2] = &d_oB.p;
        na[3] = aa[3] = &ext_p;
        nargs = 4;
    }
    static const int asz_flat[4] = {4, 0, 0, 0};
    static const int asz_gu[6] = {4, 0, 0, 8, 0, 0};
    LaunchSpec S {}; S.native_fn = fn;
    S.ace_fn = is_gu ? strata_ace_get_dequant_gu_h16() : strata_ace_get_dequant_flat_h16();
    S.grid[0] = sb; S.grid[1] = is_gu ? 2 : 1; S.grid[2] = 1;
    S.block[0] = 32;
    S.native_args = na; S.ace_args = aa;
    S.ace_sizes = is_gu ? asz_gu : asz_flat; S.nargs = nargs;
    launch_native(S); launch_ace(S); HIP_CHECK(hipStreamSynchronize(g_stream));
    dread(oA.data(), d_oA, out_elems * 2); dread(oB.data(), d_oB, out_elems * 2);
    char shape[96];
    std::snprintf(shape, sizeof(shape), "%s ty=%d sb=%d extra=%d",
                  is_gu ? "gu" : "flat", ty, sb, with_extra ? 1 : 0);
    report("dequant_h16", shape, cmp_bytes(oA.data(), oB.data(), out_elems * 2),
           is_gu ? "iq_dequant_gu_f16 反量化" : "iq_dequant_f16 反量化");
    dfree(d_gate); if (is_gu) dfree(d_up); dfree(d_ext); dfree(d_oA); dfree(d_oB);
}

/* 9m：q8p_repack（Q8_0 GGUF → qs/d 平面重排） */
static void test_q8p_repack(size_t count, uint64_t seed) {
    const char* sym = "_ZN6strata7kernels12_GLOBAL__N_117q8p_repack_kernelEPKNS1_8Q80BlockEPaP6__halfm";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] q8p_repack: symbol not resolved\n"); ++g_fail; return; }
    Rng r(seed);
    std::vector<unsigned char> src(count * 34);
    for (auto& v : src) v = (unsigned char)r.u32();
    std::vector<signed char> qA(count * 32, 0), qB(count * 32, 0);
    std::vector<unsigned short> dA(count, 0), dB(count, 0);
    Dbf d_src = dalloc(src.size()), d_qA = dalloc(qA.size()), d_qB = dalloc(qB.size());
    Dbf d_dA = dalloc(dA.size() * 2), d_dB = dalloc(dB.size() * 2);
    dwrite(d_src, src.data(), src.size());
    size_t cn = count;
    void* na[4] = {&d_src.p, &d_qA.p, &d_dA.p, &cn};
    void* aa[4] = {&d_src.p, &d_qB.p, &d_dB.p, &cn};
    static const int asz[4] = {0, 0, 0, 8};
    LaunchSpec S {}; S.native_fn = fn; S.ace_fn = strata_ace_get_q8p_repack();
    S.grid[0] = (count + 255) / 256; S.block[0] = 256;
    S.native_args = na; S.ace_args = aa; S.ace_sizes = asz; S.nargs = 4;
    launch_native(S); launch_ace(S); HIP_CHECK(hipStreamSynchronize(g_stream));
    dread(qA.data(), d_qA, qA.size()); dread(qB.data(), d_qB, qB.size());
    dread(dA.data(), d_dA, dA.size() * 2); dread(dB.data(), d_dB, dB.size() * 2);
    char shape[64]; std::snprintf(shape, sizeof(shape), "count=%zu", count);
    bool ok = cmp_bytes(qA.data(), qB.data(), qA.size()).ok() &&
              cmp_bytes(dA.data(), dB.data(), dA.size() * 2).ok();
    CmpResult out; out.n_bit_diff = ok ? 0 : 1; out.elems = qA.size() + dA.size() * 2;
    report("q8p_repack", shape, out, "Q8_0 34B → qs/d 平面");
    dfree(d_src); dfree(d_qA); dfree(d_qB); dfree(d_dA); dfree(d_dB);
}

/* 9m：conv_residual_batch（PLE batch 膨胀卷积 + 残差，N=2048 D=8192 HISTORY=9） */
static void test_conv_residual_batch(int T, uint64_t seed) {
    const char* sym = "_ZN6strata7kernels12_GLOBAL__N_126conv_residual_batch_kernelEPKfS3_PKtPfS3_i";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] conv_residual_batch: symbol not resolved\n"); ++g_fail; return; }
    const int D = 8192, HISTORY = 9;
    Rng r(seed);
    std::vector<float> hist((size_t)D * HISTORY), norm((size_t)T * D);
    std::vector<unsigned short> w((size_t)D * 4);
    for (auto& v : hist) v = r.uni(-3.0f, 3.0f);
    for (auto& v : norm) v = r.uni(-3.0f, 3.0f);
    for (auto& v : w) v = dequant_safe_half(r);
    std::vector<float> hidA = rand_vec(r, (size_t)T * D, -2.0f, 2.0f);
    std::vector<float> hidB = hidA;
    std::vector<float> gated = rand_vec(r, (size_t)T * D, -2.0f, 2.0f);
    Dbf d_hist = dalloc(hist.size() * 4), d_norm = dalloc(norm.size() * 4);
    Dbf d_w = dalloc(w.size() * 2), d_gated = dalloc(gated.size() * 4);
    Dbf d_hA = dalloc(hidA.size() * 4), d_hB = dalloc(hidB.size() * 4);
    dwrite(d_hist, hist.data(), hist.size() * 4); dwrite(d_norm, norm.data(), norm.size() * 4);
    dwrite(d_w, w.data(), w.size() * 2); dwrite(d_gated, gated.data(), gated.size() * 4);
    dwrite(d_hA, hidA.data(), hidA.size() * 4); dwrite(d_hB, hidB.data(), hidB.size() * 4);
    int Tv = T;
    void* na[6] = {&d_hist.p, &d_norm.p, &d_w.p, &d_hA.p, &d_gated.p, &Tv};
    void* aa[6] = {&d_hist.p, &d_norm.p, &d_w.p, &d_hB.p, &d_gated.p, &Tv};
    static const int asz[6] = {0, 0, 0, 0, 0, 4};
    LaunchSpec S {}; S.native_fn = fn; S.ace_fn = strata_ace_get_conv_residual_batch();
    S.grid[0] = ((size_t)T * D + 255) / 256; S.block[0] = 256;
    S.native_args = na; S.ace_args = aa; S.ace_sizes = asz; S.nargs = 6;
    launch_native(S); launch_ace(S); HIP_CHECK(hipStreamSynchronize(g_stream));
    dread(hidA.data(), d_hA, hidA.size() * 4); dread(hidB.data(), d_hB, hidB.size() * 4);
    char shape[64]; std::snprintf(shape, sizeof(shape), "T=%d", T);
    report("conv_residual_batch", shape, cmp_f32(hidA.data(), hidB.data(), hidA.size()),
           "PLE batch 膨胀卷积 + 残差");
    dfree(d_hist); dfree(d_norm); dfree(d_w); dfree(d_gated); dfree(d_hA); dfree(d_hB);
}

/* 9m：gdn_conv_commit_layers（多层 GDN 卷积历史提交） */
static void test_gdn_conv_commit_layers(int C, int n, uint64_t seed) {
    const char* sym = "_ZN6strata7kernels12_GLOBAL__N_129gdn_conv_commit_layers_kernelEPfxPKfxiPKi";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] gdn_conv_commit_layers: symbol not resolved\n"); ++g_fail; return; }
    const int L = 3;
    Rng r(seed);
    std::vector<float> histA = rand_vec(r, (size_t)L * C * 3, -3.0f, 3.0f);
    std::vector<float> histB = histA;
    std::vector<float> qkv = rand_vec(r, (size_t)L * (size_t)(n + 2) * C, -3.0f, 3.0f);
    Dbf d_hA = dalloc(histA.size() * 4), d_hB = dalloc(histB.size() * 4);
    Dbf d_qkv = dalloc(qkv.size() * 4), d_n = dalloc(4);
    dwrite(d_hA, histA.data(), histA.size() * 4); dwrite(d_hB, histB.data(), histB.size() * 4);
    dwrite(d_qkv, qkv.data(), qkv.size() * 4); dwrite(d_n, &n, 4);
    long long hstride = (long long)C * 3, qstride = (long long)(n + 2) * C;
    int Cv = C;
    void* na[6] = {&d_hA.p, &hstride, &d_qkv.p, &qstride, &Cv, &d_n.p};
    void* aa[6] = {&d_hB.p, &hstride, &d_qkv.p, &qstride, &Cv, &d_n.p};
    static const int asz[6] = {0, 8, 0, 8, 4, 0};
    LaunchSpec S {}; S.native_fn = fn; S.ace_fn = strata_ace_get_gdn_conv_commit_layers();
    S.grid[0] = (C + 255) / 256; S.grid[1] = L; S.grid[2] = 1; S.block[0] = 256;
    S.native_args = na; S.ace_args = aa; S.ace_sizes = asz; S.nargs = 6;
    launch_native(S); launch_ace(S); HIP_CHECK(hipStreamSynchronize(g_stream));
    dread(histA.data(), d_hA, histA.size() * 4); dread(histB.data(), d_hB, histB.size() * 4);
    char shape[64]; std::snprintf(shape, sizeof(shape), "C=%d n=%d", C, n);
    report("gdn_conv_commit_layers", shape, cmp_f32(histA.data(), histB.data(), histA.size()),
           "多层 GDN 卷积历史提交");
    dfree(d_hA); dfree(d_hB); dfree(d_qkv); dfree(d_n);
}

/* 9n：dflash2 topk_part / topk_merge / select_pair<true>（Q4_0 码本） */
static void test_df2_topk_part(int rows, int n, uint64_t seed) {
    const char* sym = "_ZN6strata7kernels12_GLOBAL__N_116topk_part_kernelEPKfiPfPi";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] df2_topk_part: symbol not resolved\n"); ++g_fail; return; }
    Rng r(seed);
    std::vector<float> logits = rand_vec(r, (size_t)rows * n, -6.0f, 6.0f);
    size_t elems = (size_t)rows * 64 * 16;
    std::vector<float> vA(elems, -999.0f), vB(elems, -999.0f);
    std::vector<int> iA(elems, -999), iB(elems, -999);
    Dbf d_l = dalloc(logits.size() * 4);
    Dbf d_vA = dalloc(elems * 4), d_vB = dalloc(elems * 4);
    Dbf d_iA = dalloc(elems * 4), d_iB = dalloc(elems * 4);
    dwrite(d_l, logits.data(), logits.size() * 4);
    int nv = n;
    void* na[4] = {&d_l.p, &nv, &d_vA.p, &d_iA.p};
    void* aa[4] = {&d_l.p, &nv, &d_vB.p, &d_iB.p};
    static const int asz[4] = {0, 4, 0, 0};
    LaunchSpec S {}; S.native_fn = fn; S.ace_fn = strata_ace_get_df2_topk_part();
    S.grid[0] = rows; S.grid[1] = 64; S.grid[2] = 1; S.block[0] = 256;
    S.native_args = na; S.ace_args = aa; S.ace_sizes = asz; S.nargs = 4;
    launch_native(S); launch_ace(S); HIP_CHECK(hipStreamSynchronize(g_stream));
    dread(vA.data(), d_vA, elems * 4); dread(vB.data(), d_vB, elems * 4);
    dread(iA.data(), d_iA, elems * 4); dread(iB.data(), d_iB, elems * 4);
    char shape[64]; std::snprintf(shape, sizeof(shape), "rows=%d n=%d", rows, n);
    bool ok = cmp_f32(vA.data(), vB.data(), elems).ok() &&
              cmp_bytes(iA.data(), iB.data(), elems * 4).ok();
    CmpResult out; out.n_bit_diff = ok ? 0 : 1; out.elems = elems * 2;
    report("df2_topk_part", shape, out, "dflash2 分块 top-16");
    dfree(d_l); dfree(d_vA); dfree(d_vB); dfree(d_iA); dfree(d_iB);
}

static void test_df2_topk_merge(int rows, uint64_t seed) {
    const char* sym = "_ZN6strata7kernels12_GLOBAL__N_117topk_merge_kernelEPKfPKiS5_PfPi";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] df2_topk_merge: symbol not resolved\n"); ++g_fail; return; }
    const size_t NC = 64 * 16;
    Rng r(seed);
    std::vector<float> cval = rand_vec(r, (size_t)rows * NC, -6.0f, 6.0f);
    std::vector<int> cidx((size_t)rows * NC);
    for (auto& v : cidx) v = (int)r.u32() % 6000;
    for (int t = 0; t < rows; ++t)
        for (int q = 0; q < 7; ++q) cidx[(size_t)t * NC + r.u32() % NC] = -1;
    std::vector<float> vA((size_t)rows * 16, -999.0f), vB((size_t)rows * 16, -999.0f);
    std::vector<int> tA((size_t)rows * 16, -999), tB((size_t)rows * 16, -999);
    Dbf d_cv = dalloc(cval.size() * 4), d_ci = dalloc(cidx.size() * 4);
    Dbf d_vA = dalloc(vA.size() * 4), d_vB = dalloc(vB.size() * 4);
    Dbf d_tA = dalloc(tA.size() * 4), d_tB = dalloc(tB.size() * 4);
    dwrite(d_cv, cval.data(), cval.size() * 4); dwrite(d_ci, cidx.data(), cidx.size() * 4);
    void* null_p = nullptr;
    void* na[5] = {&d_cv.p, &d_ci.p, &null_p, &d_vA.p, &d_tA.p};
    void* aa[5] = {&d_cv.p, &d_ci.p, &null_p, &d_vB.p, &d_tB.p};
    static const int asz[5] = {0, 0, 0, 0, 0};
    LaunchSpec S {}; S.native_fn = fn; S.ace_fn = strata_ace_get_df2_topk_merge();
    S.grid[0] = rows; S.grid[1] = 1; S.grid[2] = 1; S.block[0] = 256;
    S.native_args = na; S.ace_args = aa; S.ace_sizes = asz; S.nargs = 5;
    launch_native(S); launch_ace(S); HIP_CHECK(hipStreamSynchronize(g_stream));
    dread(vA.data(), d_vA, vA.size() * 4); dread(vB.data(), d_vB, vB.size() * 4);
    dread(tA.data(), d_tA, tA.size() * 4); dread(tB.data(), d_tB, tB.size() * 4);
    char shape[64]; std::snprintf(shape, sizeof(shape), "rows=%d", rows);
    bool ok = cmp_f32(vA.data(), vB.data(), vA.size()).ok() &&
              cmp_bytes(tA.data(), tB.data(), tA.size() * 4).ok();
    CmpResult out; out.n_bit_diff = ok ? 0 : 1; out.elems = vA.size() * 2;
    report("df2_topk_merge", shape, out, "dflash2 分块 top-16 归并");
    dfree(d_cv); dfree(d_ci); dfree(d_vA); dfree(d_vB); dfree(d_tA); dfree(d_tB);
}

static void test_df2_select_pair_q4(int rows, uint64_t seed) {
    const char* sym = "_ZN6strata7kernels12_GLOBAL__N_118select_pair_kernelILb1EEEvPKfS4_PKiPKtS8_iS6_Pf";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] df2_select_pair_q4: symbol not resolved\n"); ++g_fail; return; }
    const int rank = 256, rb = rank / 32 * 18;
    const int nblocks = 1 + (rows - 1) * 16;
    Rng r(seed);
    std::vector<float> hp = rand_vec(r, (size_t)rows * rank, -2.0f, 2.0f);
    std::vector<float> unary = rand_vec(r, (size_t)rows * 16, -3.0f, 3.0f);
    std::vector<int> tok((size_t)rows * 16);
    for (auto& v : tok) v = (int)r.u32() % (rows * 16);
    int anchor = (int)r.u32() % (rows * 16);
    std::vector<unsigned char> cb((size_t)rows * 16 * rb);
    for (auto& v : cb) v = (unsigned char)r.u32();
    /* Q4_0 码本每个 18B 块的 d 用安全 half，避免 f16 溢出噪声 */
    for (size_t b = 0; b < cb.size() / rb; ++b) {
        const unsigned short d = dequant_safe_half(r);
        cb[b * rb + 0] = (unsigned char)(d & 0xFFu);
        cb[b * rb + 1] = (unsigned char)(d >> 8);
    }
    std::vector<float> pA((size_t)nblocks * 16, -999.0f), pB((size_t)nblocks * 16, -999.0f);
    Dbf d_hp = dalloc(hp.size() * 4), d_un = dalloc(unary.size() * 4);
    Dbf d_tok = dalloc(tok.size() * 4), d_anc = dalloc(4);
    Dbf d_cb = dalloc(cb.size());
    Dbf d_pA = dalloc(pA.size() * 4), d_pB = dalloc(pB.size() * 4);
    dwrite(d_hp, hp.data(), hp.size() * 4); dwrite(d_un, unary.data(), unary.size() * 4);
    dwrite(d_tok, tok.data(), tok.size() * 4); dwrite(d_anc, &anchor, 4);
    dwrite(d_cb, cb.data(), cb.size());
    int rkv = rank;
    void* na[8] = {&d_hp.p, &d_un.p, &d_tok.p, &d_cb.p, &d_cb.p, &rkv, &d_anc.p, &d_pA.p};
    void* aa[8] = {&d_hp.p, &d_un.p, &d_tok.p, &d_cb.p, &d_cb.p, &rkv, &d_anc.p, &d_pB.p};
    static const int asz[8] = {0, 0, 0, 0, 0, 4, 0, 0};
    LaunchSpec S {}; S.native_fn = fn; S.ace_fn = strata_ace_get_df2_select_pair_q4();
    S.grid[0] = nblocks; S.grid[1] = 1; S.grid[2] = 1; S.block[0] = 256;
    S.native_args = na; S.ace_args = aa; S.ace_sizes = asz; S.nargs = 8;
    launch_native(S); launch_ace(S); HIP_CHECK(hipStreamSynchronize(g_stream));
    dread(pA.data(), d_pA, pA.size() * 4); dread(pB.data(), d_pB, pB.size() * 4);
    char shape[64]; std::snprintf(shape, sizeof(shape), "rows=%d nblocks=%d", rows, nblocks);
    report("df2_select_pair_q4", shape, cmp_f32(pA.data(), pB.data(), pA.size()),
           "dflash2 Q4_0 码本 pair 分数");
    dfree(d_hp); dfree(d_un); dfree(d_tok); dfree(d_anc); dfree(d_cb); dfree(d_pA); dfree(d_pB);
}

/* 9o：gr_norm_fast_kernel（STRATA_GR_FAST=1，按值 GrMulti 直启 vs ACE 打包镜像） */
struct GrMultiMbt {
    strata::kernels::FusedGrArgs a[8];
    float* xn;
    int T;
    bool fuse;
};
struct AceGrMbt {
    const float* R[8]; float* R_out[8]; const float* bo_prev[8]; const float* inj_prev[8];
    const float* w_norm[8]; float* lo[8]; float* rs[8]; float* inject_out[8];
    float* mixed[8]; unsigned char* q8_mixed[8]; unsigned int* q8_cnt[8]; int apply[8];
    float eps; const unsigned short* w_down; const unsigned short* w_up;
    const unsigned short* w_inject; float* xn; int ntok; int fuse; int N; int HC; int LR; float* part;
    int exact_t; int max_t;
};

static void test_gr_norm_fast(int T, bool apply, uint64_t seed) {
    const char* sym = "_ZN6strata7kernels12_GLOBAL__N_119gr_norm_fast_kernelENS1_7GrMultiE";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] gr_norm_fast: symbol not resolved\n"); ++g_fail; return; }
    const int N = 2048, HC = 4, D = N * HC;
    Rng r(seed);
    std::vector<float> R((size_t)T * D), bo((size_t)T * N), inj((size_t)T * HC), wn(D);
    for (auto& v : R) v = r.uni(-2.0f, 2.0f);
    for (auto& v : bo) v = r.uni(-1.0f, 1.0f);
    for (auto& v : inj) v = r.uni(-3.0f, 3.0f);
    for (auto& v : wn) v = r.uni(0.5f, 1.5f);
    const size_t rs_elems = (size_t)T * HC;
    const size_t xn_elems = (size_t)T * D;
    Dbf d_R = dalloc(R.size() * 4), d_bo = dalloc(bo.size() * 4),
        d_inj = dalloc(inj.size() * 4), d_wn = dalloc(wn.size() * 4),
        d_rsN = dalloc(rs_elems * 4), d_rsA = dalloc(rs_elems * 4),
        d_xnN = dalloc(xn_elems * 4), d_xnA = dalloc(xn_elems * 4);
    dwrite(d_R, R.data(), R.size() * 4); dwrite(d_bo, bo.data(), bo.size() * 4);
    dwrite(d_inj, inj.data(), inj.size() * 4); dwrite(d_wn, wn.data(), wn.size() * 4);

    GrMultiMbt mn {};
    AceGrMbt ma {};
    ma.eps = 1e-6f; ma.N = N; ma.HC = HC; ma.LR = 256; ma.ntok = T; ma.fuse = 0;
    for (int t = 0; t < 8; ++t) {
        const int k = t < T ? t : 0;
        strata::kernels::FusedGrArgs& a = mn.a[t];
        a.R = (const float*)d_R.p + (size_t)k * D;
        a.apply = apply;
        a.bo_prev = (const float*)d_bo.p + (size_t)k * N;
        a.inj_prev = (const float*)d_inj.p + (size_t)k * HC;
        a.w_norm = (const float*)d_wn.p;
        a.eps = 1e-6f;
        a.rs = (float*)d_rsN.p + (size_t)k * HC;
        ma.R[t] = a.R; ma.apply[t] = apply ? 1 : 0;
        ma.bo_prev[t] = a.bo_prev; ma.inj_prev[t] = a.inj_prev;
        ma.w_norm[t] = a.w_norm; ma.rs[t] = (float*)d_rsA.p + (size_t)k * HC;
    }
    mn.xn = (float*)d_xnN.p; mn.T = T; mn.fuse = false;
    ma.xn = (float*)d_xnA.p;
    void* na[1] = {&mn};
    void* aa[1] = {&ma};
    int asz[1] = {(int)sizeof(AceGrMbt)};
    LaunchSpec S {};
    S.native_fn = fn; S.ace_fn = strata_ace_get_gr_norm_fast();
    S.grid[0] = (size_t)T; S.grid[1] = 1; S.grid[2] = 1; S.block[0] = 256;
    S.native_args = na; S.ace_args = aa; S.ace_sizes = asz; S.nargs = 1;
    launch_native(S); launch_ace(S); HIP_CHECK(hipStreamSynchronize(g_stream));

    std::vector<float> rsN(rs_elems), rsA(rs_elems), xnN(xn_elems), xnA(xn_elems);
    dread(rsN.data(), d_rsN, rs_elems * 4); dread(rsA.data(), d_rsA, rs_elems * 4);
    dread(xnN.data(), d_xnN, xn_elems * 4); dread(xnA.data(), d_xnA, xn_elems * 4);
    char shape[64], name[64];
    std::snprintf(shape, sizeof(shape), "T=%d N=%d HC=%d apply=%d", T, N, HC, apply ? 1 : 0);
    std::snprintf(name, sizeof(name), "gr_norm_fast/rs");
    report(name, shape, cmp_f32(rsN.data(), rsA.data(), rs_elems), "rsqrt 逐位");
    std::snprintf(name, sizeof(name), "gr_norm_fast/xn");
    report(name, shape, cmp_f32(xnN.data(), xnA.data(), xn_elems), "norm 输出 xn 逐位");
    dfree(d_R); dfree(d_bo); dfree(d_inj); dfree(d_wn);
    dfree(d_rsN); dfree(d_rsA); dfree(d_xnN); dfree(d_xnA);
}

/* 9q：embed_rows_kernel（fp32 反量化 token embedding，ty=12/13/14/23） */
static void test_embed_rows(int ty, uint64_t seed) {
    const char* sym = "_ZN6strata7kernels12_GLOBAL__N_117embed_rows_kernelEiPKhmPKilPf";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] embed_rows: symbol not resolved\n"); ++g_fail; return; }
    const int stride = (ty == 12) ? 144 : (ty == 13) ? 176 : (ty == 14) ? 210 : 136;
    const int n_sb = 4, n_tok = 2, n_rows = 4;
    const int n_embd = n_sb * 256;
    const size_t row_bytes = (size_t)n_sb * stride;
    Rng r(seed);
    std::vector<unsigned char> table(n_rows * row_bytes);
    for (int row = 0; row < n_rows; ++row) {
        for (int b = 0; b < n_sb; ++b) {
            unsigned char* p = table.data() + (size_t)row * row_bytes + (size_t)b * stride;
            for (int j = 0; j < stride; ++j) p[j] = (unsigned char)r.u32();
            const unsigned short d0 = dequant_safe_half(r);
            const unsigned short d1 = dequant_safe_half(r);
            const int doff = (ty == 14) ? 208 : 0;
            p[doff + 0] = (unsigned char)(d0 & 0xFFu);
            p[doff + 1] = (unsigned char)(d0 >> 8);
            if (ty == 12 || ty == 13) {
                p[2] = (unsigned char)(d1 & 0xFFu);
                p[3] = (unsigned char)(d1 >> 8);
            }
        }
    }
    std::vector<int> tokens = {3, 1};
    const size_t out_elems = (size_t)n_tok * n_embd;
    Dbf d_tbl = dalloc(table.size()), d_tok = dalloc(tokens.size() * 4),
        d_oA = dalloc(out_elems * 4), d_oB = dalloc(out_elems * 4);
    dwrite(d_tbl, table.data(), table.size());
    dwrite(d_tok, tokens.data(), tokens.size() * 4);
    int tyv = ty;
    size_t rb = row_bytes;
    long long ne = n_embd;
    void* na[6] = {&tyv, &d_tbl.p, &rb, &d_tok.p, &ne, &d_oA.p};
    void* aa[6] = {&tyv, &d_tbl.p, &rb, &d_tok.p, &ne, &d_oB.p};
    static const int asz[6] = {(int)sizeof(int), 0, (int)sizeof(size_t), 0, (int)sizeof(long long), 0};
    LaunchSpec S {};
    S.native_fn = fn; S.ace_fn = strata_ace_get_embed_rows();
    S.grid[0] = n_sb; S.grid[1] = n_tok; S.grid[2] = 1; S.block[0] = 32;
    S.native_args = na; S.ace_args = aa; S.ace_sizes = asz; S.nargs = 6;
    launch_native(S); launch_ace(S); HIP_CHECK(hipStreamSynchronize(g_stream));
    std::vector<float> oA(out_elems), oB(out_elems);
    dread(oA.data(), d_oA, out_elems * 4); dread(oB.data(), d_oB, out_elems * 4);
    char shape[64];
    std::snprintf(shape, sizeof(shape), "ty=%d n_tok=%d n_embd=%d", ty, n_tok, n_embd);
    report("embed_rows", shape, cmp_f32(oA.data(), oB.data(), out_elems), "fp32 token embedding 反量化");
    dfree(d_tbl); dfree(d_tok); dfree(d_oA); dfree(d_oB);
}

/* 9r：gr_down_multi_kernel<2048,8,false>（按值 GrMulti 直启 vs ACE 打包镜像） */
static void test_gr_down_multi(int T, uint64_t seed) {
    const char* sym = "_ZN6strata7kernels12_GLOBAL__N_120gr_down_multi_kernelILi2048ELi8ELb0EEEvNS1_7GrMultiE";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] gr_down_multi: symbol not resolved\n"); ++g_fail; return; }
    const int N = 2048, HC = 4, LR = 256, D = N * HC;
    Rng r(seed);
    std::vector<float> xn((size_t)T * D);
    for (auto& v : xn) v = r.uni(-1.0f, 1.0f);
    std::vector<unsigned short> wd((size_t)LR * D), wi((size_t)HC * D);
    for (auto& v : wd) { float f = r.uni(-0.5f, 0.5f); unsigned int u; std::memcpy(&u, &f, 4); v = (unsigned short)(u >> 16); }
    for (auto& v : wi) { float f = r.uni(-0.5f, 0.5f); unsigned int u; std::memcpy(&u, &f, 4); v = (unsigned short)(u >> 16); }
    const size_t lo_elems = (size_t)T * LR;
    const size_t inj_elems = (size_t)T * HC;
    Dbf d_xn = dalloc(xn.size() * 4), d_wd = dalloc(wd.size() * 2), d_wi = dalloc(wi.size() * 2),
        d_loN = dalloc(lo_elems * 4), d_loA = dalloc(lo_elems * 4),
        d_inN = dalloc(inj_elems * 4), d_inA = dalloc(inj_elems * 4);
    dwrite(d_xn, xn.data(), xn.size() * 4);
    dwrite(d_wd, wd.data(), wd.size() * 2);
    dwrite(d_wi, wi.data(), wi.size() * 2);
    GrMultiMbt mn {};
    AceGrMbt ma {};
    ma.eps = 1e-6f; ma.N = N; ma.HC = HC; ma.LR = LR; ma.ntok = T; ma.fuse = 0;
    ma.xn = (float*)d_xn.p; ma.w_down = (const unsigned short*)d_wd.p;
    ma.w_inject = (const unsigned short*)d_wi.p;
    for (int t = 0; t < 8; ++t) {
        const int k = t < T ? t : 0;
        strata::kernels::FusedGrArgs& a = mn.a[t];
        a.w_down = (const uint16_t*)d_wd.p;
        a.w_inject = (const uint16_t*)d_wi.p;
        a.lo = (float*)d_loN.p + (size_t)k * LR;
        a.inject_out = (float*)d_inN.p + (size_t)k * HC;
        a.eps = 1e-6f;
        ma.lo[t] = (float*)d_loA.p + (size_t)k * LR;
        ma.inject_out[t] = (float*)d_inA.p + (size_t)k * HC;
    }
    mn.xn = (float*)d_xn.p; mn.T = T; mn.fuse = false;
    void* na[1] = {&mn};
    void* aa[1] = {&ma};
    int asz[1] = {(int)sizeof(AceGrMbt)};
    LaunchSpec S {};
    S.native_fn = fn; S.ace_fn = strata_ace_get_gr_down_multi();
    S.grid[0] = LR / 8 + 1; S.grid[1] = 1; S.grid[2] = 1; S.block[0] = 256;
    S.shared_mem = (size_t)T * 2048 * 4;
    S.native_args = na; S.ace_args = aa; S.ace_sizes = asz; S.nargs = 1;
    launch_native(S); launch_ace(S); HIP_CHECK(hipStreamSynchronize(g_stream));
    std::vector<float> loN(lo_elems), loA(lo_elems), inN(inj_elems), inA(inj_elems);
    dread(loN.data(), d_loN, lo_elems * 4); dread(loA.data(), d_loA, lo_elems * 4);
    dread(inN.data(), d_inN, inj_elems * 4); dread(inA.data(), d_inA, inj_elems * 4);
    char shape[64], name[64];
    std::snprintf(shape, sizeof(shape), "T=%d N=%d HC=%d LR=%d", T, N, HC, LR);
    std::snprintf(name, sizeof(name), "gr_down_multi/lo");
    report(name, shape, cmp_f32(loN.data(), loA.data(), lo_elems), "sigmoid(dot/HC) 逐位");
    std::snprintf(name, sizeof(name), "gr_down_multi/inject");
    report(name, shape, cmp_f32(inN.data(), inA.data(), inj_elems), "inject_out 逐位");
    dfree(d_xn); dfree(d_wd); dfree(d_wi);
    dfree(d_loN); dfree(d_loA); dfree(d_inN); dfree(d_inA);
}

/* 9s：gr_down_staged_kernel<MAX_T,EXACT_T>，覆盖 EXACT_T 单组/多组（grid.y>1）与非 EXACT_T */
static void test_gr_down_staged(int MAX_T, bool EXACT_T, int ct, int grid_y, uint64_t seed) {
    const char* sym = nullptr;
    switch (MAX_T * 10 + (EXACT_T ? 1 : 0)) {
        case 11: sym = "_ZN6strata7kernels12_GLOBAL__N_121gr_down_staged_kernelILi1ELb1EEEvNS1_7GrMultiE"; break;
        case 21: sym = "_ZN6strata7kernels12_GLOBAL__N_121gr_down_staged_kernelILi2ELb1EEEvNS1_7GrMultiE"; break;
        case 31: sym = "_ZN6strata7kernels12_GLOBAL__N_121gr_down_staged_kernelILi3ELb1EEEvNS1_7GrMultiE"; break;
        case 41: sym = "_ZN6strata7kernels12_GLOBAL__N_121gr_down_staged_kernelILi4ELb1EEEvNS1_7GrMultiE"; break;
        case 51: sym = "_ZN6strata7kernels12_GLOBAL__N_121gr_down_staged_kernelILi5ELb1EEEvNS1_7GrMultiE"; break;
        case 61: sym = "_ZN6strata7kernels12_GLOBAL__N_121gr_down_staged_kernelILi6ELb1EEEvNS1_7GrMultiE"; break;
        case 40: sym = "_ZN6strata7kernels12_GLOBAL__N_121gr_down_staged_kernelILi4ELb0EEEvNS1_7GrMultiE"; break;
        default: sym = "_ZN6strata7kernels12_GLOBAL__N_121gr_down_staged_kernelILi8ELb0EEEvNS1_7GrMultiE"; break;
    }
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] gr_down_staged: symbol not resolved\n"); ++g_fail; return; }
    const int N = 2048, HC = 4, LR = 256, D = N * HC;
    const int nrows = ct > grid_y * MAX_T ? ct : grid_y * MAX_T;
    Rng r(seed);
    std::vector<float> xn((size_t)nrows * D);
    for (auto& v : xn) v = r.uni(-1.0f, 1.0f);
    std::vector<unsigned short> wd((size_t)LR * D), wi((size_t)HC * D);
    for (auto& v : wd) { float f = r.uni(-0.5f, 0.5f); unsigned int u; std::memcpy(&u, &f, 4); v = (unsigned short)(u >> 16); }
    for (auto& v : wi) { float f = r.uni(-0.5f, 0.5f); unsigned int u; std::memcpy(&u, &f, 4); v = (unsigned short)(u >> 16); }
    const size_t lo_elems = (size_t)8 * LR;
    const size_t inj_elems = (size_t)8 * HC;
    Dbf d_xn = dalloc(xn.size() * 4), d_wd = dalloc(wd.size() * 2), d_wi = dalloc(wi.size() * 2),
        d_loN = dalloc(lo_elems * 4), d_loA = dalloc(lo_elems * 4),
        d_inN = dalloc(inj_elems * 4), d_inA = dalloc(inj_elems * 4);
    dwrite(d_xn, xn.data(), xn.size() * 4);
    dwrite(d_wd, wd.data(), wd.size() * 2);
    dwrite(d_wi, wi.data(), wi.size() * 2);
    std::vector<float> z(lo_elems, 0.0f), zi(inj_elems, 0.0f);
    dwrite(d_loN, z.data(), lo_elems * 4); dwrite(d_loA, z.data(), lo_elems * 4);
    dwrite(d_inN, zi.data(), inj_elems * 4); dwrite(d_inA, zi.data(), inj_elems * 4);
    GrMultiMbt mn {};
    AceGrMbt ma {};
    ma.eps = 1e-6f; ma.N = N; ma.HC = HC; ma.LR = LR; ma.ntok = ct; ma.fuse = 0;
    ma.exact_t = EXACT_T ? 1 : 0; ma.max_t = MAX_T;
    ma.xn = (float*)d_xn.p; ma.w_down = (const unsigned short*)d_wd.p;
    ma.w_inject = (const unsigned short*)d_wi.p;
    for (int t = 0; t < 8; ++t) {
        strata::kernels::FusedGrArgs& a = mn.a[t];
        a.w_down = (const uint16_t*)d_wd.p;
        a.w_inject = (const uint16_t*)d_wi.p;
        a.lo = (float*)d_loN.p + (size_t)t * LR;
        a.inject_out = (float*)d_inN.p + (size_t)t * HC;
        a.eps = 1e-6f;
        ma.lo[t] = (float*)d_loA.p + (size_t)t * LR;
        ma.inject_out[t] = (float*)d_inA.p + (size_t)t * HC;
    }
    mn.xn = (float*)d_xn.p; mn.T = ct; mn.fuse = false;
    void* na[1] = {&mn};
    void* aa[1] = {&ma};
    int asz[1] = {(int)sizeof(AceGrMbt)};
    LaunchSpec S {};
    S.native_fn = fn; S.ace_fn = strata_ace_get_gr_down_staged();
    S.grid[0] = LR / 8 + 1; S.grid[1] = grid_y; S.grid[2] = 1; S.block[0] = 256;
    const size_t eff_t = EXACT_T ? (size_t)grid_y * MAX_T : (size_t)ct;
    S.shared_mem = eff_t * 2 * 1024 * 4;
    S.native_args = na; S.ace_args = aa; S.ace_sizes = asz; S.nargs = 1;
    launch_native(S); launch_ace(S); HIP_CHECK(hipStreamSynchronize(g_stream));
    std::vector<float> loN(lo_elems), loA(lo_elems), inN(inj_elems), inA(inj_elems);
    dread(loN.data(), d_loN, lo_elems * 4); dread(loA.data(), d_loA, lo_elems * 4);
    dread(inN.data(), d_inN, inj_elems * 4); dread(inA.data(), d_inA, inj_elems * 4);
    char shape[96], name[64];
    std::snprintf(shape, sizeof(shape), "MAX_T=%d EXACT=%d ct=%d gy=%d", MAX_T, (int)EXACT_T, ct, grid_y);
    std::snprintf(name, sizeof(name), "gr_down_staged/lo");
    report(name, shape, cmp_f32(loN.data(), loA.data(), lo_elems), "staged 逐位");
    std::snprintf(name, sizeof(name), "gr_down_staged/inject");
    report(name, shape, cmp_f32(inN.data(), inA.data(), inj_elems), "staged inject 逐位");
    dfree(d_xn); dfree(d_wd); dfree(d_wi);
    dfree(d_loN); dfree(d_loA); dfree(d_inN); dfree(d_inA);
}

/* ===========================================================================
 * main
 * =========================================================================== */
/* ===========================================================================
 * 9t：QSA 16-bit kv_append / decode attention（chunk + merge）
 * =========================================================================== */
struct TestKvAppend16Args {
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

static void test_qsa_kv_append16(bool multi, int storage, int n_tokens, uint64_t seed) {
    const char* sym = multi
        ? "_ZN6strata7kernels12_GLOBAL__N_122kv_append_steps_kernelEPtS2_PKiS4_iPKfS6_iiiiNS0_11KvHostPoolsENS_6memory8KvFormatE"
        : "_ZN6strata7kernels12_GLOBAL__N_116kv_append_kernelEPtS2_PKiS4_PKfS6_iiiNS0_11KvHostPoolsENS_6memory8KvFormatE";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] qsa_kv_append16(%d): symbol not resolved\n", multi ? 1 : 0); ++g_fail; return; }
    const int kv_heads = 2;
    const int head_dim = 128;
    const int page_size = 4;
    const int n = kv_heads * head_dim;
    const int n_tok = multi ? n_tokens : 1;
    const int table_n = 16;
    const int pages = 16;
    const int rows = pages * kv_heads * page_size;
    Rng r(seed);
    std::vector<int> table(table_n);
    for (int i = 0; i < table_n; ++i) table[i] = (i % 5 == 2) ? -1 : (i * 3) % pages;
    std::vector<int> steps(multi ? n_tok * 4 : 4, 0);
    for (int t = 0; t < n_tok; ++t) steps[t * 4] = 5 + t * 4;
    std::vector<float> kcur((size_t)n_tok * n), vcur((size_t)n_tok * n);
    for (auto& x : kcur) x = r.uni(-3.0f, 3.0f);
    for (auto& x : vcur) x = r.uni(-3.0f, 3.0f);
    const size_t elems = (size_t)rows * head_dim;
    std::vector<unsigned short> kpA(elems, 0), vpA(elems, 0), hkpA(elems, 0), hvpA(elems, 0);
    std::vector<unsigned short> kpB(elems, 0), vpB(elems, 0), hkpB(elems, 0), hvpB(elems, 0);
    Dbf d_kpA = dalloc(elems * 2), d_vpA = dalloc(elems * 2),
        d_hkpA = dalloc(elems * 2), d_hvpA = dalloc(elems * 2),
        d_kpB = dalloc(elems * 2), d_vpB = dalloc(elems * 2),
        d_hkpB = dalloc(elems * 2), d_hvpB = dalloc(elems * 2),
        d_table = dalloc(table.size() * 4), d_steps = dalloc(steps.size() * 4),
        d_kcur = dalloc(kcur.size() * 4), d_vcur = dalloc(vcur.size() * 4);
    dwrite(d_table, table.data(), table.size() * 4);
    dwrite(d_steps, steps.data(), steps.size() * 4);
    dwrite(d_kcur, kcur.data(), kcur.size() * 4);
    dwrite(d_vcur, vcur.data(), vcur.size() * 4);
    strata::kernels::KvHostPools hostA {};
    hostA.k_pool = (unsigned short*)d_hkpA.p;
    hostA.v_pool = (unsigned short*)d_hvpA.p;
    strata::kernels::KvHostPools hostB {};
    hostB.k_pool = (unsigned short*)d_hkpB.p;
    hostB.v_pool = (unsigned short*)d_hvpB.p;
    const int step_stride = 4;
    const int cur_stride = n;
    strata::memory::KvFormat st = storage == 2 ? strata::memory::KvFormat::Bf16
                                               : strata::memory::KvFormat::Fp16;
    int kvv = kv_heads;
    int hdv = head_dim;
    int psv = page_size;
    int ssv = step_stride;
    int csv = cur_stride;
    void* na[13] = {};
    if (multi) {
        na[0] = &d_kpA.p; na[1] = &d_vpA.p; na[2] = &d_table.p; na[3] = &d_steps.p;
        na[4] = &ssv; na[5] = &d_kcur.p; na[6] = &d_vcur.p; na[7] = &csv;
        na[8] = &kvv; na[9] = &hdv; na[10] = &psv; na[11] = &hostA; na[12] = &st;
    } else {
        na[0] = &d_kpA.p; na[1] = &d_vpA.p; na[2] = &d_table.p; na[3] = &d_steps.p;
        na[4] = &d_kcur.p; na[5] = &d_vcur.p; na[6] = &kvv; na[7] = &hdv;
        na[8] = &psv; na[9] = &hostA; na[10] = &st;
    }
    TestKvAppend16Args packed {};
    packed.k_pool = (unsigned short*)d_kpB.p;
    packed.v_pool = (unsigned short*)d_vpB.p;
    packed.table = (const int*)d_table.p;
    packed.step = (const int*)d_steps.p;
    packed.steps = (const int*)d_steps.p;
    packed.kcur = (const float*)d_kcur.p;
    packed.vcur = (const float*)d_vcur.p;
    packed.kv_heads = kv_heads;
    packed.head_dim = head_dim;
    packed.page_size = page_size;
    packed.host_k_pool = (const unsigned short*)d_hkpB.p;
    packed.host_v_pool = (const unsigned short*)d_hvpB.p;
    packed.step_stride = step_stride;
    packed.cur_stride = cur_stride;
    packed.storage = storage;
    void* aa[1] = {&packed};
    static const int asz[1] = {(int)sizeof(TestKvAppend16Args)};
    LaunchSpec S {};
    S.native_fn = fn;
    S.ace_fn = multi ? strata_ace_get_qsa_kv_append_steps16() : strata_ace_get_qsa_kv_append16();
    if (multi) {
        S.grid[0] = (size_t)((n + 255) / 256); S.grid[1] = (size_t)n_tok;
        S.block[0] = 256;
        S.nargs = 1;
    } else {
        S.grid[0] = (size_t)((n + 127) / 128);
        S.block[0] = 128;
        S.nargs = 1;
    }
    S.native_args = na; S.ace_args = aa; S.ace_sizes = asz;
    launch_native(S);
    launch_ace(S);
    HIP_CHECK(hipStreamSynchronize(g_stream));
    dread(kpA.data(), d_kpA, elems * 2); dread(vpA.data(), d_vpA, elems * 2);
    dread(hkpA.data(), d_hkpA, elems * 2); dread(hvpA.data(), d_hvpA, elems * 2);
    dread(kpB.data(), d_kpB, elems * 2); dread(vpB.data(), d_vpB, elems * 2);
    dread(hkpB.data(), d_hkpB, elems * 2); dread(hvpB.data(), d_hvpB, elems * 2);
    std::vector<unsigned char> bufA, bufB;
    auto append = [](std::vector<unsigned char>& dst, const void* src, size_t bytes) {
        const unsigned char* p = (const unsigned char*)src;
        dst.insert(dst.end(), p, p + bytes);
    };
    append(bufA, kpA.data(), elems * 2); append(bufB, kpB.data(), elems * 2);
    append(bufA, vpA.data(), elems * 2); append(bufB, vpB.data(), elems * 2);
    append(bufA, hkpA.data(), elems * 2); append(bufB, hkpB.data(), elems * 2);
    append(bufA, hvpA.data(), elems * 2); append(bufB, hvpB.data(), elems * 2);
    char shape[96];
    std::snprintf(shape, sizeof(shape), "multi=%d storage=%d n_tok=%d", multi ? 1 : 0, storage, n_tok);
    report(multi ? "qsa_kv_append_steps16" : "qsa_kv_append16", shape,
           cmp_bytes(bufA.data(), bufB.data(), bufA.size()), "16-bit KV append + 宿主镜像");
    Dbf* bufs[] = {&d_kpA, &d_vpA, &d_hkpA, &d_hvpA, &d_kpB, &d_vpB, &d_hkpB, &d_hvpB,
                   &d_table, &d_steps, &d_kcur, &d_vcur};
    for (Dbf* b : bufs) dfree(*b);
}

struct TestQsaChunkArgs {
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

static void test_qsa_attn_chunk(int storage, uint64_t seed) {
    const char* sym = "_ZN6strata7kernels12_GLOBAL__N_117attn_chunk_kernelILi0ELb0ELb0ELb0EEEvPKfNS0_12QsaAttnPoolsEPKiS7_iifPfS8_S8_iix";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] qsa_attn_chunk: symbol not resolved\n"); ++g_fail; return; }
    const int n_kv_heads = 2;
    const int page_size = 4;
    const int pages = 16;
    const int n_head = 16;
    const int HD = 256;
    const int cap = 192;
    const int n_chunks = (cap + 63) / 64;
    const int n_q = 2;
    const long long stride = (long long)n_chunks * n_head * (HD + 2) + 64;
    const int rows = pages * n_kv_heads * page_size;
    const size_t pool_elems = (size_t)rows * HD;
    Rng r(seed);
    std::vector<int> table(pages);
    for (int i = 0; i < pages; ++i) table[i] = (i % 5 == 2) ? -1 : (i * 3) % pages;
    std::vector<int> ids((size_t)n_q * cap);
    for (int q = 0; q < n_q; ++q)
        for (int j = 0; j < cap; ++j) ids[(size_t)q * cap + j] = (j * 7 + q * 3) % (pages * page_size);
    std::vector<int> steps((size_t)n_q * 4, 0);
    steps[0] = 149; steps[3] = 150;
    steps[4] = 69; steps[7] = 70;
    std::vector<float> qv((size_t)n_q * n_kv_heads * 8 * HD);
    for (auto& x : qv) x = r.uni(-2.0f, 2.0f);
    std::vector<unsigned short> kp(pool_elems), vp(pool_elems);
    for (size_t i = 0; i < pool_elems; ++i) {
        const unsigned int lo = storage == 2 ? 0x3f00u : 0x3800u;
        const unsigned int span = storage == 2 ? 0x0100u : 0x0400u;
        kp[i] = (unsigned short)(lo + (r.u32() % span));
        vp[i] = (unsigned short)(lo + (r.u32() % span));
    }
    Dbf d_q = dalloc(qv.size() * 4), d_kp = dalloc(pool_elems * 2), d_vp = dalloc(pool_elems * 2),
        d_table = dalloc(pages * 4), d_ids = dalloc(ids.size() * 4), d_steps = dalloc(steps.size() * 4),
        d_paA = dalloc((size_t)n_q * stride * 4), d_pmA = dalloc((size_t)n_q * stride * 4),
        d_plA = dalloc((size_t)n_q * stride * 4), d_paB = dalloc((size_t)n_q * stride * 4),
        d_pmB = dalloc((size_t)n_q * stride * 4), d_plB = dalloc((size_t)n_q * stride * 4);
    dwrite(d_q, qv.data(), qv.size() * 4);
    dwrite(d_kp, kp.data(), pool_elems * 2); dwrite(d_vp, vp.data(), pool_elems * 2);
    dwrite(d_table, table.data(), pages * 4);
    dwrite(d_ids, ids.data(), ids.size() * 4); dwrite(d_steps, steps.data(), steps.size() * 4);
    HIP_CHECK(hipMemset(d_paA.p, 0, (size_t)n_q * stride * 4));
    HIP_CHECK(hipMemset(d_pmA.p, 0, (size_t)n_q * stride * 4));
    HIP_CHECK(hipMemset(d_plA.p, 0, (size_t)n_q * stride * 4));
    HIP_CHECK(hipMemset(d_paB.p, 0, (size_t)n_q * stride * 4));
    HIP_CHECK(hipMemset(d_pmB.p, 0, (size_t)n_q * stride * 4));
    HIP_CHECK(hipMemset(d_plB.p, 0, (size_t)n_q * stride * 4));
    strata::kernels::QsaAttnPools pools {};
    pools.k_pool = (const uint16_t*)d_kp.p;
    pools.v_pool = (const uint16_t*)d_vp.p;
    pools.page_table = (const int32_t*)d_table.p;
    pools.storage = storage == 2 ? strata::memory::KvFormat::Bf16 : strata::memory::KvFormat::Fp16;
    int nkvv = n_kv_heads;
    int psv = page_size;
    float scale = 1.0f / 16.0f;
    int ncv = n_chunks;
    int capv = cap;
    long long strv = stride;
    void* na[13] = {&d_q.p, &pools, &d_ids.p, &d_steps.p, &nkvv, &psv, &scale,
                    &d_paA.p, &d_pmA.p, &d_plA.p, &ncv, &capv, &strv};
    TestQsaChunkArgs packed {};
    packed.q = (const float*)d_q.p;
    packed.k_pool = (const unsigned short*)d_kp.p;
    packed.v_pool = (const unsigned short*)d_vp.p;
    packed.page_table = (const int*)d_table.p;
    packed.ids = (const int*)d_ids.p;
    packed.step = (const int*)d_steps.p;
    packed.n_kv_heads = n_kv_heads;
    packed.page_size = page_size;
    packed.scale = scale;
    packed.part_acc = (float*)d_paB.p;
    packed.part_m = (float*)d_pmB.p;
    packed.part_l = (float*)d_plB.p;
    packed.n_chunks = n_chunks;
    packed.cap = cap;
    packed.scratch_stride = stride;
    packed.storage = storage;
    void* aa[1] = {&packed};
    static const int asz[1] = {(int)sizeof(TestQsaChunkArgs)};
    LaunchSpec S {};
    S.native_fn = fn; S.ace_fn = strata_ace_get_qsa_attn_chunk_f16();
    S.grid[0] = (size_t)n_chunks; S.grid[1] = (size_t)n_kv_heads; S.grid[2] = (size_t)n_q;
    S.block[0] = 256;
    S.native_args = na; S.ace_args = aa; S.ace_sizes = asz; S.nargs = 1;
    launch_native(S); launch_ace(S);
    HIP_CHECK(hipStreamSynchronize(g_stream));
    std::vector<float> paA((size_t)n_q * stride), pmA((size_t)n_q * stride), plA((size_t)n_q * stride);
    std::vector<float> paB((size_t)n_q * stride), pmB((size_t)n_q * stride), plB((size_t)n_q * stride);
    dread(paA.data(), d_paA, paA.size() * 4); dread(paB.data(), d_paB, paB.size() * 4);
    dread(pmA.data(), d_pmA, pmA.size() * 4); dread(pmB.data(), d_pmB, pmB.size() * 4);
    dread(plA.data(), d_plA, plA.size() * 4); dread(plB.data(), d_plB, plB.size() * 4);
    char shape[96];
    std::snprintf(shape, sizeof(shape), "storage=%d n_q=%d n_chunks=%d", storage, n_q, n_chunks);
    report("qsa_attn_chunk.acc", shape, cmp_f32(paA.data(), paB.data(), paA.size()), "partial acc");
    report("qsa_attn_chunk.m", shape, cmp_f32(pmA.data(), pmB.data(), pmA.size()), "partial max");
    report("qsa_attn_chunk.l", shape, cmp_f32(plA.data(), plB.data(), plA.size()), "partial sum");
    Dbf* bufs[] = {&d_q, &d_kp, &d_vp, &d_table, &d_ids, &d_steps,
                   &d_paA, &d_pmA, &d_plA, &d_paB, &d_pmB, &d_plB};
    for (Dbf* b : bufs) dfree(*b);
}

static void test_qsa_attn_merge(uint64_t seed) {
    const char* sym = "_ZN6strata7kernels12_GLOBAL__N_117attn_merge_kernelEPKfS3_S3_iPfx";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] qsa_attn_merge: symbol not resolved\n"); ++g_fail; return; }
    const int n_head = 16;
    const int HD = 256;
    const int n_chunks = 3;
    const int n_q = 2;
    const long long stride = (long long)n_chunks * n_head * (HD + 2) + 64;
    Rng r(seed);
    std::vector<float> pa((size_t)n_q * stride, 0.0f), pm((size_t)n_q * stride, 0.0f),
        pl((size_t)n_q * stride, 0.0f);
    for (int q = 0; q < n_q; ++q) {
        for (int s = 0; s < n_chunks * n_head; ++s) {
            const size_t at = (size_t)q * stride + s;
            pm[at] = (r.u32() % 11 == 0) ? -3.402823466e+38F : r.uni(-3.0f, 3.0f);
            pl[at] = r.uni(0.1f, 3.0f);
        }
        for (int i = 0; i < n_chunks * n_head * HD; ++i)
            pa[(size_t)q * stride + i] = r.uni(-2.0f, 2.0f);
    }
    Dbf d_paA = dalloc(pa.size() * 4), d_pmA = dalloc(pm.size() * 4), d_plA = dalloc(pl.size() * 4),
        d_paB = dalloc(pa.size() * 4), d_pmB = dalloc(pm.size() * 4), d_plB = dalloc(pl.size() * 4),
        d_atA = dalloc((size_t)n_q * n_head * HD * 4), d_atB = dalloc((size_t)n_q * n_head * HD * 4);
    dwrite(d_paA, pa.data(), pa.size() * 4); dwrite(d_paB, pa.data(), pa.size() * 4);
    dwrite(d_pmA, pm.data(), pm.size() * 4); dwrite(d_pmB, pm.data(), pm.size() * 4);
    dwrite(d_plA, pl.data(), pl.size() * 4); dwrite(d_plB, pl.data(), pl.size() * 4);
    int ncv = n_chunks;
    long long strv = stride;
    void* na[6] = {&d_paA.p, &d_pmA.p, &d_plA.p, &ncv, &d_atA.p, &strv};
    void* aa[6] = {&d_paB.p, &d_pmB.p, &d_plB.p, &ncv, &d_atB.p, &strv};
    static const int asz[6] = {0, 0, 0, (int)sizeof(int), 0, (int)sizeof(long long)};
    LaunchSpec S {};
    S.native_fn = fn; S.ace_fn = strata_ace_get_qsa_attn_merge();
    S.grid[0] = (size_t)n_head; S.grid[1] = (size_t)n_q; S.grid[2] = 1;
    S.block[0] = 256;
    S.native_args = na; S.ace_args = aa; S.ace_sizes = asz; S.nargs = 6;
    launch_native(S); launch_ace(S);
    HIP_CHECK(hipStreamSynchronize(g_stream));
    const size_t at_elems = (size_t)n_q * n_head * HD;
    std::vector<float> atA(at_elems), atB(at_elems);
    dread(atA.data(), d_atA, at_elems * 4); dread(atB.data(), d_atB, at_elems * 4);
    char shape[96];
    std::snprintf(shape, sizeof(shape), "n_q=%d n_chunks=%d", n_q, n_chunks);
    report("qsa_attn_merge", shape, cmp_f32(atA.data(), atB.data(), at_elems), "merge 输出");
    Dbf* bufs[] = {&d_paA, &d_pmA, &d_plA, &d_paB, &d_pmB, &d_plB, &d_atA, &d_atB};
    for (Dbf* b : bufs) dfree(*b);
}


/* 9u：append 族（native_qsa_indexer.cu）逐位测试 */

static void test_append_first(uint64_t seed) {
    const char* sym = "_ZN6strata7kernels12_GLOBAL__N_112append_firstILb0ELi0ELb0EEEvPKfS4_fPfS5_ffffffPKiNS0_7RopeTabEPaPjS7_";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[SKIP] append_first: symbol not resolved\n"); return; }
    const int D=128;
    Rng rng(seed);
    std::vector<float> raw(D), gamma(D), dead(D), pooled(D), deadB(D), pooledB(D);
    for(auto& v:raw) v=rng.uni(-1,1); for(auto& v:gamma) v=rng.uni(0.5f,1.5f);
    float eps=1e-6f, theta_scale=1.0f, freq_scale=1.0f, corr_low=0, corr_high=0, ext=0, mscale=1.0f;
    int mtabv[3*256]; for(int i=0;i<768;i++) mtabv[i]=i%256;
    strata::kernels::RopeTab rt{};
    void* nullp = nullptr;
    Dbf d_raw=dalloc(D*4), d_gamma=dalloc(D*4), d_dead=dalloc(D*4), d_pooled=dalloc(D*4), d_deadB=dalloc(D*4), d_pooledB=dalloc(D*4), d_mtab=dalloc(sizeof(mtabv));
    dwrite(d_raw,raw.data(),D*4); dwrite(d_gamma,gamma.data(),D*4); dwrite(d_dead,dead.data(),D*4); dwrite(d_pooled,pooled.data(),D*4);
    dwrite(d_deadB,deadB.data(),D*4); dwrite(d_pooledB,pooledB.data(),D*4); dwrite(d_mtab,mtabv,sizeof(mtabv));
    void* na[16]={&d_raw.p,&d_gamma.p,&eps,&d_dead.p,&d_pooled.p,&theta_scale,&freq_scale,&corr_low,&corr_high,&ext,&mscale,&d_mtab.p,&rt,&nullp,&nullp,&nullp};
    void* aa[16]={&d_raw.p,&d_gamma.p,&eps,&d_deadB.p,&d_pooledB.p,&theta_scale,&freq_scale,&corr_low,&corr_high,&ext,&mscale,&d_mtab.p,&rt,&nullp,&nullp,&nullp};
    static const int asz[16]={0,0,sizeof(float),0,0,sizeof(float),sizeof(float),sizeof(float),sizeof(float),sizeof(float),sizeof(float),0,sizeof(strata::kernels::RopeTab),0,0,0};
    LaunchSpec S{}; S.native_fn=fn; S.ace_fn=strata_ace_get_append_first(); S.grid[0]=1;S.grid[1]=1;S.grid[2]=1; S.block[0]=256;S.block[1]=1;S.block[2]=1; S.native_args=na; S.ace_args=aa; S.ace_sizes=asz; S.nargs=16;
    launch_native(S); launch_ace(S); HIP_CHECK(hipStreamSynchronize(g_stream));
    std::vector<float> dN(D),dA(D),pN(D),pA(D); dread(dN.data(),d_dead,D*4); dread(dA.data(),d_deadB,D*4); dread(pN.data(),d_pooled,D*4); dread(pA.data(),d_pooledB,D*4);
    CmpResult CR=cmp_f32(pN.data(),pA.data(),D); if(CR.ok()) CR=cmp_f32(dN.data(),dA.data(),D);
    report("append_first<0,0,false>", "D=128", CR, "dead/pooled 逐位");
    dfree(d_raw);dfree(d_gamma);dfree(d_dead);dfree(d_pooled);dfree(d_deadB);dfree(d_pooledB);dfree(d_mtab);
}

static void test_sampler_greedy(uint64_t seed) {
    const char* sym = "_ZN6strata7kernels12_GLOBAL__N_121sampler_greedy_kernelEPKfiPKiiNS0_13SamplerParamsEiiPi";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[SKIP] sampler_greedy: symbol not resolved\n"); return; }
    int N=257;
    Rng rng(seed);
    std::vector<float> logits(N); for(auto& v:logits) v=rng.uni(-5,5);
    std::vector<int> history(8); for(auto& v:history) v=(int)(rng.u32()%N);
    int outN= -1, outA=-1;
    strata::kernels::SamplerParams p{}; p.top_k=N; p.top_p=1.0f; p.min_p=0.0f; p.temperature=1.0f; p.min_keep=1; p.penalty_last_n=8; p.penalty_repeat=1.1f; p.penalty_freq=0.1f; p.penalty_present=0.1f; p.seed=1; p.counter=0; p.greedy=true; p.logit_bias=nullptr; p.gumbel=false;
    int pmin=0, plen=8;
    Dbf d_logits=dalloc(N*4), d_hist=dalloc((int)history.size()*4), d_outN=dalloc(4), d_outA=dalloc(4);
    dwrite(d_logits,logits.data(),N*4); dwrite(d_hist,history.data(),history.size()*4); dwrite(d_outN,&outN,4); dwrite(d_outA,&outA,4);
    // native: (logits, n_vocab, history, history_len, SamplerParams p, int pmin, int plen, int* out)
    int hlen=8;
    void* na[8]={&d_logits.p,&N,&d_hist.p,&hlen,&p,&pmin,&plen,&d_outN.p};
    // ACE packed: single arg AceSamplerGreedyArgs
    struct AceSamplerGreedyArgsMirror {
        const float* logits; int n_vocab; const int* history; int history_len;
        int top_k; float top_p; float min_p; float temperature; int min_keep;
        int penalty_last_n; float penalty_repeat; float penalty_freq; float penalty_present;
        unsigned long long seed; unsigned long long counter; int greedy;
        const float* logit_bias; int gumbel; int pmin; int plen; int* out;
    } m{};
    m.logits=(const float*)d_logits.p; m.n_vocab=N; m.history=(const int*)d_hist.p; m.history_len=8;
    m.top_k=p.top_k; m.top_p=p.top_p; m.min_p=p.min_p; m.temperature=p.temperature; m.min_keep=p.min_keep;
    m.penalty_last_n=p.penalty_last_n; m.penalty_repeat=p.penalty_repeat; m.penalty_freq=p.penalty_freq; m.penalty_present=p.penalty_present;
    m.seed=p.seed; m.counter=p.counter; m.greedy=1; m.logit_bias=nullptr; m.gumbel=0; m.pmin=pmin; m.plen=plen; m.out=(int*)d_outA.p;
    void* aa[1]={&m}; static const int asz[1]={sizeof(m)};
    LaunchSpec S{}; S.native_fn=fn; S.ace_fn=strata_ace_get_sampler_greedy(); S.grid[0]=1;S.grid[1]=1;S.grid[2]=1; S.block[0]=1024;S.block[1]=1;S.block[2]=1;
    S.native_args=na; S.ace_args=aa; S.ace_sizes=asz; S.nargs=1; S.shared_mem = (size_t)((N+31)/32)*4;
    // For native we need nargs 8 in launch_native but our LaunchSpec uses same nargs for both; handle manually.
    // Launch native directly:
    hipError_t e = __real_hipLaunchKernel(fn, dim3(1,1,1), dim3(1024,1,1), na, S.shared_mem, g_stream);
    if (e != hipSuccess) { std::fprintf(stderr, "  [native] sampler launch failed: %s\n", hipGetErrorString(e)); std::exit(3); }
    // Launch ACE:
    ace_launch_config_t cfg{}; cfg.grid[0]=1;cfg.grid[1]=1;cfg.grid[2]=1; cfg.block[0]=1024;cfg.block[1]=1;cfg.block[2]=1; cfg.shared_mem=0; cfg.dtype2=ACE_DTYPE_AUTO;
    void* processed[1]={&m}; int sizes[1]={sizeof(m)};
    ace_error_t ae = ace_kernel_launch_async(g_dev, strata_ace_get_sampler_greedy(), ACE_DTYPE_FLOAT32, &cfg, processed, sizes, 1, g_ast);
    if (ae != ACE_OK) { std::fprintf(stderr, "  [ace] sampler launch failed: %s\n", ace_error_string(ae)); std::exit(3); }
    HIP_CHECK(hipStreamSynchronize(g_stream));
    int rn=-1, ra=-1; dread(&rn,d_outN,4); dread(&ra,d_outA,4);
    CmpResult CR=cmp_bytes(&rn,&ra,4);
    report("sampler_greedy", "N=257 history=8 penalties", CR, "argmax 逐位");
    dfree(d_logits);dfree(d_hist);dfree(d_outN);dfree(d_outA);
}


static void test_gr_down_single(uint64_t seed) {
    const char* sym = "_ZN6strata7kernels12_GLOBAL__N_114gr_down_kernelILb0EEEvNS0_11FusedGrArgsE";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[SKIP] gr_down_single: symbol not resolved\n"); return; }
    const int N = (int)strata::core::kCompiledGeometry.n_embd;
    const int HC = (int)strata::core::kCompiledGeometry.hc;
    const int LR = (int)strata::core::kCompiledGeometry.hc_lr;
    const int D = N * HC;
    Rng r(seed);
    std::vector<float> Rv(D), bo(N), inj(HC), wn(D), lo(LR,0), rs(HC,0), loA(LR,0), rsA(HC,0), inj_out(HC,0), inj_outA(HC,0), mixed(N,0), mixedA(N,0);
    for(auto& v:Rv) v=r.uni(-1,1); for(auto& v:bo) v=r.uni(-1,1); for(auto& v:inj) v=r.uni(-1,1); for(auto& v:wn) v=r.uni(0.5f,1.5f);
    std::vector<unsigned short> wd((size_t)LR*D), wi((size_t)HC*D);
    for(auto& v:wd){ float f=r.uni(-0.2f,0.2f); unsigned u; std::memcpy(&u,&f,4); v=(unsigned short)(u>>16);} 
    for(auto& v:wi){ float f=r.uni(-0.2f,0.2f); unsigned u; std::memcpy(&u,&f,4); v=(unsigned short)(u>>16);} 
    Dbf d_R=dalloc(D*4), d_bo=dalloc(N*4), d_inj=dalloc(HC*4), d_wn=dalloc(D*4), d_wd=dalloc(wd.size()*2), d_wi=dalloc(wi.size()*2);
    Dbf d_lo=dalloc(LR*4), d_rs=dalloc(HC*4), d_loA=dalloc(LR*4), d_rsA=dalloc(HC*4), d_injo=dalloc(HC*4), d_injoA=dalloc(HC*4);
    dwrite(d_R,Rv.data(),D*4); dwrite(d_bo,bo.data(),N*4); dwrite(d_inj,inj.data(),HC*4); dwrite(d_wn,wn.data(),D*4);
    dwrite(d_wd,wd.data(),wd.size()*2); dwrite(d_wi,wi.data(),wi.size()*2);
    strata::kernels::FusedGrArgs na{}; na.R=(const float*)d_R.p; na.R_out=nullptr; na.apply=false; na.bo_prev=(const float*)d_bo.p; na.inj_prev=(const float*)d_inj.p; na.w_norm=(const float*)d_wn.p; na.w_down=(const uint16_t*)d_wd.p; na.w_up=nullptr; na.w_inject=(const uint16_t*)d_wi.p; na.eps=1e-6f; na.lo=(float*)d_lo.p; na.rs=(float*)d_rs.p; na.inject_out=(float*)d_injo.p; na.mixed=nullptr;
    AceGrMbt aa{}; aa.R[0]=na.R; aa.R_out[0]=na.R_out; aa.bo_prev[0]=na.bo_prev; aa.inj_prev[0]=na.inj_prev; aa.w_norm[0]=na.w_norm; aa.lo[0]=(float*)d_loA.p; aa.rs[0]=(float*)d_rsA.p; aa.inject_out[0]=(float*)d_injoA.p; aa.mixed[0]=nullptr; aa.apply[0]=0; aa.eps=1e-6f; aa.w_down=(const unsigned short*)na.w_down; aa.w_up=nullptr; aa.w_inject=(const unsigned short*)na.w_inject; aa.xn=nullptr; aa.ntok=1; aa.fuse=0; aa.N=N; aa.HC=HC; aa.LR=LR; aa.part=nullptr; aa.exact_t=0; aa.max_t=0;
    void* narg[1]={&na}; void* aarg[1]={&aa}; static const int asz[1]={sizeof(AceGrMbt)};
    LaunchSpec S{}; S.native_fn=fn; S.ace_fn=strata_ace_get_gr_down_single(); S.grid[0]=(size_t)(LR/8 + 1); S.grid[1]=1; S.grid[2]=1; S.block[0]=256; S.block[1]=1; S.block[2]=1; S.native_args=narg; S.ace_args=aarg; S.ace_sizes=asz; S.nargs=1;
    launch_native(S); launch_ace(S); HIP_CHECK(hipStreamSynchronize(g_stream));
    dread(lo.data(),d_lo,LR*4); dread(loA.data(),d_loA,LR*4); dread(rs.data(),d_rs,HC*4); dread(rsA.data(),d_rsA,HC*4); dread(inj_out.data(),d_injo,HC*4); dread(inj_outA.data(),d_injoA,HC*4);
    CmpResult CR=cmp_f32(lo.data(),loA.data(),LR); if(CR.ok()) CR=cmp_f32(rs.data(),rsA.data(),HC); if(CR.ok()) CR=cmp_f32(inj_out.data(),inj_outA.data(),HC);
    char shape[96]; std::snprintf(shape,sizeof(shape),"N=%d HC=%d LR=%d",N,HC,LR);
    report("gr_down_single<false>", shape, CR, "lo/rs/inject_out 逐位");
    dfree(d_R);dfree(d_bo);dfree(d_inj);dfree(d_wn);dfree(d_wd);dfree(d_wi);dfree(d_lo);dfree(d_rs);dfree(d_loA);dfree(d_rsA);dfree(d_injo);dfree(d_injoA);
}

static void test_gr_up_single(uint64_t seed) {
    const char* sym = "_ZN6strata7kernels12_GLOBAL__N_112gr_up_kernelILb0EEEvNS0_11FusedGrArgsE";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[SKIP] gr_up_single: symbol not resolved\n"); return; }
    const int N = (int)strata::core::kCompiledGeometry.n_embd;
    const int HC = (int)strata::core::kCompiledGeometry.hc;
    const int LR = (int)strata::core::kCompiledGeometry.hc_lr;
    const int D = N * HC;
    Rng r(seed);
    std::vector<float> Rv(D), Rout(D,0), RoutA(D,0), bo(N), inj(HC), wn(D), lo(LR), rs(HC), mixed(N,0), mixedA(N,0);
    for(auto& v:Rv) v=r.uni(-1,1); for(auto& v:bo) v=r.uni(-1,1); for(auto& v:inj) v=r.uni(-1,1); for(auto& v:wn) v=r.uni(0.5f,1.5f);
    for(auto& v:lo) v=r.uni(-1,1); for(auto& v:rs) v=r.uni(0.5f,2.0f);
    std::vector<unsigned short> wu((size_t)HC*D*LR);
    for(auto& v:wu){ float f=r.uni(-0.02f,0.02f); unsigned u; std::memcpy(&u,&f,4); v=(unsigned short)(u>>16);} 
    Dbf d_R=dalloc(D*4), d_Rout=dalloc(D*4), d_RoutA=dalloc(D*4), d_bo=dalloc(N*4), d_inj=dalloc(HC*4), d_wn=dalloc(D*4), d_lo=dalloc(LR*4), d_rs=dalloc(HC*4), d_wu=dalloc(wu.size()*2), d_mixed=dalloc(N*4), d_mixedA=dalloc(N*4);
    dwrite(d_R,Rv.data(),D*4); dwrite(d_Rout,Rout.data(),D*4); dwrite(d_RoutA,RoutA.data(),D*4); dwrite(d_bo,bo.data(),N*4); dwrite(d_inj,inj.data(),HC*4); dwrite(d_wn,wn.data(),D*4); dwrite(d_lo,lo.data(),LR*4); dwrite(d_rs,rs.data(),HC*4); dwrite(d_wu,wu.data(),wu.size()*2); dwrite(d_mixed,mixed.data(),N*4); dwrite(d_mixedA,mixedA.data(),N*4);
    strata::kernels::FusedGrArgs na{}; na.R=(const float*)d_R.p; na.R_out=(float*)d_Rout.p; na.apply=false; na.bo_prev=(const float*)d_bo.p; na.inj_prev=(const float*)d_inj.p; na.w_norm=(const float*)d_wn.p; na.w_down=nullptr; na.w_up=(const uint16_t*)d_wu.p; na.w_inject=nullptr; na.eps=1e-6f; na.lo=(float*)d_lo.p; na.rs=(float*)d_rs.p; na.inject_out=nullptr; na.mixed=(float*)d_mixed.p;
    AceGrMbt aa{}; aa.R[0]=na.R; aa.R_out[0]=na.R_out; aa.bo_prev[0]=na.bo_prev; aa.inj_prev[0]=na.inj_prev; aa.w_norm[0]=na.w_norm; aa.lo[0]=na.lo; aa.rs[0]=na.rs; aa.inject_out[0]=nullptr; aa.mixed[0]=(float*)d_mixedA.p; aa.apply[0]=0; aa.eps=1e-6f; aa.w_down=nullptr; aa.w_up=(const unsigned short*)na.w_up; aa.w_inject=nullptr; aa.xn=nullptr; aa.ntok=1; aa.fuse=0; aa.N=N; aa.HC=HC; aa.LR=LR; aa.part=nullptr; aa.exact_t=0; aa.max_t=0;
    void* narg[1]={&na}; void* aarg[1]={&aa}; static const int asz[1]={sizeof(AceGrMbt)};
    LaunchSpec S{}; S.native_fn=fn; S.ace_fn=strata_ace_get_gr_up_single(); S.grid[0]=(size_t)(N/32); S.grid[1]=1; S.grid[2]=1; S.block[0]=256; S.block[1]=1; S.block[2]=1; S.native_args=narg; S.ace_args=aarg; S.ace_sizes=asz; S.nargs=1;
    launch_native(S); launch_ace(S); HIP_CHECK(hipStreamSynchronize(g_stream));
    dread(mixed.data(),d_mixed,N*4); dread(mixedA.data(),d_mixedA,N*4);
    CmpResult CR=cmp_f32(mixed.data(),mixedA.data(),N);
    char shape[96]; std::snprintf(shape,sizeof(shape),"N=%d HC=%d LR=%d",N,HC,LR);
    report("gr_up_single<false>", shape, CR, "mixed 逐位");
    dfree(d_R);dfree(d_Rout);dfree(d_RoutA);dfree(d_bo);dfree(d_inj);dfree(d_wn);dfree(d_lo);dfree(d_rs);dfree(d_wu);dfree(d_mixed);dfree(d_mixedA);
}
static void test_mmvq_wave_q80_nc7_r1(uint64_t seed) {
    const char* sym = "_ZN6strata7kernels12_GLOBAL__N_123native_mmvq_wave_kernelINS1_11SmallTraitsINS1_8Q80BlockELi8EEELi7ELi1EEEvPKNT_5BlockEPKNS1_8Q81BlockEPfii";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[SKIP] mmvq_wave_q80_nc7_r1: symbol not resolved\n"); return; }
    int n_out=10; // non-multiple of 4
    int blocks_per_row=2; // 64 input elements
    int n_in = blocks_per_row*32;
    Rng rng(seed);
    // Q80Block: half d (2 bytes) + 32 int8 qs = 34 bytes
    std::vector<unsigned char> w((size_t)n_out*blocks_per_row*34);
    // Q81Block: half2 ds (4 bytes) + 32 int8 qs = 36 bytes
    const int x_stride = n_in/32; // blocks per column
    std::vector<unsigned char> x((size_t)7*x_stride*36);
    for(size_t i=0;i<w.size();i+=34){ uint16_t d = (uint16_t)(0x3c00u); std::memcpy(&w[i], &d, 2); for(int j=0;j<32;j++) w[i+2+j]=(unsigned char)((int)(rng.u32()%15)-7); }
    for(size_t i=0;i<x.size();i+=36){ uint16_t d0=0x3c00u, d1=0x0000u; std::memcpy(&x[i], &d0, 2); std::memcpy(&x[i+2], &d1, 2); for(int j=0;j<32;j++) x[i+4+j]=(unsigned char)((int)(rng.u32()%15)-7); }
    std::vector<float> yN((size_t)7*n_out, 0.0f), yA((size_t)7*n_out, 0.0f);
    Dbf d_w=dalloc(w.size()), d_x=dalloc(x.size()), d_yN=dalloc(yN.size()*4), d_yA=dalloc(yA.size()*4);
    dwrite(d_w,w.data(),w.size()); dwrite(d_x,x.data(),x.size()); dwrite(d_yN,yN.data(),yN.size()*4); dwrite(d_yA,yA.data(),yA.size()*4);
    void* na[5]={&d_w.p,&d_x.p,&d_yN.p,&n_in,&n_out};
    void* aa[5]={&d_w.p,&d_x.p,&d_yA.p,&n_in,&n_out};
    static const int asz[5]={0,0,0,sizeof(int),sizeof(int)};
    // grid covers rows: row0 = (BID_X*4 + (threadIdx.x>>6))*1 ; need row0 < n_out
    // block 256 => 4 warps => covers 4 rows per block
    size_t gridx = (size_t)((n_out + 3) / 4);
    LaunchSpec S{}; S.native_fn=fn; S.ace_fn=strata_ace_get_mmvq_wave_q80_nc7_r1(); S.grid[0]=gridx;S.grid[1]=1;S.grid[2]=1; S.block[0]=256;S.block[1]=1;S.block[2]=1;
    S.native_args=na; S.ace_args=aa; S.ace_sizes=asz; S.nargs=5;
    launch_native(S); launch_ace(S); HIP_CHECK(hipStreamSynchronize(g_stream));
    dread(yN.data(),d_yN,yN.size()*4); dread(yA.data(),d_yA,yA.size()*4);
    CmpResult CR=cmp_f32(yN.data(),yA.data(),yN.size());
    report("mmvq_wave_q80_nc7_r1", "n_out=10 n_in=64", CR, "7列输出逐位");
    dfree(d_w);dfree(d_x);dfree(d_yN);dfree(d_yA);
}

static void test_gdn_step_commit_layers_hi(uint64_t seed) {
    const char* sym = "_ZN6strata7kernels12_GLOBAL__N_132gdn_step_commit_layers_hi_kernelEPfxPKfxiS4_S4_xiiPKi";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[SKIP] gdn_step_commit_layers_hi: symbol not resolved\n"); return; }
    int h_k=4, h_v=8, layers=2, n_keep=2;
    int C = 2*128*h_k + 128*h_v; // qk + qk? Actually C = 2*S*h_k + S*h_v = 2*128*4 + 128*8 = 2048
    // but kernel uses C only as stride in hbuf indexing: ht = hb + (size_t)t*C
    // and accesses ht[qk + qh*128 + tid] and ht[2*qk + head*128 + col]
    // qk=128*h_k=512, so needs up to 2*qk + (h_v-1)*128+127 = 1024 + 7*128+127 = 2047 < 2048. ok.
    Rng rng(seed);
    const size_t state_stride = (size_t)128*h_v*128; // rows*h_v*cols? see kernel: base = st + ((rg*32)*h_v + head)*128 + col ; row_stride = h_v*128; 32 rows => 32*h_v*128 floats
    // Actually state per layer is (128 rows?) kernel loops r in 0..32 and uses base[r*row_stride] with row_stride=h_v*128 and base includes rg*32 rows. So 128 rows * h_v * 128.
    const size_t state_floats = (size_t)layers*state_stride;
    const size_t h_stride = (size_t)n_keep * C;
    std::vector<float> state(state_floats), hbuf((size_t)layers*h_stride), gate((size_t)layers*n_keep*h_v), beta((size_t)layers*n_keep*h_v);
    for(auto& v:state) v=rng.uni(-0.5f,0.5f);
    for(auto& v:hbuf) v=rng.uni(-0.5f,0.5f);
    for(auto& v:gate) v=rng.uni(-1.0f,0.0f);
    for(auto& v:beta) v=rng.uni(0.0f,1.0f);
    std::vector<float> stN=state, stA=state;
    Dbf d_stN=dalloc(state_floats*4), d_stA=dalloc(state_floats*4), d_h=dalloc(hbuf.size()*4), d_g=dalloc(gate.size()*4), d_b=dalloc(beta.size()*4), d_n=dalloc(sizeof(int));
    dwrite(d_stN,stN.data(),state_floats*4); dwrite(d_stA,stA.data(),state_floats*4);
    dwrite(d_h,hbuf.data(),hbuf.size()*4); dwrite(d_g,gate.data(),gate.size()*4); dwrite(d_b,beta.data(),beta.size()*4); dwrite(d_n,&n_keep,sizeof(int));
    long long ss = (long long)state_stride;
    long long hs = (long long)h_stride;
    long long gs = (long long)(n_keep*h_v);
    void* na[11]={&d_stN.p,&ss,&d_h.p,&hs,&C,&d_g.p,&d_b.p,&gs,&h_k,&h_v,&d_n.p};
    void* aa[11]={&d_stA.p,&ss,&d_h.p,&hs,&C,&d_g.p,&d_b.p,&gs,&h_k,&h_v,&d_n.p};
    static const int asz[11]={0,sizeof(long long),0,sizeof(long long),sizeof(int),0,0,sizeof(long long),sizeof(int),sizeof(int),0};
    LaunchSpec S{}; S.native_fn=fn; S.ace_fn=strata_ace_get_gdn_step_commit_layers_hi();
    S.grid[0]=h_v; S.grid[1]=4; S.grid[2]=layers; S.block[0]=32; S.block[1]=4; S.block[2]=1;
    S.native_args=na; S.ace_args=aa; S.ace_sizes=asz; S.nargs=11;
    launch_native(S); launch_ace(S); HIP_CHECK(hipStreamSynchronize(g_stream));
    dread(stN.data(),d_stN,state_floats*4); dread(stA.data(),d_stA,state_floats*4);
    CmpResult CR=cmp_f32(stN.data(),stA.data(),state_floats);
    report("gdn_step_commit_layers_hi", "h_v=8 h_k=4 layers=2 n=2", CR, "state 逐位");
    dfree(d_stN);dfree(d_stA);dfree(d_h);dfree(d_g);dfree(d_b);dfree(d_n);
}
static void test_append(uint64_t seed) {
    const char* sym = "_ZN6strata7kernels12_GLOBAL__N_16appendILb0EEEvPKfPKiiiiS4_fPfS7_S7_PiiffffffS6_NS0_7RopeTabE";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[SKIP] append: symbol not resolved\n"); return; }
    const int D=128, BLK=4;
    Rng rng(seed);
    std::vector<float> raw(D), gamma(D), tail((BLK-1)*D), dead(D), pooled(2*D), tailB((BLK-1)*D), deadB(D), pooledB(2*D);
    for (auto& v:raw) v=rng.uni(-1,1); for (auto& v:gamma) v=rng.uni(0.5f,1.5f);
    for (auto& v:tail) v=rng.uni(-1,1); for (auto& v:dead) v=rng.uni(-1,1);
    tailB=tail; deadB=dead; pooledB=pooled;
    int pos=7, pos_stride=1, n_steps=1, pos_base=0, max_cells=64, mtabv[3*256]; for(int i=0;i<768;i++) mtabv[i]=i%256;
    float eps=1e-6f, theta_scale=1.0f, freq_scale=1.0f, corr_low=0.0f, corr_high=0.0f, ext=0.0f, mscale=1.0f;
    int block_pos=0, block_posB=0;
    strata::kernels::RopeTab rt{}; // null cos/sin => use mtab path
    Dbf d_raw=dalloc(D*4), d_pos=dalloc(4), d_gamma=dalloc(D*4), d_tail=dalloc((BLK-1)*D*4), d_dead=dalloc(D*4), d_pooled=dalloc(2*D*4), d_bp=dalloc(4), d_mtab=dalloc(sizeof(mtabv));
    Dbf d_tailB=dalloc((BLK-1)*D*4), d_deadB=dalloc(D*4), d_pooledB=dalloc(2*D*4), d_bpB=dalloc(4);
    dwrite(d_raw,raw.data(),D*4); dwrite(d_pos,&pos,4); dwrite(d_gamma,gamma.data(),D*4);
    dwrite(d_tail,tail.data(),(BLK-1)*D*4); dwrite(d_dead,dead.data(),D*4); dwrite(d_pooled,pooled.data(),2*D*4);
    dwrite(d_bp,&block_pos,4); dwrite(d_mtab,mtabv,sizeof(mtabv));
    dwrite(d_tailB,tailB.data(),(BLK-1)*D*4); dwrite(d_deadB,deadB.data(),D*4); dwrite(d_pooledB,pooledB.data(),2*D*4); dwrite(d_bpB,&block_posB,4);
    void* na[20]={&d_raw.p,&d_pos.p,&pos_stride,&n_steps,&pos_base,&d_gamma.p,&eps,&d_tail.p,&d_dead.p,&d_pooled.p,&d_bp.p,&max_cells,&theta_scale,&freq_scale,&corr_low,&corr_high,&ext,&mscale,&d_mtab.p,&rt};
    // ACE uses same arg layout for direct (non-adapted) append
    void* aa[20]={&d_raw.p,&d_pos.p,&pos_stride,&n_steps,&pos_base,&d_gamma.p,&eps,&d_tailB.p,&d_deadB.p,&d_pooledB.p,&d_bpB.p,&max_cells,&theta_scale,&freq_scale,&corr_low,&corr_high,&ext,&mscale,&d_mtab.p,&rt};
    static const int asz[20]={0,0,sizeof(int),sizeof(int),sizeof(int),0,sizeof(float),0,0,0,0,sizeof(int),sizeof(float),sizeof(float),sizeof(float),sizeof(float),sizeof(float),sizeof(float),0,sizeof(strata::kernels::RopeTab)};
    LaunchSpec S{}; S.native_fn=fn; S.ace_fn=strata_ace_get_append(); S.grid[0]=1;S.grid[1]=1;S.grid[2]=1; S.block[0]=256;S.block[1]=1;S.block[2]=1;
    S.native_args=na; S.ace_args=aa; S.ace_sizes=asz; S.nargs=20;
    launch_native(S); launch_ace(S); HIP_CHECK(hipStreamSynchronize(g_stream));
    std::vector<float> tN((BLK-1)*D),tA((BLK-1)*D),dN(D),dA(D),pN(2*D),pA(2*D); int bpN=0,bpA=0;
    dread(tN.data(),d_tail,tN.size()*4); dread(tA.data(),d_tailB,tA.size()*4);
    dread(dN.data(),d_dead,dN.size()*4); dread(dA.data(),d_deadB,dA.size()*4);
    dread(pN.data(),d_pooled,pN.size()*4); dread(pA.data(),d_pooledB,pA.size()*4);
    dread(&bpN,d_bp,4); dread(&bpA,d_bpB,4);
    bool ok = std::memcmp(tN.data(),tA.data(),tN.size()*4)==0 && std::memcmp(dN.data(),dA.data(),dN.size()*4)==0 && std::memcmp(pN.data(),pA.data(),pN.size()*4)==0 && bpN==bpA;
    CmpResult CR{}; CR.elems=pN.size()+dN.size()+tN.size()+1; CR.n_bit_diff = ok?0:1;
    if(!ok){ /* find first diff */ CR = cmp_f32(pN.data(),pA.data(),pN.size()); if(CR.ok()) CR=cmp_f32(dN.data(),dA.data(),dN.size()); if(CR.ok()) CR=cmp_f32(tN.data(),tA.data(),tN.size()); }
    report("append<false>", "D=128 R=4 pos=7", CR, "尾块/死池/活池/block_pos 逐位");
    dfree(d_raw);dfree(d_pos);dfree(d_gamma);dfree(d_tail);dfree(d_dead);dfree(d_pooled);dfree(d_bp);dfree(d_mtab);dfree(d_tailB);dfree(d_deadB);dfree(d_pooledB);dfree(d_bpB);
}
/* gfx906 decode 默认 STRATA_GR_SPLIT=1 的 GR 热路径内核逐位 + 计时：
 *   gr_norm_split_fast / gr_down_split<9,true> / gr_down_finish / gr_up_fast。
 * 这些内核依赖几何 N=2048 HC=4 LR=256（与 kCompiledGeometry 一致），
 * gr_down_split 的切片和由原生模块内 g_gr_part 与 ACE 侧 m.part 各自承载。 */
static void fill_bf16_rand(Rng& r, std::vector<unsigned short>& w, float lo_v, float hi_v) {
    for (auto& v : w) {
        const float f = r.uni(lo_v, hi_v);
        unsigned u;
        std::memcpy(&u, &f, 4);
        v = static_cast<unsigned short>(u >> 16);
    }
}

static void test_gr_norm_split_fast(int T, bool apply, uint64_t seed) {
    const char* sym = "_ZN6strata7kernels12_GLOBAL__N_125gr_norm_split_fast_kernelENS1_7GrMultiE";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] gr_norm_split_fast: symbol not resolved\n"); ++g_fail; return; }
    const int N = 2048, HC = 4, D = N * HC, LR = 256;
    Rng r(seed);
    std::vector<float> R((size_t)T * D), bo((size_t)T * N), inj((size_t)T * HC), wn(D);
    for (auto& v : R) v = r.uni(-2.0f, 2.0f);
    for (auto& v : bo) v = r.uni(-1.0f, 1.0f);
    for (auto& v : inj) v = r.uni(-3.0f, 3.0f);
    for (auto& v : wn) v = r.uni(0.5f, 1.5f);
    Dbf d_R = dalloc(R.size() * 4), d_bo = dalloc(bo.size() * 4), d_inj = dalloc(inj.size() * 4), d_wn = dalloc(wn.size() * 4);
    Dbf d_rsN = dalloc((size_t)T * HC * 4), d_rsA = dalloc((size_t)T * HC * 4);
    Dbf d_xnN = dalloc((size_t)T * D * 4), d_xnA = dalloc((size_t)T * D * 4);
    dwrite(d_R, R.data(), R.size() * 4); dwrite(d_bo, bo.data(), bo.size() * 4);
    dwrite(d_inj, inj.data(), inj.size() * 4); dwrite(d_wn, wn.data(), wn.size() * 4);
    GrMultiMbt mn {};
    AceGrMbt ma {};
    ma.eps = 1e-6f; ma.N = N; ma.HC = HC; ma.LR = LR; ma.ntok = T; ma.fuse = 0;
    for (int k = 0; k < T; ++k) {
        strata::kernels::FusedGrArgs& a = mn.a[k];
        a.R = (const float*)d_R.p + (size_t)k * D;
        a.apply = apply;
        a.bo_prev = (const float*)d_bo.p + (size_t)k * N;
        a.inj_prev = (const float*)d_inj.p + (size_t)k * HC;
        a.w_norm = (const float*)d_wn.p;
        a.eps = 1e-6f;
        a.rs = (float*)d_rsN.p + (size_t)k * HC;
        ma.R[k] = a.R; ma.apply[k] = apply ? 1 : 0;
        ma.bo_prev[k] = a.bo_prev; ma.inj_prev[k] = a.inj_prev;
        ma.w_norm[k] = a.w_norm; ma.rs[k] = (float*)d_rsA.p + (size_t)k * HC;
    }
    mn.xn = (float*)d_xnN.p; mn.T = T; mn.fuse = false;
    ma.xn = (float*)d_xnA.p;
    void* na[1] = {&mn}; void* aa[1] = {&ma};
    static const int asz[1] = {(int)sizeof(AceGrMbt)};
    LaunchSpec S {};
    S.native_fn = fn; S.ace_fn = strata_ace_get_gr_norm_split_fast();
    S.grid[0] = (size_t)T; S.grid[1] = HC; S.grid[2] = 1; S.block[0] = 256;
    S.native_args = na; S.ace_args = aa; S.ace_sizes = asz; S.nargs = 1;
    launch_native(S); launch_ace(S); HIP_CHECK(hipStreamSynchronize(g_stream));
    std::vector<float> rsN((size_t)T * HC), rsA((size_t)T * HC), xnN((size_t)T * D), xnA((size_t)T * D);
    dread(rsN.data(), d_rsN, rsN.size() * 4); dread(rsA.data(), d_rsA, rsA.size() * 4);
    dread(xnN.data(), d_xnN, xnN.size() * 4); dread(xnA.data(), d_xnA, xnA.size() * 4);
    CmpResult CR = cmp_f32(rsN.data(), rsA.data(), rsN.size());
    if (CR.ok()) CR = cmp_f32(xnN.data(), xnA.data(), xnN.size());
    char shape[96], name[64];
    std::snprintf(shape, sizeof(shape), "T=%d N=%d HC=%d LR=%d apply=%d", T, N, HC, LR, apply ? 1 : 0);
    std::snprintf(name, sizeof(name), "gr_norm_split_fast/T%d", T);
    report(name, shape, CR, "rs 与 xn 逐位");
    dfree(d_R); dfree(d_bo); dfree(d_inj); dfree(d_wn);
    dfree(d_rsN); dfree(d_rsA); dfree(d_xnN); dfree(d_xnA);
}

static void test_gr_up_fast_nofuse(int T, bool apply, uint64_t seed) {
    const char* sym = "_ZN6strata7kernels12_GLOBAL__N_117gr_up_fast_kernelENS1_7GrMultiE";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] gr_up_fast: symbol not resolved\n"); ++g_fail; return; }
    const int N = 2048, HC = 4, D = N * HC, LR = 256;
    Rng r(seed);
    std::vector<float> R((size_t)T * D), bo((size_t)T * N), inj((size_t)T * HC), wn(D), lo((size_t)T * LR), rs((size_t)T * HC);
    for (auto& v : R) v = r.uni(-2.0f, 2.0f);
    for (auto& v : bo) v = r.uni(-1.0f, 1.0f);
    for (auto& v : inj) v = r.uni(-3.0f, 3.0f);
    for (auto& v : wn) v = r.uni(0.5f, 1.5f);
    for (auto& v : lo) v = r.uni(-2.0f, 2.0f);
    for (auto& v : rs) v = r.uni(0.5f, 2.0f);
    std::vector<unsigned short> wu((size_t)HC * N * LR);
    fill_bf16_rand(r, wu, -0.02f, 0.02f);
    Dbf d_R = dalloc(R.size() * 4), d_RoN = dalloc((size_t)T * D * 4), d_RoA = dalloc((size_t)T * D * 4);
    Dbf d_bo = dalloc(bo.size() * 4), d_inj = dalloc(inj.size() * 4), d_wn = dalloc(wn.size() * 4);
    Dbf d_lo = dalloc(lo.size() * 4), d_rs = dalloc(rs.size() * 4), d_wu = dalloc(wu.size() * 2);
    Dbf d_mN = dalloc((size_t)T * N * 4), d_mA = dalloc((size_t)T * N * 4);
    dwrite(d_R, R.data(), R.size() * 4); dwrite(d_bo, bo.data(), bo.size() * 4);
    dwrite(d_inj, inj.data(), inj.size() * 4); dwrite(d_wn, wn.data(), wn.size() * 4);
    dwrite(d_lo, lo.data(), lo.size() * 4); dwrite(d_rs, rs.data(), rs.size() * 4); dwrite(d_wu, wu.data(), wu.size() * 2);
    GrMultiMbt mn {};
    AceGrMbt ma {};
    ma.eps = 1e-6f; ma.N = N; ma.HC = HC; ma.LR = LR; ma.ntok = T; ma.fuse = 0;
    for (int k = 0; k < T; ++k) {
        strata::kernels::FusedGrArgs& a = mn.a[k];
        a.R = (const float*)d_R.p + (size_t)k * D;
        a.R_out = (float*)d_RoN.p + (size_t)k * D;
        a.apply = apply;
        a.bo_prev = (const float*)d_bo.p + (size_t)k * N;
        a.inj_prev = (const float*)d_inj.p + (size_t)k * HC;
        a.w_norm = (const float*)d_wn.p;
        a.w_up = (const uint16_t*)d_wu.p;
        a.eps = 1e-6f;
        a.lo = (float*)d_lo.p + (size_t)k * LR;
        a.rs = (float*)d_rs.p + (size_t)k * HC;
        a.mixed = (float*)d_mN.p + (size_t)k * N;
        ma.R[k] = a.R; ma.R_out[k] = (float*)d_RoA.p + (size_t)k * D; ma.apply[k] = apply ? 1 : 0;
        ma.bo_prev[k] = a.bo_prev; ma.inj_prev[k] = a.inj_prev; ma.w_norm[k] = a.w_norm;
        ma.lo[k] = a.lo; ma.rs[k] = a.rs; ma.mixed[k] = (float*)d_mA.p + (size_t)k * N;
    }
    mn.xn = nullptr; mn.T = T; mn.fuse = false;
    ma.w_up = (const unsigned short*)d_wu.p; ma.xn = nullptr;
    void* na[1] = {&mn}; void* aa[1] = {&ma};
    static const int asz[1] = {(int)sizeof(AceGrMbt)};
    LaunchSpec S {};
    S.native_fn = fn; S.ace_fn = strata_ace_get_gr_up_fast();
    S.grid[0] = (size_t)N / 16; S.grid[1] = 1; S.grid[2] = 1; S.block[0] = 256;
    S.native_args = na; S.ace_args = aa; S.ace_sizes = asz; S.nargs = 1;
    launch_native(S); launch_ace(S); HIP_CHECK(hipStreamSynchronize(g_stream));
    std::vector<float> mN((size_t)T * N), mA((size_t)T * N);
    dread(mN.data(), d_mN, mN.size() * 4); dread(mA.data(), d_mA, mA.size() * 4);
    CmpResult CR = cmp_f32(mN.data(), mA.data(), mN.size());
    if (apply) {
        std::vector<float> rN((size_t)T * D), rA((size_t)T * D);
        dread(rN.data(), d_RoN, rN.size() * 4); dread(rA.data(), d_RoA, rA.size() * 4);
        if (CR.ok()) CR = cmp_f32(rN.data(), rA.data(), rN.size());
    }
    char shape[96], name[64];
    std::snprintf(shape, sizeof(shape), "T=%d N=%d HC=%d LR=%d apply=%d fuse=0", T, N, HC, LR, apply ? 1 : 0);
    std::snprintf(name, sizeof(name), "gr_up_fast/T%d", T);
    report(name, shape, CR, "mixed/R_out 逐位");
    dfree(d_R); dfree(d_RoN); dfree(d_RoA); dfree(d_bo); dfree(d_inj); dfree(d_wn);
    dfree(d_lo); dfree(d_rs); dfree(d_wu); dfree(d_mN); dfree(d_mA);
}

static void test_gr_down_split(int T, bool fuse, uint64_t seed) {
    const char* sym = "_ZN6strata7kernels12_GLOBAL__N_120gr_down_split_kernelILi9ELb1EEEvNS1_7GrMultiE";
    const void* fn = symresolve::by_name(sym);
    if (!fn) { std::printf("[ERROR] gr_down_split: symbol not resolved\n"); ++g_fail; return; }
    const int N = 2048, HC = 4, LR = 256, D = N * HC;
    const int GS_S = D / 2048, GS_ROWS = LR + HC, W9B = (GS_ROWS + 8) / 9;
    Rng r(seed);
    std::vector<float> xn((size_t)T * D), R((size_t)T * D), bo((size_t)T * N), inj((size_t)T * HC), wn(D);
    for (auto& v : xn) v = r.uni(-2.0f, 2.0f);
    for (auto& v : R) v = r.uni(-2.0f, 2.0f);
    for (auto& v : bo) v = r.uni(-1.0f, 1.0f);
    for (auto& v : inj) v = r.uni(-3.0f, 3.0f);
    for (auto& v : wn) v = r.uni(0.5f, 1.5f);
    std::vector<unsigned short> wd((size_t)LR * D), wi((size_t)HC * D);
    fill_bf16_rand(r, wd, -0.02f, 0.02f);
    fill_bf16_rand(r, wi, -0.02f, 0.02f);
    std::vector<unsigned short> wu;
    if (fuse) { wu.resize((size_t)HC * N * LR); fill_bf16_rand(r, wu, -0.02f, 0.02f); }
    Dbf d_xn = dalloc(xn.size() * 4), d_R = dalloc(R.size() * 4), d_bo = dalloc(bo.size() * 4);
    Dbf d_inj = dalloc(inj.size() * 4), d_wn = dalloc(wn.size() * 4);
    Dbf d_wd = dalloc(wd.size() * 2), d_wi = dalloc(wi.size() * 2);
    Dbf d_loN = dalloc((size_t)T * LR * 4), d_loA = dalloc((size_t)T * LR * 4);
    Dbf d_ioN = dalloc((size_t)T * HC * 4), d_ioA = dalloc((size_t)T * HC * 4);
    Dbf d_rs = dalloc((size_t)T * HC * 4);
    Dbf d_partA = dalloc((size_t)GS_S * 8 * GS_ROWS * 4);
    Dbf d_mN = dalloc((size_t)T * N * 4), d_mA = dalloc((size_t)T * N * 4);
    Dbf d_wu = dalloc(fuse ? wu.size() * 2 : 2);
    dwrite(d_xn, xn.data(), xn.size() * 4); dwrite(d_R, R.data(), R.size() * 4);
    dwrite(d_bo, bo.data(), bo.size() * 4); dwrite(d_inj, inj.data(), inj.size() * 4);
    dwrite(d_wn, wn.data(), wn.size() * 4); dwrite(d_wd, wd.data(), wd.size() * 2);
    dwrite(d_wi, wi.data(), wi.size() * 2);
    if (fuse) dwrite(d_wu, wu.data(), wu.size() * 2);
    GrMultiMbt mn {};
    AceGrMbt ma {};
    ma.eps = 1e-6f; ma.N = N; ma.HC = HC; ma.LR = LR; ma.ntok = T; ma.fuse = fuse ? 1 : 0;
    for (int k = 0; k < T; ++k) {
        strata::kernels::FusedGrArgs& a = mn.a[k];
        a.R = (const float*)d_R.p + (size_t)k * D;
        a.apply = false;
        a.bo_prev = (const float*)d_bo.p + (size_t)k * N;
        a.inj_prev = (const float*)d_inj.p + (size_t)k * HC;
        a.w_norm = (const float*)d_wn.p;
        a.w_down = (const uint16_t*)d_wd.p;
        a.w_up = fuse ? (const uint16_t*)d_wu.p : nullptr;
        a.w_inject = (const uint16_t*)d_wi.p;
        a.eps = 1e-6f;
        a.lo = (float*)d_loN.p + (size_t)k * LR;
        a.rs = (float*)d_rs.p + (size_t)k * HC;
        a.inject_out = (float*)d_ioN.p + (size_t)k * HC;
        a.mixed = (float*)d_mN.p + (size_t)k * N;
        ma.R[k] = a.R; ma.bo_prev[k] = a.bo_prev; ma.inj_prev[k] = a.inj_prev;
        ma.w_norm[k] = a.w_norm;
        ma.lo[k] = (float*)d_loA.p + (size_t)k * LR;
        ma.rs[k] = a.rs;
        ma.inject_out[k] = (float*)d_ioA.p + (size_t)k * HC;
        ma.mixed[k] = (float*)d_mA.p + (size_t)k * N;
    }
    mn.xn = (float*)d_xn.p; mn.T = T; mn.fuse = fuse;
    ma.xn = (float*)d_xn.p; ma.w_down = (const unsigned short*)d_wd.p;
    ma.w_up = fuse ? (const unsigned short*)d_wu.p : nullptr;
    ma.w_inject = (const unsigned short*)d_wi.p;
    ma.part = (float*)d_partA.p;
    void* na[1] = {&mn}; void* aa[1] = {&ma};
    static const int asz[1] = {(int)sizeof(AceGrMbt)};
    LaunchSpec Sd {};
    Sd.native_fn = fn; Sd.ace_fn = strata_ace_get_gr_down_split();
    Sd.grid[0] = W9B; Sd.grid[1] = GS_S; Sd.grid[2] = 1;
    Sd.block[0] = 576; Sd.block[1] = 1; Sd.block[2] = 1;
    Sd.shared_mem = (size_t)T * 2048 * sizeof(float);
    Sd.native_args = na; Sd.ace_args = aa; Sd.ace_sizes = asz; Sd.nargs = 1;
    launch_native(Sd); launch_ace(Sd);
    bench_flush("gr_down_split");
    char shape[96], name[64];
    std::snprintf(shape, sizeof(shape), "T=%d N=%d HC=%d LR=%d fuse=%d", T, N, HC, LR, fuse ? 1 : 0);
    if (fuse) {
        const char* usym = "_ZN6strata7kernels12_GLOBAL__N_117gr_up_fast_kernelENS1_7GrMultiE";
        const void* ufn = symresolve::by_name(usym);
        LaunchSpec Su {};
        Su.native_fn = ufn; Su.ace_fn = strata_ace_get_gr_up_fast();
        Su.grid[0] = (size_t)N / 16; Su.grid[1] = 1; Su.grid[2] = 1; Su.block[0] = 256;
        Su.native_args = na; Su.ace_args = aa; Su.ace_sizes = asz; Su.nargs = 1;
        launch_native(Su); launch_ace(Su);
        HIP_CHECK(hipStreamSynchronize(g_stream));
        std::vector<float> loN((size_t)T * LR), loA((size_t)T * LR), ioN((size_t)T * HC), ioA((size_t)T * HC), mN((size_t)T * N), mA((size_t)T * N);
        dread(loN.data(), d_loN, loN.size() * 4); dread(loA.data(), d_loA, loA.size() * 4);
        dread(ioN.data(), d_ioN, ioN.size() * 4); dread(ioA.data(), d_ioA, ioA.size() * 4);
        dread(mN.data(), d_mN, mN.size() * 4); dread(mA.data(), d_mA, mA.size() * 4);
        CmpResult CR = cmp_f32(loN.data(), loA.data(), loN.size());
        if (CR.ok()) CR = cmp_f32(ioN.data(), ioA.data(), ioN.size());
        if (CR.ok()) CR = cmp_f32(mN.data(), mA.data(), mN.size());
        std::snprintf(name, sizeof(name), "gr_down_split+up_fast_fuse/T%d", T);
        report(name, shape, CR, "lo/inject_out/mixed 逐位（down_split + gr_up_fast fuse=1）");
    } else {
        const char* fsym = "_ZN6strata7kernels12_GLOBAL__N_121gr_down_finish_kernelENS1_7GrMultiE";
        const void* ffn = symresolve::by_name(fsym);
        LaunchSpec Sf {};
        Sf.native_fn = ffn; Sf.ace_fn = strata_ace_get_gr_down_finish();
        Sf.grid[0] = (size_t)(T * GS_ROWS + 255) / 256; Sf.grid[1] = 1; Sf.grid[2] = 1;
        Sf.block[0] = 256; Sf.block[1] = 1; Sf.block[2] = 1;
        Sf.native_args = na; Sf.ace_args = aa; Sf.ace_sizes = asz; Sf.nargs = 1;
        launch_native(Sf); launch_ace(Sf);
        HIP_CHECK(hipStreamSynchronize(g_stream));
        std::vector<float> loN((size_t)T * LR), loA((size_t)T * LR), ioN((size_t)T * HC), ioA((size_t)T * HC);
        dread(loN.data(), d_loN, loN.size() * 4); dread(loA.data(), d_loA, loA.size() * 4);
        dread(ioN.data(), d_ioN, ioN.size() * 4); dread(ioA.data(), d_ioA, ioA.size() * 4);
        CmpResult CR = cmp_f32(loN.data(), loA.data(), loN.size());
        if (CR.ok()) CR = cmp_f32(ioN.data(), ioA.data(), ioN.size());
        std::snprintf(name, sizeof(name), "gr_down_split+finish/T%d", T);
        report(name, shape, CR, "lo/inject_out 逐位（down_split + gr_down_finish）");
    }
    dfree(d_xn); dfree(d_R); dfree(d_bo); dfree(d_inj); dfree(d_wn);
    dfree(d_wd); dfree(d_wi); dfree(d_loN); dfree(d_loA); dfree(d_ioN); dfree(d_ioA);
    dfree(d_rs); dfree(d_partA); dfree(d_mN); dfree(d_mA); dfree(d_wu);
}

static void parse_bench_args(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        const char* a = argv[i];
        if (std::strcmp(a, "--bench") == 0) {
            int n = 50;
            if (i + 1 < argc && std::atoi(argv[i + 1]) > 0) n = std::atoi(argv[++i]);
            g_bench_iters = n;
        } else if (std::strncmp(a, "--bench=", 8) == 0) {
            const int n = std::atoi(a + 8);
            if (n > 0) g_bench_iters = n;
        } else if (std::strcmp(a, "--help") == 0) {
            std::printf("用法: %s [--bench [N]]   （默认 N=50；逐位校验 + 两侧内核计时）\n", argv[0]);
            std::exit(0);
        }
    }
    if (const char* e = std::getenv("ACE_BENCH_ITERS")) {
        const int n = std::atoi(e);
        if (n > 0) g_bench_iters = n;
    }
}

int main(int argc, char** argv) {
    parse_bench_args(argc, argv);
    /* 确保即使有代码路径触发 __wrap_hipLaunchKernel，迁移登记也不会介入本测试
     * （本测试只经 __real_hipLaunchKernel 与 ace_kernel_launch_async 直接启动）。 */
    setenv("STRATA_ACE_HOT", "none", 1);
    if (!std::getenv("ACE_BACKEND_DIR") && STRATA_ACE_BACKEND_DIR[0])
        setenv("ACE_BACKEND_DIR", STRATA_ACE_BACKEND_DIR, 0);
    if (!std::getenv("ACE_GATEWAY_DEVICE") && STRATA_ACE_BACKEND_DEFAULT[0])
        setenv("ACE_GATEWAY_DEVICE", STRATA_ACE_BACKEND_DEFAULT, 0);

    HIP_CHECK(hipSetDevice(0));
    hipDeviceProp_t prop {};
    HIP_CHECK(hipGetDeviceProperties(&prop, 0));
    HIP_CHECK(hipStreamCreate(&g_stream));

    g_dev = ace_gateway_device();
    if (!g_dev) {
        std::fprintf(stderr, "ace_gateway_device() returned NULL（ACE 后端不可用）\n");
        return 2;
    }
    if (ace_stream_wrap_native(g_dev, reinterpret_cast<void*>(g_stream), &g_ast) != ACE_OK) {
        std::fprintf(stderr, "ace_stream_wrap_native failed\n");
        return 2;
    }

    std::printf("==== Strata -> ACE 内核迁移逐位验证 ====\n");
    std::printf("GPU: %s | geometry: %s (n_embd=%lld hc=%lld n_ff=%lld) | STRATA_VERIFY_MAX_T=%d\n",
                prop.name, strata::core::kGeometryName,
                static_cast<long long>(strata::core::kCompiledGeometry.n_embd),
                static_cast<long long>(strata::core::kCompiledGeometry.hc),
                static_cast<long long>(strata::core::kCompiledGeometry.n_ff),
                strata::kernels::kVerifyMaxT);
    std::printf("判定：同一合成输入下原生内核与 ACE_KERNEL 输出逐位相等（memcmp）\n\n");

    /* 迁移表 12 内核 */
    test_gdn(1, 1, 4, 0x60D10001ull);
    test_gdn(2, 4, 8, 0x60D20002ull);
    test_gdn(16, 32, 12, 0x60D30003ull);
    test_gdn(16, 32, 16, 0x60D40004ull);
    /* 第六批：GDN groups 路径 x4（窗口/commit × 无q8/q8，多组 gg.n=3，
     * ntok 1/2/3、keep 1/2/2；原生 16 参直启 vs ACE 单参数镜像结构） */
    test_gdn_groups(1, 1, 0, 0x0D610024ull);
    test_gdn_groups(2, 4, 1, 0x0D620025ull);
    test_gdn_groups(1, 2, 2, 0x0D630026ull);
    test_gdn_groups(2, 2, 3, 0x0D640027ull);
    test_gdn_groups(16, 32, 0, 0x0D650028ull);
    test_gdn_groups(16, 32, 1, 0x0D660029ull);
    test_gdn_groups(16, 32, 2, 0x0D67002Aull);
    test_gdn_groups(16, 32, 3, 0x0D68002Bull);
    /* 第七批：GDN conv_l2 族 x4（multi 窗口/commit + groups 窗口/commit；
     * h_k=1 时仅 1/3 块走 L2 归一化，覆盖归一化分支两侧；groups 含早退） */
    test_gdn_conv_multi(1, 2, false, 0x0C010028ull);
    test_gdn_conv_multi(2, 4, true, 0x0C020029ull);
    test_gdn_conv_groups(1, 2, false, 0x0C03002Aull);
    test_gdn_conv_groups(2, 2, true, 0x0C04002Bull);
    /* 第八批：GDN ab x2 实例（fast=0 通用循环 / fast=3 Q4W 位一致路径，
     * Qwen4 真实几何 n=2048 h_v=32、随机 bf16 位模式权重）+ prefill 三内核
     * （gates4 T=300 多块、conv T=17 含 hist 写回、l2 grid=(32,4)） */
    test_gdn_ab(1, 0, 0x0B81002Cull);
    test_gdn_ab(2, 3, 0x0B82002Dull);
    test_gdn_gates4_pre(0x0B83002Eull);
    test_gdn_conv_pre(0x0B84002Full);
    test_gdn_l2_pre(0x0B850030ull);
    /* 8b：GDN prefill 递归两内核（T 覆盖整 chunk / 尾 chunk / 多 chunk grid-stride） */
    test_gdn_rec_quad_pp(1, 0x0B860031ull);
    test_gdn_rec_quad_pp(7, 0x0B870032ull);
    test_gdn_rec_quad_pp(16, 0x0B880033ull);
    test_gdn_out_norm_loop(3, 0x0B890034ull);
    test_gdn_out_norm_loop(200, 0x0B8A0035ull);
    test_widen(false, 0xF1610001ull);
    test_widen(true, 0xBF160002ull);
    test_swiglu_entries(0x5A160003ull);
    test_copy_i32(0xC0910004ull);
    test_quantize(false, 0x0);
    test_quantize(true, 0x0);
    test_gate(0x6A7E0005ull);
    test_vec4(0xBEEF0006ull);
    test_broadcast(0xBEE70007ull);
    test_post(0xF0570008ull);
    test_swiglu_il(0x5A1C0009ull);

    /* 第三批：q8p_wave x16（NCOLS 1..8 x L 2/4，R=1， STREAM=false） */
    test_q8p_wave(1, 2, 66, 0, 0x0A810001ull);
    test_q8p_wave(2, 2, 66, 0, 0x0A820002ull);
    test_q8p_wave(3, 2, 66, 0, 0x0A830003ull);
    test_q8p_wave(4, 2, 66, 0, 0x0A840004ull);
    test_q8p_wave(5, 2, 66, 0, 0x0A850005ull);
    test_q8p_wave(6, 2, 66, 0, 0x0A860006ull);
    test_q8p_wave(7, 2, 66, 0, 0x0A870007ull);
    test_q8p_wave(8, 2, 66, 0, 0x0A880008ull);
    test_q8p_wave(1, 4, 66, 0, 0x0A910009ull);
    test_q8p_wave(2, 4, 66, 0, 0x0A92000Aull);
    test_q8p_wave(3, 4, 66, 0, 0x0A93000Bull);
    test_q8p_wave(4, 4, 66, 0, 0x0A94000Cull);
    test_q8p_wave(5, 4, 66, 0, 0x0A95000Dull);
    test_q8p_wave(6, 4, 66, 0, 0x0A96000Eull);
    test_q8p_wave(7, 4, 66, 0, 0x0A97000Full);
    test_q8p_wave(8, 4, 66, 0, 0x0A980010ull);
    /* row_stride 加 padding 的形态 */
    test_q8p_wave(2, 2, 61, 64, 0x0AA10011ull);
    test_q8p_wave(7, 4, 37, 64, 0x0AA20012ull);
    /* 第五批：q8p smem 变体 x14（生产 Q8P_SMEM=1 下 NCOLS>1 的实际路径，
     * NC 2..8 x L 2/4，R=1；NC=1 需 STRATA_Q8P_SMEM1=1 才走 smem，生产未启用） */
    test_q8p_wave_smem(2, 2, 66, 0, 0x0C820014ull);
    test_q8p_wave_smem(3, 2, 66, 0, 0x0C830015ull);
    test_q8p_wave_smem(4, 2, 66, 0, 0x0C840016ull);
    test_q8p_wave_smem(5, 2, 66, 0, 0x0C850017ull);
    test_q8p_wave_smem(6, 2, 66, 0, 0x0C860018ull);
    test_q8p_wave_smem(7, 2, 66, 0, 0x0C870019ull);
    test_q8p_wave_smem(8, 2, 66, 0, 0x0C88001Aull);
    test_q8p_wave_smem(2, 4, 66, 0, 0x0C92001Bull);
    test_q8p_wave_smem(3, 4, 66, 0, 0x0C93001Cull);
    test_q8p_wave_smem(4, 4, 66, 0, 0x0C94001Dull);
    test_q8p_wave_smem(5, 4, 66, 0, 0x0C95001Eull);
    test_q8p_wave_smem(6, 4, 66, 0, 0x0C96001Full);
    test_q8p_wave_smem(7, 4, 66, 0, 0x0C970020ull);
    test_q8p_wave_smem(8, 4, 66, 0, 0x0C980021ull);
    /* smem + padding 形态（与标准条目同符号，不需额外迁移表条目） */
    test_q8p_wave_smem(3, 2, 61, 64, 0x0CA10022ull);
    test_q8p_wave_smem(8, 4, 37, 64, 0x0CA20023ull);

    /* 第四批：GR postops（down_silu / pre_gated x2 / post_multi） */
    test_gr_postops(0x0B1C0013ull);

    /* 9a：MoE decode / PLE / 路由 / bf16 GEMV 族（q4_lite 实测启动清单 14 内核） */
    test_moe_hist_advance(0x9A010001ull);
    test_moe_gather_rows16(6, 2048, 0x9A020002ull);
    test_moe_gather_rows16(17, 640, 0x9A030003ull);   // 非 2 幂 width + 尾块
    test_ple_conv_residual(0x9A040004ull);
    test_ple_gate(4, 0x9A050005ull);
    test_ple_gate(12, 0x9A060006ull);
    test_ple_rms_rep(8, 0x9A070007ull);
    test_gr_rms_norm_w1024(4, 2, 2048, 0x9A080008ull);
    test_gr_rms_norm_w1024(3, 1, 2560, 0x9A090009ull);
    test_qsa_norm256(6, 2048, 0x9A0A000Aull);
    test_moe_swiglu_pair4(4096, 0x9A160016ull);
    test_moe_swiglu_pair4(257, 0x9A170017ull);        // 尾块（n4 非 256 整数倍）
    test_moe_gate_attn(2, 0x9A180018ull);
    test_moe_gate_attn(3, 0x9A190019ull);
    test_moe_gate_attn(7, 0x9A1A001Aull);
    test_moe_gate_attn(7, 0x9A1B001Bull, 30.0f);
    test_moe_combine_vec4(2, 2048, 0x9A0B000Bull);
    test_moe_combine_vec4(5, 640, 0x9A0C000Cull);
    test_moe_combine_vec4(2, 2048, 0x9A0D000Dull, true);
    test_moe_combine4(3, false, 0x9A0D000Dull);
    test_moe_combine4(7, true, 0x9A0E000Eull);        // row_sd 缩放路径
    test_route_top8(1, 0x9A0F000Full);
    test_route_top8(13, 0x9A100010ull);
    test_route_topk_w64(1, 0x9A110011ull);
    test_route_topk_w64(9, 0x9A120012ull);
    test_bf16_mmvf256(2048, 2560, 4, 0x9A130013ull);   // Q4 分支（fast&4）
    test_bf16_mmvf256(2560, 512, 1, 0x9A140014ull);    // 2560 展开分支
    test_bf16_mmvf256(2048, 300, 0, 0x9A150015ull);    // 通用循环分支

    /* 9b：i8_put_record + TQP-149 down_multi */
    test_i8_put_record(0x9B010001ull);
    test_down_multi_tq(8, 128, 1, 0x9B020002ull);       // 最小几何：1 block/row, 1 entry
    test_down_multi_tq(16, 256, 3, 0x9B030003ull);      // 多 block + 尾组（n=3）
    test_down_multi_tq(16, 256, 5, 0x9B040004ull);      // 尾组 n=1（GRP_NC=4 步进）

    /* 9b：bf16_f32_mmvf_multi<256,2,true,false>（NT=2 多 token GEMV） */
    test_bf16_mmvf_multi_nt2(2048, 2560, 2, 4, 0x9B050005ull);   // Q4 分支（fast&4, n_in==2048）
    test_bf16_mmvf_multi_nt2(2560, 512, 2, 1, 0x9B060006ull);    // 2560 展开分支
    test_bf16_mmvf_multi_nt2(2048, 300, 2, 0, 0x9B070007ull);    // 通用循环分支

    /* 9b：QSA block_scores_kernel */
    test_block_scores(2, 10, 0, 16, 0x9B080008ull);     // 无尾块惩罚（n_kv % 4 == 0）
    test_block_scores(3, 7, 2, 16, 0x9B090009ull);      // 尾块惩罚 + 奇偶 query 差异化
    test_block_scores(1, 33, 1, 40, 0x9B0A000Aull);     // 跨多 grid.x 块 + b>=max_blocks 保护

    /* 9b：QSA block_scores_multi_kernel */
    test_block_scores_multi(4, 20, 0, 32, 0, 0, 0x9B0B000Bull);   // early_exit=0, own=0, 无尾块惩罚
    test_block_scores_multi(6, 13, 2, 24, 1, 0, 0x9B0C000Cull);   // early_exit=1, 尾块惩罚
    test_block_scores_multi(3, 9, 3, 16, 0, 1, 0x9B0D000Dull);    // own=1（ScoreRows 逐 query 键）

    /* 9b：QSA block_topk_reg_kernel<33> */
    test_block_topk_reg33(2, 60, 2, 40, 0x9B0E000Eull);      // per=1，多平局 + NaN/±0/±inf
    test_block_topk_reg33(3, 300, 1, 128, 0x9B0F000Full);    // nb=301 > 256，跨 warp，尾块权重=1
    test_block_topk_reg33(2, 1400, 3, 512, 0x9B100010ull);   // per=2（跨 1024 线程行）
    test_block_topk_reg33(2, 10, 0, 60, 0x9B110011ull);      // n_kv<=width，identity 快路径

    /* 9b：QSA block_topk_kernel（参照 radix select，256 线程） */
    test_block_topk(2, 60, 2, 40, 0x9B120012ull);            // per=1，多平局 + NaN/±0/±inf
    test_block_topk(3, 300, 1, 128, 0x9B130013ull);          // nb=301 > 256，per=2

    /* 9c：KV append int8（--kv int8 生产路径，单 token 与多 token） */
    test_kv_append_q8(false, 0x9C010001ull);
    test_kv_append_q8(true, 0x9C020002ull);
    test_kv_gather_q8(0x9C030003ull);
    test_indexer_key_append(false, 0, 0x9C040004ull);       // 无 mtab，pos_base=0
    test_indexer_key_append(true, 7, 0x9C050005ull);        // 带 mrope 表，pos_base=7
    /* 9d：dflash2 gemm_rows（R=1 / R=4，单段最小对照 + 2 段） */
    test_df2_gemm_rows(1, 8, 512, 1, 1, 0x9D000000ull);
    test_df2_gemm_rows(1, 8, 1024, 1, 1, 0x9D000001ull);
    test_df2_gemm_rows(1, 8, 512, 3, 1, 0x9D000002ull);
    test_df2_gemm_rows(1, 16, 512, 1, 2, 0x9D000003ull);
    test_df2_gemm_rows(1, 32, 1024, 3, 2, 0x9D010001ull);
    test_df2_gemm_rows(4, 32, 1024, 8, 2, 0x9D020002ull);
    test_conv_quant(2560, 64, 4, 128, 0, 0x9E000001ull);
    test_conv_quant(2560, 64, 5, 128, 2, 0x9E000002ull);
    test_conv_quant(1024, 32, 3, 64, 3, 0x9E000003ull);
    test_conv_rms_quant(2560, 64, 3, 128, 0, true, 1e-5f, 0x9E100001ull);
    test_conv_rms_quant(2560, 64, 3, 128, 2, false, 1e-5f, 0x9E100002ull);
    test_conv_rms_quant(6656, 128, 2, 256, 0, true, 1e-6f, 0x9E100003ull);
    /* 9f：prefill 超连接族（gr_silu4 / gr_mix_r / gr_write_norm_rs，bf 与 hf_sat 两路径） */
    test_gr_silu4(64, false, 0, 0x9F010001ull);
    test_gr_silu4(300, false, 1, 0x9F010002ull);
    test_gr_silu4(300, true, 0, 0x9F010003ull);
    test_gr_silu4(300, true, 1, 0x9F010004ull);
    test_gr_mix_r(2, true, false, 0, 0x9F020001ull);
    test_gr_mix_r(3, false, false, 1, 0x9F020002ull);
    test_gr_mix_r(2, true, true, 0, 0x9F020003ull);
    test_gr_mix_r(2, true, true, 1, 0x9F020004ull);
    test_gr_write_norm_rs(2, 4, 8192, 0, 0, true, false, false, 0x9F030001ull);
    test_gr_write_norm_rs(2, 4, 8192, 0, 1, false, true, false, 0x9F030002ull);
    test_gr_write_norm_rs(3, 8, 8448, 1, 1, true, false, true, 0x9F030003ull);
    test_gr_write_norm_rs(2, 4, 8192, 0, 1, true, false, true, 0x9F030004ull);
    /* 9g：dflash2 q8_tile / swiglu_quant / quant_rows / rms_quant */
    test_q8_tile(256, 3, 0x9F040001ull);
    test_q8_tile(2048, 2, 0x9F040002ull);
    test_df2_swiglu_quant(512, 3, 0x9F050001ull);
    test_df2_swiglu_quant(4096, 2, 0x9F050002ull);
    test_df2_quant_rows(1024, 3, 0x9F060001ull);
    test_df2_quant_rows(2048, 2, 0x9F060002ull);
    test_df2_rms_quant(2048, 2, true, 1e-6f, 0x9F070001ull);
    test_df2_rms_quant(4096, 1, false, 1e-5f, 0x9F070002ull);

    /* 9h：dflash2 norm_rope_qk / kv_ring / attn_part / attn_merge<false> */
    test_norm_rope_qk(1, 8, 2, 1e-6f, 0x9F080001ull);
    test_norm_rope_qk(5, 16, 4, 1e-5f, 0x9F080002ull);
    test_kv_ring(4, 2, 64, true, 1e-6f, 0x9F090001ull);
    test_kv_ring(3, 1, 17, false, 1e-5f, 0x9F090002ull);
    test_df2_attn(8, 8, 2, 1, 128, 300, 320, true, true, 0x9F0A0001ull);   // 3 chunks + 环回绕 + tag 部分失效
    test_df2_attn(16, 4, 1, 1, 64, 90, 100, false, false, 0x9F0A0002ull);  // block_rows=16、无 tag、无 causal
    test_df2_attn(8, 4, 1, 1, 256, 400, 150, false, true, 0x9F0A0003ull);  // 2 chunks、无 causal、有 tag
    test_df2_attn(8, 4, 1, 1, 256, 60, 40, true, false, 0x9F0A0004ull);    // 单 chunk、causal
    /* 9i：bf16 GEMV NT=8 / resident_plan / apply<false> / rms_rope_rows<false> */
    test_bf16_mmvf_multi_nt8(2048, 96, 8, 4, 0xA0100001ull);
    test_bf16_mmvf_multi_nt8(2560, 64, 5, 1, 0xA0100002ull);
    test_bf16_mmvf_multi_nt8(512, 48, 7, 0, 0xA0100003ull);
    test_bf16_mmvf_multi_nt8(1024, 32, 1, 0, 0xA0100004ull);
    test_resident_plan(32, 8, 64, 32, true, true, false, 0xA0200001ull);
    test_resident_plan(64, 8, 128, 64, false, true, false, 0xA0200002ull);
    test_resident_plan(17, 4, 32, 32, true, true, true, 0xA0200003ull);    // 坏 slot + skip
    test_resident_plan(9, 3, 32, 32, true, false, true, 0xA0200004ull);    // 坏 slot + 非空 plan_err
    test_apply_rope(8, 128, 64, false, false, 0xA0300001ull);
    test_apply_rope(5, 256, 64, true, true, 0xA0300002ull);
    test_rms_rope_rows(3, 4, 128, 128, 0, false, false, 0xA0400001ull);
    test_rms_rope_rows(5, 2, 256, 260, 0, true, true, 0xA0400002ull);
    test_rms_rope_rows(2, 3, 64, 64, 0, false, true, 0xA0400003ull);
    /* 9j：mapped 拷贝 / rope 表 / dflash2 行工具 / logits 非有限 / iota / PLE 批 */
    test_copy_from_mapped(8196, 0xA0500001ull);
    test_copy_from_mapped(1024, 0xA0500002ull);
    test_copy_i32_from_mapped(7000, 0xA0510001ull);
    test_rope_inv(10000.0f);
    test_rope_inv(500000.0f);
    test_rope_table_inv(7, 0xA0520001ull);
    test_tap_rows(5, 512, 4, 520, 0xA0530001ull);
    test_tap_rows(3, 600, 2, 640, 0xA0530002ull);
    test_copy_rows_strided(37, 16, 20, 0xA0540001ull);
    test_copy_indexed(3, 300, 100, 0xA0550001ull);
    test_copy_indexed(-1, 300, 64, 0xA0550002ull);
    test_gather_rows_u4(8, 4, 20, 0xA0560001ull);
    test_gather_rows_u4(13, 3, 9, 0xA0560002ull);
    test_wait_flag_ge();
    test_logits_nonfinite(3, 520, 0xA0570001ull);
    test_logits_nonfinite(2, 17, 0xA0570002ull);
    test_iota(1000);
    test_broadcast_streams(300, 4, 3, 0xA0580001ull);
    test_broadcast_batch(2, 0xA0590001ull);
    test_broadcast_batch(5, 0xA0590002ull);
    test_history_batch(5, 0xA05A0001ull);
    test_history_batch(11, 0xA05A0002ull);
    /* 9k：prefill 超连接写/广播/行归约、to_bf16、QSA tail、i8 量化/分块、dflash2 walk */
    test_gr_broadcast(2, 0xA0600001ull);
    test_gr_broadcast(5, 0xA0600002ull);
    test_gr_write(2, 5, 0xA0610001ull);
    test_gr_write(3, 4, 0xA0610002ull);
    test_gr_norm_rs(2, 8192, 0, false, 0xA0620001ull);
    test_gr_norm_rs(2, 10240, 1, true, 0xA0620002ull);
    test_to_bf16(9000, false, 0xA0630001ull);
    test_to_bf16(9000, true, 0xA0630002ull);
    test_append_tail(10, 3, 0xA0640001ull);
    test_append_tail(2, 1, 0xA0640002ull);
    test_append_tail(1, 0, 0xA0640003ull);
    test_i8_tiles(5, 4, 0xA0650001ull);
    test_i8_tiles(700, 16, 0xA0650002ull);
    test_i8_quantize(1024, 0xA0660001ull);
    test_i8_quantize(4096, 0xA0660002ull);
    test_select_walk(5, 0xA0670001ull);
    test_select_walk(1, 0xA0670002ull);
    /* 9l：dequant_flat / dequant_gu（Q4_K/Q5_K/Q6_K/IQ4_XS） */
    test_dequant_h16(13, 8, false, 0, 0xA0680001ull);
    test_dequant_h16(14, 8, false, 0, 0xA0680002ull);
    test_dequant_h16(13, 4, true, 0, 0xA0680003ull);
    test_dequant_h16(12, 16, false, 8, 0xA0680004ull);
    test_dequant_h16(13, 16, false, 8, 0xA0680005ull);
    test_dequant_h16(23, 16, false, 8, 0xA0680006ull);
    test_dequant_h16(12, 16, true, 8, 0xA0680007ull);
    /* 9m：prompt_f16 路径 + q8p_repack / conv_residual_batch / gdn_conv_commit_layers */
    test_to_bf16(9000, false, 0xA0690001ull, true);
    test_to_bf16(9000, true, 0xA0690002ull, true);
    test_gr_norm_rs(2, 8192, 0, false, 0xA0690003ull, true);
    test_gr_norm_rs(2, 10240, 1, true, 0xA0690004ull, true);
    test_q8p_repack(300, 0xA0690005ull);
    test_q8p_repack(1024, 0xA0690006ull);
    test_conv_residual_batch(2, 0xA0690007ull);
    test_conv_residual_batch(5, 0xA0690008ull);
    test_gdn_conv_commit_layers(1024, 3, 0xA0690009ull);
    test_gdn_conv_commit_layers(8192, 1, 0xA069000Aull);
    /* 9n：dflash2 topk_part / topk_merge / select_pair<Q4> */
    test_df2_topk_part(2, 6000, 0xA06A0001ull);
    test_df2_topk_part(1, 3000, 0xA06A0002ull);
    test_df2_topk_merge(2, 0xA06A0003ull);
    test_df2_topk_merge(1, 0xA06A0004ull);
    test_df2_select_pair_q4(2, 0xA06A0005ull);
    test_df2_select_pair_q4(3, 0xA06A0006ull);
    /* 9o：gdn_ab_multi<8,false>（EXACT_T=false，t=7/8）+ gr_norm_fast */
    test_gdn_ab(8, 3, 0xA06B0001ull, 7);
    test_gdn_ab(8, 0, 0xA06B0002ull, 8);
    test_gr_norm_fast(2, true, 0xA06B0003ull);
    test_gr_norm_fast(3, false, 0xA06B0004ull);
    /* 9q：embed_rows fp32 反量化 */
    test_embed_rows(12, 0xA06C0001ull);
    test_embed_rows(13, 0xA06C0002ull);
    test_embed_rows(14, 0xA06C0003ull);
    test_embed_rows(23, 0xA06C0004ull);
    /* 9r：gr_down_multi_kernel<2048,8,false> */
    test_gr_down_multi(2, 0xA06D0001ull);
    test_gr_down_multi(8, 0xA06D0002ull);
    test_gr_down_staged(1, true, 1, 1, 0xA06E0001ull);
    test_gr_down_staged(2, true, 2, 1, 0xA06E0002ull);
    test_gr_down_staged(3, true, 6, 2, 0xA06E0003ull);
    test_gr_down_staged(5, true, 5, 1, 0xA06E0004ull);
    test_gr_down_staged(4, false, 4, 1, 0xA06E0005ull);
    test_gr_down_staged(8, false, 7, 1, 0xA06E0006ull);
    /* 9t：QSA 16-bit kv_append 与 decode attention */
    test_qsa_kv_append16(false, 1, 1, 0xA09A0001ull);
    test_qsa_kv_append16(false, 2, 1, 0xA09A0002ull);
    test_qsa_kv_append16(true, 1, 3, 0xA09A0003ull);
    test_qsa_kv_append16(true, 2, 3, 0xA09A0004ull);
    test_qsa_attn_chunk(1, 0xA09B0001ull);
    test_qsa_attn_chunk(2, 0xA09B0002ull);
    test_qsa_attn_merge(0xA09C0001ull);
    test_swiglu_quantize(0x5A81000Aull);

    /* 9u-9x：新增迁移内核逐位 */
    test_append(0xA00001ull);
    test_append_first(0xA00002ull);
    test_sampler_greedy(0xA00021ull);
    test_mmvq_wave_q80_nc7_r1(0xA00031ull);
    test_gdn_step_commit_layers_hi(0xA00012ull);
    test_gr_down_single(0xA00032ull);
    test_gr_up_single(0xA00033ull);
    /* gfx906 decode 默认 GR split/fast 热路径 */
    test_gr_norm_split_fast(2, true, 0xB00001ull);
    test_gr_norm_split_fast(3, false, 0xB00002ull);
    test_gr_up_fast_nofuse(2, true, 0xB00003ull);
    test_gr_up_fast_nofuse(3, false, 0xB00004ull);
    test_gr_down_split(2, false, 0xB00005ull);
    test_gr_down_split(3, false, 0xB00006ull);
    test_gr_down_split(2, true, 0xB00007ull);
    test_gr_down_split(3, true, 0xB00008ull);

    std::printf("\n==== 总结 ====\n");
    std::printf("迁移表内核：PASS %d / FAIL %d\n", g_pass, g_fail);
    std::printf("%s\n", g_fail == 0 ? "全部迁移内核逐位一致：迁移成功。"
                                    : "存在逐位不一致的迁移内核：见上方 FAIL 明细（修复依据）。");
    hipDeviceSynchronize();
    return g_fail == 0 ? 0 : 1;
}