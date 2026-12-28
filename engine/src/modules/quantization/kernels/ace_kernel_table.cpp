// 自动拆分自原 ace_launch.cpp：模块私有 ACE 内核描述符表（无全局注册表）。
#include "ace.h"
#include "ace_runtime.h"
#include "strata/platform/runtime.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/arch_defaults.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/mrope.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <mutex>
#include <string>

#include "strata/ace/kernel_registry.hpp"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <mutex>
#include <string>

ace_kernel_t strata_ace_get_i8b_t12_gu0(void);
ace_kernel_t strata_ace_get_i8b_t12_gu1(void);
ace_kernel_t strata_ace_get_i8b_t13_gu0(void);
ace_kernel_t strata_ace_get_i8b_t13_gu1(void);
ace_kernel_t strata_ace_get_i8b_t14_gu0(void);
ace_kernel_t strata_ace_get_i8b_t14_gu1(void);
ace_kernel_t strata_ace_get_i8b_t23_gu0(void);
ace_kernel_t strata_ace_get_i8b_t23_gu1(void);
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
ace_kernel_t strata_ace_get_dequant_q8_0_packed_h16(void);
ace_kernel_t strata_ace_get_native_swiglu_quantize_q8_1(void);
ace_kernel_t strata_ace_get_swiglu_q8_1_entries(void);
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
ace_kernel_t strata_ace_get_mmvq_wave_q80_nc1_r1(void);
ace_kernel_t strata_ace_get_mmvq_wave_q80_nc2_r1(void);
ace_kernel_t strata_ace_get_mmvq_wave_q80_nc3_r1(void);
ace_kernel_t strata_ace_get_mmvq_wave_q80_nc4_r1(void);
ace_kernel_t strata_ace_get_mmvq_wave_q80_nc5_r1(void);
ace_kernel_t strata_ace_get_mmvq_wave_q80_nc6_r1(void);
ace_kernel_t strata_ace_get_mmvq_wave_q80_nc7_r1(void);
ace_kernel_t strata_ace_get_mmvq_wave_q80_nc8_r1(void);
ace_kernel_t strata_ace_get_i8_tiles(void);
ace_kernel_t strata_ace_get_i8_quantize(void);
ace_kernel_t strata_ace_get_dequant_flat_h16(void);
ace_kernel_t strata_ace_get_dequant_gu_h16(void);
ace_kernel_t strata_ace_get_q8p_repack(void);
ace_kernel_t strata_ace_get_embed_rows(void);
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
ace_kernel_t strata_ace_get_mmvq_dyn_q4_0(void);
ace_kernel_t strata_ace_get_mmvq_dyn_q5_0(void);
ace_kernel_t strata_ace_get_mmvq_dyn_q3_k(void);
ace_kernel_t strata_ace_get_mmvq_dyn_q4_k(void);
ace_kernel_t strata_ace_get_mmvq_dyn_q5_k(void);
ace_kernel_t strata_ace_get_mmvq_dyn_q6_k(void);
ace_kernel_t strata_ace_get_mmvq_dyn_iq4_nl(void);
ace_kernel_t strata_ace_get_mmvq_dyn_iq4_xs(void);
ace_kernel_t strata_ace_get_mmvq_dyn_q2_0(void);
ace_kernel_t strata_ace_get_mmvq_dyn_q5_1(void);
ace_kernel_t strata_ace_get_mmvq_dyn_iq2_xxs(void);
ace_kernel_t strata_ace_get_mmvq_dyn_iq2_xs(void);
ace_kernel_t strata_ace_get_mmvq_dyn_iq3_xxs(void);
ace_kernel_t strata_ace_get_mmvq_dyn_iq1_s(void);
ace_kernel_t strata_ace_get_mmvq_dyn_iq3_s(void);
ace_kernel_t strata_ace_get_mmvq_dyn_iq2_s(void);
ace_kernel_t strata_ace_get_mmvq_dyn_iq1_m(void);
namespace strata { namespace ace { namespace {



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

/* 9 种非 Q8_0 类型的运行时-ncols wave MMVQ：grid=(ceil(n_out/4))，block=256，无共享内存；
 * 第 6 实参 ncols 按值（1..16，与内核 tmp[16] 上限一致）；n_in 须为 32 的倍数
 * （各类型的更细对齐由宿主 validate_shape 先行校验）。 */
int mmvq_dyn_filter(const void*, const size_t grid[3], const size_t block[3],
                    void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !args[1] || !args[2]) return 0;
    if (!*(void* const*)args[0] || !*(void* const*)args[1] || !*(void* const*)args[2]) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    const int n_in = *(const int*)args[3];
    const int n_out = *(const int*)args[4];
    const int ncols = *(const int*)args[5];
    if (n_in <= 0 || n_in % 32 != 0 || n_out <= 0) return 0;
    if (ncols < 1 || ncols > 16) return 0;
    if (grid[0] != (size_t)((n_out + 3) / 4) || grid[1] != 1 || grid[2] != 1) return 0;
    return 1;
}

using strata::kernels::NativeExpertLayout;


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


/* 9l：dequant_flat / dequant_gu —— Q8_0 与生产用到的 K-quant */
static int ace_dequant_ty_ok(int ty) {
    return ty == 8 || ty == 12 || ty == 13 || ty == 14 || ty == 23;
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

    static const int mmvq_dyn_args[6] = {0, 0, 0, (int)sizeof(int), (int)sizeof(int), (int)sizeof(int)};

    static const int swiglu_quantize_args[4] = {0, 0, 0, (int)sizeof(int)};

    static const int swiglu_q8_1_entries_args[6] = {0, 0, 0, 0, (int)sizeof(int), 0};

    static const int i8_expert_args[1] = {(int)sizeof(AceI8Args)};

    static const int i8_tiles_args[4] = {0, 0, (int)sizeof(int), 0};

    static const int i8_quantize_args[3] = {0, 0, (int)sizeof(long long)};

    /* 9l：dequant_flat / dequant_gu */
    static const int dequant_flat_args[4] = {(int)sizeof(int), 0, 0, 0};

    static const int dequant_gu_args[6] = {(int)sizeof(int), 0, 0,
                                           (int)sizeof(long long), 0, 0};

    /* 9m */
    static const int q8p_repack_args[4] = {0, 0, 0, (int)sizeof(size_t)};

    /* 9q */
    static const int embed_rows_args[6] = {(int)sizeof(int), 0, (int)sizeof(size_t),
                                           0, (int)sizeof(long long), 0};

static const AceKernelDesc kDescs[] = {
    { strata_ace_get_i8b_t12_gu0, ACE_DTYPE_FLOAT32, i8_expert_args, 1, adapt_i8b, i8b_expert_filter, true },
    { strata_ace_get_i8b_t12_gu1, ACE_DTYPE_FLOAT32, i8_expert_args, 1, adapt_i8b, i8b_expert_filter, true },
    { strata_ace_get_i8b_t13_gu0, ACE_DTYPE_FLOAT32, i8_expert_args, 1, adapt_i8b, i8b_expert_filter, true },
    { strata_ace_get_i8b_t13_gu1, ACE_DTYPE_FLOAT32, i8_expert_args, 1, adapt_i8b, i8b_expert_filter, true },
    { strata_ace_get_i8b_t14_gu0, ACE_DTYPE_FLOAT32, i8_expert_args, 1, adapt_i8b, i8b_expert_filter, true },
    { strata_ace_get_i8b_t14_gu1, ACE_DTYPE_FLOAT32, i8_expert_args, 1, adapt_i8b, i8b_expert_filter, true },
    { strata_ace_get_i8b_t23_gu0, ACE_DTYPE_FLOAT32, i8_expert_args, 1, adapt_i8b, i8b_expert_filter, true },
    { strata_ace_get_i8b_t23_gu1, ACE_DTYPE_FLOAT32, i8_expert_args, 1, adapt_i8b, i8b_expert_filter, true },
    { strata_ace_get_rdna2_f16_to_f32, ACE_DTYPE_FLOAT32, widen_args, 3, nullptr, nullptr, false },
    { strata_ace_get_rdna2_bf16_to_f32, ACE_DTYPE_FLOAT32, widen_args, 3, nullptr, nullptr, false },
    { strata_ace_get_swiglu_entries, ACE_DTYPE_FLOAT32, swiglu_args, 4, nullptr, nullptr, false },
    { strata_ace_get_copy_i32, ACE_DTYPE_FLOAT32, widen_args, 3, nullptr, nullptr, false },
    { strata_ace_get_quantize_q8_1, ACE_DTYPE_FLOAT32, q8_1_ll_args, 3, nullptr, nullptr, false },
    { strata_ace_get_quantize_q8_1_i32, ACE_DTYPE_FLOAT32, q8_1_i_args, 3, nullptr, nullptr, false },
    { strata_ace_get_gate, ACE_DTYPE_FLOAT32, gate_args, 5, nullptr, nullptr, false },
    { strata_ace_get_sigmoid_scale_rows_vec4, ACE_DTYPE_FLOAT32, vec4_args, 3, nullptr, nullptr, false },
    { strata_ace_get_broadcast, ACE_DTYPE_FLOAT32, ptr3_args, 3, nullptr, broadcast_filter, false },
    { strata_ace_get_post, ACE_DTYPE_FLOAT32, post_args, 7, nullptr, nullptr, false },
    { strata_ace_get_swiglu_il, ACE_DTYPE_FLOAT32, swiglu_il_args, 3, nullptr, swiglu_il_filter, false },
    { strata_ace_get_dequant_q8_0_packed_h16, ACE_DTYPE_FLOAT32, dequant_packed_args, 8, nullptr, nullptr, false },
    { strata_ace_get_native_swiglu_quantize_q8_1, ACE_DTYPE_FLOAT32, swiglu_quantize_args, 4, nullptr, nullptr, false },
    { strata_ace_get_swiglu_q8_1_entries, ACE_DTYPE_FLOAT32, swiglu_q8_1_entries_args, 6, nullptr, swiglu_q8_1_entries_filter, false },
    { strata_ace_get_ace_q8p_wave_nc1_l2, ACE_DTYPE_FLOAT32, q8p_wave_args, 8, nullptr, nullptr, false },
    { strata_ace_get_ace_q8p_wave_nc2_l2, ACE_DTYPE_FLOAT32, q8p_wave_args, 8, nullptr, nullptr, false },
    { strata_ace_get_ace_q8p_wave_nc3_l2, ACE_DTYPE_FLOAT32, q8p_wave_args, 8, nullptr, nullptr, false },
    { strata_ace_get_ace_q8p_wave_nc4_l2, ACE_DTYPE_FLOAT32, q8p_wave_args, 8, nullptr, nullptr, false },
    { strata_ace_get_ace_q8p_wave_nc5_l2, ACE_DTYPE_FLOAT32, q8p_wave_args, 8, nullptr, nullptr, false },
    { strata_ace_get_ace_q8p_wave_nc6_l2, ACE_DTYPE_FLOAT32, q8p_wave_args, 8, nullptr, nullptr, false },
    { strata_ace_get_ace_q8p_wave_nc7_l2, ACE_DTYPE_FLOAT32, q8p_wave_args, 8, nullptr, nullptr, false },
    { strata_ace_get_ace_q8p_wave_nc8_l2, ACE_DTYPE_FLOAT32, q8p_wave_args, 8, nullptr, nullptr, false },
    { strata_ace_get_ace_q8p_wave_nc1_l4, ACE_DTYPE_FLOAT32, q8p_wave_args, 8, nullptr, nullptr, false },
    { strata_ace_get_ace_q8p_wave_nc2_l4, ACE_DTYPE_FLOAT32, q8p_wave_args, 8, nullptr, nullptr, false },
    { strata_ace_get_ace_q8p_wave_nc3_l4, ACE_DTYPE_FLOAT32, q8p_wave_args, 8, nullptr, nullptr, false },
    { strata_ace_get_ace_q8p_wave_nc4_l4, ACE_DTYPE_FLOAT32, q8p_wave_args, 8, nullptr, nullptr, false },
    { strata_ace_get_ace_q8p_wave_nc5_l4, ACE_DTYPE_FLOAT32, q8p_wave_args, 8, nullptr, nullptr, false },
    { strata_ace_get_ace_q8p_wave_nc6_l4, ACE_DTYPE_FLOAT32, q8p_wave_args, 8, nullptr, nullptr, false },
    { strata_ace_get_ace_q8p_wave_nc7_l4, ACE_DTYPE_FLOAT32, q8p_wave_args, 8, nullptr, nullptr, false },
    { strata_ace_get_ace_q8p_wave_nc8_l4, ACE_DTYPE_FLOAT32, q8p_wave_args, 8, nullptr, nullptr, false },
    { strata_ace_get_q8p_smem_nc2_l2, ACE_DTYPE_FLOAT32, q8p_wave_args, 8, nullptr, nullptr, false },
    { strata_ace_get_q8p_smem_nc3_l2, ACE_DTYPE_FLOAT32, q8p_wave_args, 8, nullptr, nullptr, false },
    { strata_ace_get_q8p_smem_nc4_l2, ACE_DTYPE_FLOAT32, q8p_wave_args, 8, nullptr, nullptr, false },
    { strata_ace_get_q8p_smem_nc5_l2, ACE_DTYPE_FLOAT32, q8p_wave_args, 8, nullptr, nullptr, false },
    { strata_ace_get_q8p_smem_nc6_l2, ACE_DTYPE_FLOAT32, q8p_wave_args, 8, nullptr, nullptr, false },
    { strata_ace_get_q8p_smem_nc7_l2, ACE_DTYPE_FLOAT32, q8p_wave_args, 8, nullptr, nullptr, false },
    { strata_ace_get_q8p_smem_nc8_l2, ACE_DTYPE_FLOAT32, q8p_wave_args, 8, nullptr, nullptr, false },
    { strata_ace_get_q8p_smem_nc2_l4, ACE_DTYPE_FLOAT32, q8p_wave_args, 8, nullptr, nullptr, false },
    { strata_ace_get_q8p_smem_nc3_l4, ACE_DTYPE_FLOAT32, q8p_wave_args, 8, nullptr, nullptr, false },
    { strata_ace_get_q8p_smem_nc4_l4, ACE_DTYPE_FLOAT32, q8p_wave_args, 8, nullptr, nullptr, false },
    { strata_ace_get_q8p_smem_nc5_l4, ACE_DTYPE_FLOAT32, q8p_wave_args, 8, nullptr, nullptr, false },
    { strata_ace_get_q8p_smem_nc6_l4, ACE_DTYPE_FLOAT32, q8p_wave_args, 8, nullptr, nullptr, false },
    { strata_ace_get_q8p_smem_nc7_l4, ACE_DTYPE_FLOAT32, q8p_wave_args, 8, nullptr, nullptr, false },
    { strata_ace_get_q8p_smem_nc8_l4, ACE_DTYPE_FLOAT32, q8p_wave_args, 8, nullptr, nullptr, false },
    { strata_ace_get_mmvq_wave_q80_nc1_r1, ACE_DTYPE_FLOAT32, mmvq_wave_q80_args, 5, nullptr, mmvq_wave_q80_filter, false },
    { strata_ace_get_mmvq_wave_q80_nc2_r1, ACE_DTYPE_FLOAT32, mmvq_wave_q80_args, 5, nullptr, mmvq_wave_q80_filter, false },
    { strata_ace_get_mmvq_wave_q80_nc3_r1, ACE_DTYPE_FLOAT32, mmvq_wave_q80_args, 5, nullptr, mmvq_wave_q80_filter, false },
    { strata_ace_get_mmvq_wave_q80_nc4_r1, ACE_DTYPE_FLOAT32, mmvq_wave_q80_args, 5, nullptr, mmvq_wave_q80_filter, false },
    { strata_ace_get_mmvq_wave_q80_nc5_r1, ACE_DTYPE_FLOAT32, mmvq_wave_q80_args, 5, nullptr, mmvq_wave_q80_filter, false },
    { strata_ace_get_mmvq_wave_q80_nc6_r1, ACE_DTYPE_FLOAT32, mmvq_wave_q80_args, 5, nullptr, mmvq_wave_q80_filter, false },
    { strata_ace_get_mmvq_wave_q80_nc7_r1, ACE_DTYPE_FLOAT32, mmvq_wave_q80_args, 5, nullptr, mmvq_wave_q80_filter, false },
    { strata_ace_get_mmvq_wave_q80_nc8_r1, ACE_DTYPE_FLOAT32, mmvq_wave_q80_args, 5, nullptr, mmvq_wave_q80_filter, false },
    { strata_ace_get_i8_tiles, ACE_DTYPE_FLOAT32, i8_tiles_args, 4, nullptr, i8_tiles_filter, false },
    { strata_ace_get_i8_quantize, ACE_DTYPE_FLOAT32, i8_quantize_args, 3, nullptr, i8_quantize_filter, false },
    { strata_ace_get_dequant_flat_h16, ACE_DTYPE_FLOAT32, dequant_flat_args, 4, nullptr, dequant_flat_filter, false },
    { strata_ace_get_dequant_gu_h16, ACE_DTYPE_FLOAT32, dequant_gu_args, 6, nullptr, dequant_gu_filter, false },
    { strata_ace_get_q8p_repack, ACE_DTYPE_FLOAT32, q8p_repack_args, 4, nullptr, q8p_repack_filter, false },
    { strata_ace_get_embed_rows, ACE_DTYPE_FLOAT32, embed_rows_args, 6, nullptr, embed_rows_filter, false },
    { strata_ace_get_i8_t12_gu0_tm2_nr0, ACE_DTYPE_FLOAT32, i8_expert_args, 1, adapt_i8_tm2, i8_expert_filter, true },
    { strata_ace_get_i8_t12_gu0_tm2_nr1, ACE_DTYPE_FLOAT32, i8_expert_args, 1, adapt_i8_tm2, i8_expert_filter, true },
    { strata_ace_get_i8_t12_gu0_tm3_nr0, ACE_DTYPE_FLOAT32, i8_expert_args, 1, adapt_i8_tm3, i8_expert_filter, true },
    { strata_ace_get_i8_t12_gu0_tm3_nr1, ACE_DTYPE_FLOAT32, i8_expert_args, 1, adapt_i8_tm3, i8_expert_filter, true },
    { strata_ace_get_i8_t12_gu0_tm4_nr0, ACE_DTYPE_FLOAT32, i8_expert_args, 1, adapt_i8_tm4, i8_expert_filter, true },
    { strata_ace_get_i8_t12_gu0_tm4_nr1, ACE_DTYPE_FLOAT32, i8_expert_args, 1, adapt_i8_tm4, i8_expert_filter, true },
    { strata_ace_get_i8_t12_gu1_tm2_nr0, ACE_DTYPE_FLOAT32, i8_expert_args, 1, adapt_i8_tm2, i8_expert_filter, true },
    { strata_ace_get_i8_t12_gu1_tm2_nr1, ACE_DTYPE_FLOAT32, i8_expert_args, 1, adapt_i8_tm2, i8_expert_filter, true },
    { strata_ace_get_i8_t12_gu1_tm3_nr0, ACE_DTYPE_FLOAT32, i8_expert_args, 1, adapt_i8_tm3, i8_expert_filter, true },
    { strata_ace_get_i8_t12_gu1_tm3_nr1, ACE_DTYPE_FLOAT32, i8_expert_args, 1, adapt_i8_tm3, i8_expert_filter, true },
    { strata_ace_get_i8_t12_gu1_tm4_nr0, ACE_DTYPE_FLOAT32, i8_expert_args, 1, adapt_i8_tm4, i8_expert_filter, true },
    { strata_ace_get_i8_t12_gu1_tm4_nr1, ACE_DTYPE_FLOAT32, i8_expert_args, 1, adapt_i8_tm4, i8_expert_filter, true },
    { strata_ace_get_i8_t13_gu0_tm2_nr0, ACE_DTYPE_FLOAT32, i8_expert_args, 1, adapt_i8_tm2, i8_expert_filter, true },
    { strata_ace_get_i8_t13_gu0_tm2_nr1, ACE_DTYPE_FLOAT32, i8_expert_args, 1, adapt_i8_tm2, i8_expert_filter, true },
    { strata_ace_get_i8_t13_gu0_tm3_nr0, ACE_DTYPE_FLOAT32, i8_expert_args, 1, adapt_i8_tm3, i8_expert_filter, true },
    { strata_ace_get_i8_t13_gu0_tm3_nr1, ACE_DTYPE_FLOAT32, i8_expert_args, 1, adapt_i8_tm3, i8_expert_filter, true },
    { strata_ace_get_i8_t13_gu0_tm4_nr0, ACE_DTYPE_FLOAT32, i8_expert_args, 1, adapt_i8_tm4, i8_expert_filter, true },
    { strata_ace_get_i8_t13_gu0_tm4_nr1, ACE_DTYPE_FLOAT32, i8_expert_args, 1, adapt_i8_tm4, i8_expert_filter, true },
    { strata_ace_get_i8_t13_gu1_tm2_nr0, ACE_DTYPE_FLOAT32, i8_expert_args, 1, adapt_i8_tm2, i8_expert_filter, true },
    { strata_ace_get_i8_t13_gu1_tm2_nr1, ACE_DTYPE_FLOAT32, i8_expert_args, 1, adapt_i8_tm2, i8_expert_filter, true },
    { strata_ace_get_i8_t13_gu1_tm3_nr0, ACE_DTYPE_FLOAT32, i8_expert_args, 1, adapt_i8_tm3, i8_expert_filter, true },
    { strata_ace_get_i8_t13_gu1_tm3_nr1, ACE_DTYPE_FLOAT32, i8_expert_args, 1, adapt_i8_tm3, i8_expert_filter, true },
    { strata_ace_get_i8_t13_gu1_tm4_nr0, ACE_DTYPE_FLOAT32, i8_expert_args, 1, adapt_i8_tm4, i8_expert_filter, true },
    { strata_ace_get_i8_t13_gu1_tm4_nr1, ACE_DTYPE_FLOAT32, i8_expert_args, 1, adapt_i8_tm4, i8_expert_filter, true },
    { strata_ace_get_i8_t14_gu0_tm2_nr0, ACE_DTYPE_FLOAT32, i8_expert_args, 1, adapt_i8_tm2, i8_expert_filter, true },
    { strata_ace_get_i8_t14_gu0_tm2_nr1, ACE_DTYPE_FLOAT32, i8_expert_args, 1, adapt_i8_tm2, i8_expert_filter, true },
    { strata_ace_get_i8_t14_gu0_tm3_nr0, ACE_DTYPE_FLOAT32, i8_expert_args, 1, adapt_i8_tm3, i8_expert_filter, true },
    { strata_ace_get_i8_t14_gu0_tm3_nr1, ACE_DTYPE_FLOAT32, i8_expert_args, 1, adapt_i8_tm3, i8_expert_filter, true },
    { strata_ace_get_i8_t14_gu0_tm4_nr0, ACE_DTYPE_FLOAT32, i8_expert_args, 1, adapt_i8_tm4, i8_expert_filter, true },
    { strata_ace_get_i8_t14_gu0_tm4_nr1, ACE_DTYPE_FLOAT32, i8_expert_args, 1, adapt_i8_tm4, i8_expert_filter, true },
    { strata_ace_get_i8_t14_gu1_tm2_nr0, ACE_DTYPE_FLOAT32, i8_expert_args, 1, adapt_i8_tm2, i8_expert_filter, true },
    { strata_ace_get_i8_t14_gu1_tm2_nr1, ACE_DTYPE_FLOAT32, i8_expert_args, 1, adapt_i8_tm2, i8_expert_filter, true },
    { strata_ace_get_i8_t14_gu1_tm3_nr0, ACE_DTYPE_FLOAT32, i8_expert_args, 1, adapt_i8_tm3, i8_expert_filter, true },
    { strata_ace_get_i8_t14_gu1_tm3_nr1, ACE_DTYPE_FLOAT32, i8_expert_args, 1, adapt_i8_tm3, i8_expert_filter, true },
    { strata_ace_get_i8_t14_gu1_tm4_nr0, ACE_DTYPE_FLOAT32, i8_expert_args, 1, adapt_i8_tm4, i8_expert_filter, true },
    { strata_ace_get_i8_t14_gu1_tm4_nr1, ACE_DTYPE_FLOAT32, i8_expert_args, 1, adapt_i8_tm4, i8_expert_filter, true },
    { strata_ace_get_i8_t23_gu0_tm2_nr0, ACE_DTYPE_FLOAT32, i8_expert_args, 1, adapt_i8_tm2, i8_expert_filter, true },
    { strata_ace_get_i8_t23_gu0_tm2_nr1, ACE_DTYPE_FLOAT32, i8_expert_args, 1, adapt_i8_tm2, i8_expert_filter, true },
    { strata_ace_get_i8_t23_gu0_tm3_nr0, ACE_DTYPE_FLOAT32, i8_expert_args, 1, adapt_i8_tm3, i8_expert_filter, true },
    { strata_ace_get_i8_t23_gu0_tm3_nr1, ACE_DTYPE_FLOAT32, i8_expert_args, 1, adapt_i8_tm3, i8_expert_filter, true },
    { strata_ace_get_i8_t23_gu0_tm4_nr0, ACE_DTYPE_FLOAT32, i8_expert_args, 1, adapt_i8_tm4, i8_expert_filter, true },
    { strata_ace_get_i8_t23_gu0_tm4_nr1, ACE_DTYPE_FLOAT32, i8_expert_args, 1, adapt_i8_tm4, i8_expert_filter, true },
    { strata_ace_get_i8_t23_gu1_tm2_nr0, ACE_DTYPE_FLOAT32, i8_expert_args, 1, adapt_i8_tm2, i8_expert_filter, true },
    { strata_ace_get_i8_t23_gu1_tm2_nr1, ACE_DTYPE_FLOAT32, i8_expert_args, 1, adapt_i8_tm2, i8_expert_filter, true },
    { strata_ace_get_i8_t23_gu1_tm3_nr0, ACE_DTYPE_FLOAT32, i8_expert_args, 1, adapt_i8_tm3, i8_expert_filter, true },
    { strata_ace_get_i8_t23_gu1_tm3_nr1, ACE_DTYPE_FLOAT32, i8_expert_args, 1, adapt_i8_tm3, i8_expert_filter, true },
    { strata_ace_get_i8_t23_gu1_tm4_nr0, ACE_DTYPE_FLOAT32, i8_expert_args, 1, adapt_i8_tm4, i8_expert_filter, true },
    { strata_ace_get_i8_t23_gu1_tm4_nr1, ACE_DTYPE_FLOAT32, i8_expert_args, 1, adapt_i8_tm4, i8_expert_filter, true },
    { strata_ace_get_mmvq_dyn_q4_0, ACE_DTYPE_FLOAT32, mmvq_dyn_args, 6, nullptr, mmvq_dyn_filter, false },
    { strata_ace_get_mmvq_dyn_q5_0, ACE_DTYPE_FLOAT32, mmvq_dyn_args, 6, nullptr, mmvq_dyn_filter, false },
    { strata_ace_get_mmvq_dyn_q3_k, ACE_DTYPE_FLOAT32, mmvq_dyn_args, 6, nullptr, mmvq_dyn_filter, false },
    { strata_ace_get_mmvq_dyn_q4_k, ACE_DTYPE_FLOAT32, mmvq_dyn_args, 6, nullptr, mmvq_dyn_filter, false },
    { strata_ace_get_mmvq_dyn_q5_k, ACE_DTYPE_FLOAT32, mmvq_dyn_args, 6, nullptr, mmvq_dyn_filter, false },
    { strata_ace_get_mmvq_dyn_q6_k, ACE_DTYPE_FLOAT32, mmvq_dyn_args, 6, nullptr, mmvq_dyn_filter, false },
    { strata_ace_get_mmvq_dyn_iq4_nl, ACE_DTYPE_FLOAT32, mmvq_dyn_args, 6, nullptr, mmvq_dyn_filter, false },
    { strata_ace_get_mmvq_dyn_iq4_xs, ACE_DTYPE_FLOAT32, mmvq_dyn_args, 6, nullptr, mmvq_dyn_filter, false },
    { strata_ace_get_mmvq_dyn_q2_0, ACE_DTYPE_FLOAT32, mmvq_dyn_args, 6, nullptr, mmvq_dyn_filter, false },
    { strata_ace_get_mmvq_dyn_q5_1, ACE_DTYPE_FLOAT32, mmvq_dyn_args, 6, nullptr, mmvq_dyn_filter, false },
    { strata_ace_get_mmvq_dyn_iq2_xxs, ACE_DTYPE_FLOAT32, mmvq_dyn_args, 6, nullptr, mmvq_dyn_filter, false },
    { strata_ace_get_mmvq_dyn_iq2_xs, ACE_DTYPE_FLOAT32, mmvq_dyn_args, 6, nullptr, mmvq_dyn_filter, false },
    { strata_ace_get_mmvq_dyn_iq3_xxs, ACE_DTYPE_FLOAT32, mmvq_dyn_args, 6, nullptr, mmvq_dyn_filter, false },
    { strata_ace_get_mmvq_dyn_iq1_s, ACE_DTYPE_FLOAT32, mmvq_dyn_args, 6, nullptr, mmvq_dyn_filter, false },
    { strata_ace_get_mmvq_dyn_iq3_s, ACE_DTYPE_FLOAT32, mmvq_dyn_args, 6, nullptr, mmvq_dyn_filter, false },
    { strata_ace_get_mmvq_dyn_iq2_s, ACE_DTYPE_FLOAT32, mmvq_dyn_args, 6, nullptr, mmvq_dyn_filter, false },
    { strata_ace_get_mmvq_dyn_iq1_m, ACE_DTYPE_FLOAT32, mmvq_dyn_args, 6, nullptr, mmvq_dyn_filter, false },
};

static const DescKey kKeys[] = {
    { "i8b_kernel", "12,0", 0 },
    { "i8b_kernel", "12,1", 1 },
    { "i8b_kernel", "13,0", 2 },
    { "i8b_kernel", "13,1", 3 },
    { "i8b_kernel", "14,0", 4 },
    { "i8b_kernel", "14,1", 5 },
    { "i8b_kernel", "23,0", 6 },
    { "i8b_kernel", "23,1", 7 },
    { "rdna2_f16_to_f32_kernel", "", 8 },
    { "rdna2_bf16_to_f32_kernel", "", 9 },
    { "swiglu_entries_kernel", "", 10 },
    { "copy_i32_kernel", "", 11 },
    { "quantize_q8_1_kernel", "", 12 },
    { "native_quantize_q8_1_kernel", "", 13 },
    { "gate", "", 14 },
    { "sigmoid_scale_rows_vec4_kernel", "", 15 },
    { "broadcast_kernel", "", 16 },
    { "post", "", 17 },
    { "swiglu_il_kernel", "", 18 },
    { "dequant_q8_0_packed_kernel", "H16,1", 19 },
    { "native_swiglu_quantize_q8_1_kernel", "", 20 },
    { "swiglu_q8_1_entries_kernel", "", 21 },
    { "native_q8_0_packed_wave_kernel", "1,1,2,0", 22 },
    { "native_q8_0_packed_wave_kernel", "2,1,2,0", 23 },
    { "native_q8_0_packed_wave_kernel", "3,1,2,0", 24 },
    { "native_q8_0_packed_wave_kernel", "4,1,2,0", 25 },
    { "native_q8_0_packed_wave_kernel", "5,1,2,0", 26 },
    { "native_q8_0_packed_wave_kernel", "6,1,2,0", 27 },
    { "native_q8_0_packed_wave_kernel", "7,1,2,0", 28 },
    { "native_q8_0_packed_wave_kernel", "8,1,2,0", 29 },
    { "native_q8_0_packed_wave_kernel", "1,1,4,0", 30 },
    { "native_q8_0_packed_wave_kernel", "2,1,4,0", 31 },
    { "native_q8_0_packed_wave_kernel", "3,1,4,0", 32 },
    { "native_q8_0_packed_wave_kernel", "4,1,4,0", 33 },
    { "native_q8_0_packed_wave_kernel", "5,1,4,0", 34 },
    { "native_q8_0_packed_wave_kernel", "6,1,4,0", 35 },
    { "native_q8_0_packed_wave_kernel", "7,1,4,0", 36 },
    { "native_q8_0_packed_wave_kernel", "8,1,4,0", 37 },
    { "native_q8_0_packed_wave_smem_kernel", "2,1,2", 38 },
    { "native_q8_0_packed_wave_smem_kernel", "3,1,2", 39 },
    { "native_q8_0_packed_wave_smem_kernel", "4,1,2", 40 },
    { "native_q8_0_packed_wave_smem_kernel", "5,1,2", 41 },
    { "native_q8_0_packed_wave_smem_kernel", "6,1,2", 42 },
    { "native_q8_0_packed_wave_smem_kernel", "7,1,2", 43 },
    { "native_q8_0_packed_wave_smem_kernel", "8,1,2", 44 },
    { "native_q8_0_packed_wave_smem_kernel", "2,1,4", 45 },
    { "native_q8_0_packed_wave_smem_kernel", "3,1,4", 46 },
    { "native_q8_0_packed_wave_smem_kernel", "4,1,4", 47 },
    { "native_q8_0_packed_wave_smem_kernel", "5,1,4", 48 },
    { "native_q8_0_packed_wave_smem_kernel", "6,1,4", 49 },
    { "native_q8_0_packed_wave_smem_kernel", "7,1,4", 50 },
    { "native_q8_0_packed_wave_smem_kernel", "8,1,4", 51 },
    { "native_mmvq_wave_kernel", "SmallTraits<Q80Block,8>,1,1", 52 },
    { "native_mmvq_wave_kernel", "SmallTraits<Q80Block,8>,2,1", 53 },
    { "native_mmvq_wave_kernel", "SmallTraits<Q80Block,8>,3,1", 54 },
    { "native_mmvq_wave_kernel", "SmallTraits<Q80Block,8>,4,1", 55 },
    { "native_mmvq_wave_kernel", "SmallTraits<Q80Block,8>,5,1", 56 },
    { "native_mmvq_wave_kernel", "SmallTraits<Q80Block,8>,6,1", 57 },
    { "native_mmvq_wave_kernel", "SmallTraits<Q80Block,8>,7,1", 58 },
    { "native_mmvq_wave_kernel", "SmallTraits<Q80Block,8>,8,1", 59 },
    { "i8_tiles_kernel", "", 60 },
    { "i8_quantize_kernel", "", 61 },
    { "dequant_flat_kernel", "__half", 62 },
    { "dequant_gu_kernel", "", 63 },
    { "q8p_repack_kernel", "", 64 },
    { "embed_rows_kernel", "", 65 },
    { "i8_kernel", "12,0,2,0,0", 66 },
    { "i8_kernel", "12,0,2,1,0", 67 },
    { "i8_kernel", "12,0,3,0,0", 68 },
    { "i8_kernel", "12,0,3,1,0", 69 },
    { "i8_kernel", "12,0,4,0,0", 70 },
    { "i8_kernel", "12,0,4,1,0", 71 },
    { "i8_kernel", "12,1,2,0,0", 72 },
    { "i8_kernel", "12,1,2,1,0", 73 },
    { "i8_kernel", "12,1,3,0,0", 74 },
    { "i8_kernel", "12,1,3,1,0", 75 },
    { "i8_kernel", "12,1,4,0,0", 76 },
    { "i8_kernel", "12,1,4,1,0", 77 },
    { "i8_kernel", "13,0,2,0,0", 78 },
    { "i8_kernel", "13,0,2,1,0", 79 },
    { "i8_kernel", "13,0,3,0,0", 80 },
    { "i8_kernel", "13,0,3,1,0", 81 },
    { "i8_kernel", "13,0,4,0,0", 82 },
    { "i8_kernel", "13,0,4,1,0", 83 },
    { "i8_kernel", "13,1,2,0,0", 84 },
    { "i8_kernel", "13,1,2,1,0", 85 },
    { "i8_kernel", "13,1,3,0,0", 86 },
    { "i8_kernel", "13,1,3,1,0", 87 },
    { "i8_kernel", "13,1,4,0,0", 88 },
    { "i8_kernel", "13,1,4,1,0", 89 },
    { "i8_kernel", "14,0,2,0,0", 90 },
    { "i8_kernel", "14,0,2,1,0", 91 },
    { "i8_kernel", "14,0,3,0,0", 92 },
    { "i8_kernel", "14,0,3,1,0", 93 },
    { "i8_kernel", "14,0,4,0,0", 94 },
    { "i8_kernel", "14,0,4,1,0", 95 },
    { "i8_kernel", "14,1,2,0,0", 96 },
    { "i8_kernel", "14,1,2,1,0", 97 },
    { "i8_kernel", "14,1,3,0,0", 98 },
    { "i8_kernel", "14,1,3,1,0", 99 },
    { "i8_kernel", "14,1,4,0,0", 100 },
    { "i8_kernel", "14,1,4,1,0", 101 },
    { "i8_kernel", "23,0,2,0,0", 102 },
    { "i8_kernel", "23,0,2,1,0", 103 },
    { "i8_kernel", "23,0,3,0,0", 104 },
    { "i8_kernel", "23,0,3,1,0", 105 },
    { "i8_kernel", "23,0,4,0,0", 106 },
    { "i8_kernel", "23,0,4,1,0", 107 },
    { "i8_kernel", "23,1,2,0,0", 108 },
    { "i8_kernel", "23,1,2,1,0", 109 },
    { "i8_kernel", "23,1,3,0,0", 110 },
    { "i8_kernel", "23,1,3,1,0", 111 },
    { "i8_kernel", "23,1,4,0,0", 112 },
    { "i8_kernel", "23,1,4,1,0", 113 },
    { "native_mmvq_dyn_kernel", "2", 114 },
    { "native_mmvq_dyn_kernel", "6", 115 },
    { "native_mmvq_dyn_kernel", "11", 116 },
    { "native_mmvq_dyn_kernel", "12", 117 },
    { "native_mmvq_dyn_kernel", "13", 118 },
    { "native_mmvq_dyn_kernel", "14", 119 },
    { "native_mmvq_dyn_kernel", "20", 120 },
    { "native_mmvq_dyn_kernel", "23", 121 },
    { "native_mmvq_dyn_kernel", "42", 122 },
    { "native_mmvq_dyn_kernel", "7", 123 },
    { "native_mmvq_dyn_kernel", "16", 124 },
    { "native_mmvq_dyn_kernel", "17", 125 },
    { "native_mmvq_dyn_kernel", "18", 126 },
    { "native_mmvq_dyn_kernel", "19", 127 },
    { "native_mmvq_dyn_kernel", "21", 128 },
    { "native_mmvq_dyn_kernel", "22", 129 },
    { "native_mmvq_dyn_kernel", "29", 130 },
};

}  // namespace

extern "C" const void* strata_ace_module_lookup_quantization(const char* base, const char* tkey) {
    static strata_ace_kernel_table_t table = {
        kDescs, (int)(sizeof(kDescs) / sizeof(kDescs[0])),
        kKeys, (int)(sizeof(kKeys) / sizeof(kKeys[0])),
        "quantization",
    };
    static std::once_flag once;
    return strata_ace_table_lookup_lazy(&table, &once, base, tkey);
}

} } // namespace strata::ace
