// src/prefill/moe_p1a.cu - see moe_p1a.hpp.  gfx11 device code; the engine takes it on gfx1151 only, behind STRATA_PF_P1A=1.
//
// The routed experts' prompt pass on the F16 matrix cores with F16 activations and H, the weight codes in registers
// (gufo's RoutedPairF16Kernel / RoutedDownF16Kernel), on fused::group's tables and the native blobs:
//   gate/up (Q4_K, Q5_K) + SwiGLU -> H as F16 rows [routed row][n_ff]
//   down (Q5_1, Q8_0) of that H -> the routed rows' outputs as F16 [routed row][n_embd] (what moe_combine16 reads)
// What differs from moe_f16_kq.cu (gufo's older RoutedF16GEMMKernel): the activations are the FP16 rows of the layer's input
// (mixed_h), not int8 per 32; H is F16, not int8; each lane decodes only the K16 half of its row that the WMMA reads from it
// and v_permlanex16 hands over the other half; the codes stay in registers and the activations are the only LDS stage;
// a work item is 128 rows of one expert (two of fused::group's 64-row tiles).  The kernels are the harness's
// (tools/hip/strix_bench/k_moe_p1a.cu) line for line except the work-item decode and the blob / geometry arguments;
// MD / WPE / FL are the harness's knobs, the engine instantiates MD 0, WPE 0.
//
// Adapted from gufo 07e1191f36885c144b34566aac8eaa9777d8fa78: src/models/qwen38_flash_next/kernels/rocm/kernels.hip.cpp
// (RoutedPairF16Kernel, RoutedDownF16Kernel, CodesToHalves, SwapHalves, GatherBit, SpreadHighBits).
// MIT License
// Copyright (c) 2026 gufo contributors
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#include "strata/platform/runtime.hpp"
#include "strata/ace/kernel_refs.hpp"
#include "strata/quant/host_blocks.hpp"
#include "moe_p1a.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/quant/types.hpp"   // the type ids (GGUF's numbers, the same as ggml's): Strata's own table, no ggml.h

#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace strata::prefill::fused::p1a {
namespace {

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__)
#define P1A_DEVICE 1
#else
#define P1A_DEVICE 0
#endif

using v16h = __attribute__((__vector_size__(16 * sizeof(_Float16)))) _Float16;
using v8f = __attribute__((__vector_size__(8 * sizeof(float)))) float;
using v8u = __attribute__((__vector_size__(32))) uint32_t;

constexpr uint32_t kHalfMagic = 0x64646464U;   // the high bytes of 1024.0 as F16
constexpr int kQ4K = (int) strata::quant::Type::Q4_K, kQ5K = (int) strata::quant::Type::Q5_K, kQ51 = (int) strata::quant::Type::Q5_1, kQ80 = (int) strata::quant::Type::Q8_0;



// rows of expert e: [off[e], off[e + 1]); token of row r: src[r]; the outputs go to row r.
// MD (--set p1a_mode=N, timing only, the output is wrong): 0 the kernel; 1 no WMMA (a cheap op consumes A and B); 2 no dequant (A = the raw
// codes); 3 no global activation loads (zeros staged); 5 no global weight loads (codes from registers).
// WPE (--set p1a_wpe=N): the compiler's waves-per-SIMD floor (VGPR cap 1536 / N); 0 = the compiler's choice.
// FL (bit 0 --set p1a_il=1, bit 1 --set p1a_db=1), both kernels, MD 0 only:
//   IL: token tiles in pairs j, j + 1: both B fragments read, then lo j, lo j+1, hi j, hi j+1 (two independent accumulators back to back
//       instead of the dependent lo -> hi pair on one); an odd last live tile also computes its (zero, unused) neighbour.
//   DB: two activation stage buffers in LDS, one barrier per stage instead of two (the stage written next was last read two stages ago,
//       behind the barrier after this stage's commit). No +1 padding: column XOR (row << 2) instead, so 2 x 16 KB = 32 KB a block.



// down: x = H rows [routed row][k]; the outputs to the same rows, F16 [routed row][m]
// MD, WPE, FL as for pair_kernel; BKT (--set p1a_dbk=4): K blocks of 32 a stage


}  // namespace

static_assert(kMoeFF % 64 == 0 && kMoeEmbd % 256 == 0 && kMoeEmbd % 128 == 0 && kMoeFF % 32 == 0, "Path A's tile and stage sizes");

bool takes(int gu_type, int d_type, bool l2) {
    if (gu_type == kQ4K && d_type == kQ51) return true;
    return l2 && (gu_type == kQ4K || gu_type == kQ5K) && (d_type == kQ51 || d_type == kQ80);
}

inline bool p1a_fast_flags() {
    static const int env = [] {
        if (const char* p = std::getenv("STRATA_PF_P1A_PLAIN"); p != nullptr && p[0] == '1') return 0;
        if (const char* f = std::getenv("STRATA_PF_P1A_FL3"); f != nullptr && f[0] != '\0') return f[0] == '1' ? 1 : 0;
        return -1;
    }();
    if (env >= 0) return env == 1;
    // FL=3 (IL+DB, 32 KB LDS) wins on discrete gfx1100/1101/1102 (54..96 CUs), whereas 40-CU Strix Halo (gfx1151)
    // measured ~2.5% faster with FL=0 (16 KB LDS, 2x wave occupancy) at 0.000000e+00 KL.
    static int arch_fl3[64] = {};
    int dev = 0;
    if (strata::rt::get_device(&dev) != strata::rt::Ok || dev < 0 || dev >= 64) return false;
    if (arch_fl3[dev] == 0) {
        strata::rt::DeviceProps prop{};
        arch_fl3[dev] = (strata::rt::get_device_properties(&prop, dev) == strata::rt::Ok &&
                         !prop.integrated && strata::kernels::gfx_arch_is_discrete_rdna3(prop.gcnArchName)) ? 2 : 1;
    }
    return arch_fl3[dev] == 2;
}

void gate_up(const Batch& b, const NativeGeom& g, const int32_t* ts, const int2* tiles, const int32_t* off, int64_t work_bound,
             const void* x16, const int32_t* src, void* h16, strata::rt::Stream s) {
    const strata::rt::Dim3 grid((unsigned) (kMoeFF / 64), (unsigned) std::max<int64_t>(1, work_bound));
    const bool fast = p1a_fast_flags();   // FL = 3: IL (interleaved dual-tile accumulators) + DB (XOR-swizzled double-buffered 32 KB LDS)
    if (g.gu_type == kQ5K) {
        if (fast)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("pair_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(s), b, g, ts, tiles, (const __half*) x16, off, src, (__half*) h16, kMoeFF, kMoeEmbd);
        else  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("pair_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(s), b, g, ts, tiles, (const __half*) x16, off, src, (__half*) h16, kMoeFF, kMoeEmbd);
    } else {
        if (fast)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("pair_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(s), b, g, ts, tiles, (const __half*) x16, off, src, (__half*) h16, kMoeFF, kMoeEmbd);
        else  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("pair_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(s), b, g, ts, tiles, (const __half*) x16, off, src, (__half*) h16, kMoeFF, kMoeEmbd);
    }
}

void down(const Batch& b, const NativeGeom& g, const int32_t* ts, const int2* tiles, const int32_t* off, int64_t work_bound,
          const void* h16, void* d16, strata::rt::Stream s) {
    const strata::rt::Dim3 grid((unsigned) ((kMoeEmbd + 127) / 128), (unsigned) std::max<int64_t>(1, work_bound));
    const bool fast = p1a_fast_flags();
    if (g.d_type == kQ80) {
        if (fast)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("down_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(s), b, g, ts, tiles, (const __half*) h16, off, (__half*) d16, kMoeEmbd, kMoeFF);
        else  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("down_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(s), b, g, ts, tiles, (const __half*) h16, off, (__half*) d16, kMoeEmbd, kMoeFF);
    } else {
        if (fast)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("down_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(s), b, g, ts, tiles, (const __half*) h16, off, (__half*) d16, kMoeEmbd, kMoeFF);
        else  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("down_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(s), b, g, ts, tiles, (const __half*) h16, off, (__half*) d16, kMoeEmbd, kMoeFF);
    }
}

}  // namespace strata::prefill::fused::p1a
