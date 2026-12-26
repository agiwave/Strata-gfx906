
// ---- begin inlined engine/src/backends/cuda/native_bf16.cuh ----
#pragma once
#include "strata/platform/runtime.hpp"
#include "strata/ace/kernel_refs.hpp"
#include "strata/quant/host_blocks.hpp"
#include "strata/memory/kv_format.hpp"
namespace strata::kv16 {
using memory::KvFormat;



// Keep v3's FP16 MMA instruction and accumulator order for both 16-bit caches.

}

// ---- end inlined engine/src/backends/cuda/native_bf16.cuh ----

#include "strata/core/dispatch_stats.hpp"
// src/kernels/cuda/qsa_prompt_attn.cu - see include/strata/kernels/qsa_prompt_attn.hpp.
#include "strata/core/emulate.hpp"
#include "strata/core/sm120_series.hpp"
#include "strata/core/defaults_026.hpp"
#include "strata/core/sm75_series.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/halo_env.hpp"
#include "strata/core/gfx12_platform_defaults.hpp"
#include "strata/core/q4_arch_switch.hpp"
#include "strata/core/q4_opt.hpp"
#include "strata/host/schedule_scope.hpp"
#include "strata/core/r9700_q4_pf.hpp"
#include <cstdlib>
#include <cstring>
#include "strata/kernels/qsa_prompt_attn.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/pdl.hpp"
#define STRATA_Q81_FASTMATH_DIV
#include <algorithm>
#include <cmath>

#include <atomic>
#include <cstdio>
#include <vector>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <type_traits>

// The gfx12 matrix-core prompt attention (STRATA_HIP_WMMA) with nothing set: on in a Linux build (kGfx12PromptDefaultsOn), and on Windows too in the
// HIP Qwen4-35B-A3B (q4_lite) build.  Measured on a Windows R9700, b1 tree, 3 rounds: Ultra 4K / 16K prompts 2,099 / 2,257 -> 2,501 / 3,039 tok/s,
// Balanced 2,264 / 2,407 -> 2,681 / 3,190, decode unchanged; golden (36 probes, 5,760 tokens vs BF16) within the WMMA margins (R9700-DEC, 2026-12-16).
// STRATA_HIP_WMMA=0 still turns it off.  Every other build reads kGfx12PromptDefaultsOn as before.
#define STRATA_PA_GFX12_DEFAULT strata::core::kGfx12PromptDefaultsOn

// The Volta (sm_70) prompt-attention kernels (m8n8k4, further down) are compiled into the experimental CUDA build
// (STRATA_EXPERIMENTAL_SM60) and into strata-q4-lite's packages that carry an sm_70 image (its CMake defines
// STRATA_PA_VOLTA_KERNELS for this file alone).  Without them an sm_70 card has no kernel here: m16n8k8 / m16n8k16 are
// sm_75+ and compile to a trap, so the host must not launch them (qsa_prompt_attn_batch returns false below sm_75).

namespace strata::kernels {
namespace {

constexpr int HD = 256;           // head_dim
constexpr int G = strata::core::kCompiledGeometry.n_head / strata::core::kCompiledGeometry.n_head_kv;   // query heads per KV head (12 for Flash-Next); the tiles pad the rows to 16, so G <= 16
static_assert(G >= 1 && G <= 16, "qsa_prompt_attn: query heads per KV head must be 1..16 (one M16 tile)");
static_assert(HD == strata::core::kCompiledGeometry.head_dim && G == strata::core::kCompiledGeometry.n_head / strata::core::kCompiledGeometry.n_head_kv, "qsa_prompt_attn is compiled for core/geometry.hpp");
#ifndef D1_CH
#define D1_CH 32
#endif
constexpr int CH = D1_CH;         // cells per chunk
constexpr int THREADS = 128;      // 4 warps: scores by cell (8 each), p.v by dimension (64 each = one int8 scale group)
constexpr int QS = HD + 8;        // q row stride in halves (bank-conflict-free fragment loads)

// The MMA below needs sm_75 or newer (Turing runs it as two k=8 steps); cp.async needs sm_80. Builds for pre-sm_75
// cards compile the MMA to a trap; qsa_prompt_attn_batch refuses such a device at run time, so the old kernel runs
// there.  Turing compiles cp_async16 to a trap as well and takes the v1 kernel instead of launch_i8.
#define STRATA_PA_SM80 0

// m16n8k16 with f16 inputs needs sm_80.  Turing (sm_75) has m16n8k8 with the SAME A/B/C register mapping, so the
// k=16 step is two k=8 steps on the fragments as they are already laid out: a[0]/a[1] are rows gid/gid+8 at k columns
// 2*tig..2*tig+1 (b[0]'s k rows), a[2]/a[3] the same rows at k columns 2*tig+8..2*tig+9 (b[1]'s k rows).  The
// products then add into the same FP32 C registers in the order hi-part-0, hi-part-1, which is the order the k16
// instruction accumulates in as well - but the sum now rounds twice, so the two paths do not agree bit for bit.


// Two int8 codes (low byte first) as an exact half2: 1024 + (c + 128) built in the mantissa, minus 1152.




// KV_MODE 1: int8 codes + fp16 scale per 64 values. KV_MODE 0: fp16 values (scales 1).
// KV_MODE 3 (hybrid K8V4): K as mode 1, V as mode 0 - the row's q4_0 blocks are dequantized to fp16 at
// gather, so everything downstream of the load is the mode-0 V path; the caller un-rotates the output.
// KV_MODE 4 (Q4_0 K and V, `--kv q4_0`): mode 1 with a scale per 32 values - each q4_0 block's codes enter as exact
// int8 (code - 8) and its fp16 scale is applied in FP32, as mode 1's are; the caller rotates q and un-rotates the
// output (kv_q4.hpp).
// KV_MODE 5 (`--kv fp8`, kv_fp8.hpp; lane Q4-KV): mode 0's shared-memory layout (fp16 K and V rows, scales 1) filled at the gather
// from E4M3 bytes x the group's fp16 scale; everything after the gather is mode 0's.


template <int KV_MODE, bool PF = false>
struct Smem {
    using KElem = typename std::conditional<KV_MODE == 0 || KV_MODE == 5, __half, int8_t>::type;
    using VElem = typename std::conditional<KV_MODE == 1 || KV_MODE == 4, int8_t, __half>::type;
    static constexpr int KROW = (KV_MODE == 0 || KV_MODE == 5) ? HD + 8 : HD + 16;   // elements; 16-byte aligned rows, banks spread
    static constexpr int VROW = (KV_MODE == 1 || KV_MODE == 4) ? HD + 16 : HD + 8;
    static constexpr int NG = KV_MODE == 4 ? HD / QK4_0 : 4;      // scale groups per row (q4_0: 8 of 32, else 4 of 64)
    __half qh[16][QS];
    __half ql[16][QS];
    // int8 K/V (mode 1): K is read only by the scores and V only by p.v, so they share one buffer - V is stored over K
    // after the scores (prompt_attn_kernel).  37.9 -> 29.2 KB: two blocks fit an SM's 64 KB on Turing instead of one.
    struct Rows { KElem k[CH][KROW]; VElem v[CH][VROW]; };
    struct SharedRows { union { KElem k[CH][KROW]; VElem v[CH][VROW]; }; };
    typename std::conditional<KV_MODE == 1 && PF, SharedRows, Rows>::type kv;
    float ks[CH][NG];
    float vs[CH][NG];
    float s[16][CH + 1];
    float qmax[THREADS / 32];
    float alpha[16];
    float lsum[16];
    float mrow[16];
    long long row[CH];
};



// ---- v2 (int8 KV): warp w owns dims [64w, 64w+64) for both q.k and p.v, which is also int8 scale group w. So a
// warp needs only its own 64-byte slice of each K and V row: it gathers it itself with cp.async into its own
// double-buffered stage while it computes the previous chunk, and q stays in registers. Only the q.k partial sums
// (one per dim group) cross warps, and they are added in a fixed order: the result is deterministic.
constexpr int CH2 = 32;

struct Smem2 {
    int8_t kv[2][4][2][CH2][64];   // stage, warp, K/V, cell, 64 dims in 16-byte pieces XOR-swizzled by the cell
    float sc[2][4][2][CH2];        // stage, warp, K/V scale of the cell for the warp's group
    float part[4][16][CH2 + 1];    // q.k per dim group
    float p[16][CH2 + 1];
    float qmax[4];
    float alpha[16];
    float lsum[16];
    float mrow[16];
};
// Turing (register staging): one stage - the next chunk's pieces wait in registers until this chunk's p.v is done -
// and the q.k partials of cell group nt (8 cells) in the 512 bytes of the warp's own K slice that held those cells
// (read by then), so a block takes ~19.7 KB and three fit a Turing SM (one did, at 45.6 KB: four warps on four
// schedulers, every latency exposed)
struct Smem2T {
    int8_t kv[1][4][2][CH2][64];
    float sc[1][4][2][CH2];
    float p[16][CH2 + 1];
    float qmax[4];
    float alpha[16];
    float lsum[16];
    float mrow[16];
};








#undef PA2_PART


// the splits of each (query, head) merged with the log-sum-exp rescale (base 2, as the kernel's online softmax), in
// split order; a block per (query, head), a thread per dimension


struct QsaQ81Block {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(QsaQ81Block) == 36 && alignof(QsaQ81Block) == 4);

// Fused split-K merge + QSA output gate + warp-local Q8_1 quantization directly into xq_out (eliminates separate
// native_qsa_gate_apply + native_quantize_q8_1 launches and FP32 attn_/attn32_ traffic).




bool launch_i8(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
               const QsaShapes& s, float* attn, int64_t n_q, strata::rt::Stream st) {
    static bool attr[64] = {};   // the shared-memory opt-in is per device (a layer split runs this on several)
    static int t75[64] = {};     // 1: Turing (the kernel's single-stage layout, Smem2T), 2: not
    int dev = 0;
    strata::rt::get_device(&dev);
    if (dev < 0 || dev >= 64) return false;
    if (!t75[dev]) {
        int major = 0;
        strata::rt::device_get_attribute(&major, strata::rt::DeviceAttr::ComputeMajor, dev);
        t75[dev] = strata::cc_major_of(major) < 8 ? 1 : 2;   // STRATA_EMULATE_CC counts
    }
    const int bytes = (int) (t75[dev] == 1 ? sizeof(Smem2T) : sizeof(Smem2));
    if (!attr[dev]) {
        if ((strata::rt::Ok) !=
            strata::rt::Ok) {
            strata::rt::last_error();
            return false;
        }
        attr[dev] = true;
    }
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
    for (int64_t q0 = 0; q0 < n_q; q0 += 65535) {
        const int64_t nb = n_q - q0 < 65535 ? n_q - q0 : 65535;
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("prompt_attn_i8_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3((unsigned) nb, (unsigned) s.n_head_kv))), ::strata::rt::to_dim3((THREADS)), (size_t)(bytes), (::strata::rt::Stream)(st), q + q0 * s.n_head * HD, pools, ids + q0 * cap, steps + q0 * kStepCount, (int) s.n_head_kv,
            (int) s.page_size, scale_log2, attn + q0 * s.n_head * HD, (int) cap);
    }
    const strata::rt::Error e = strata::rt::last_error();
    if (e != strata::rt::Ok) {
        std::fprintf(stderr, "qsa_prompt_attn_batch: %s\n", strata::rt::error_string(e));
        std::exit(1);
    }
    return true;
}

// ---- v3 (int8 KV, opt-in STRATA_PROMPT_ATTN_IMMA=1): v2's block, pipeline and online softmax, with both products on
// INT8 tensor cores (mma m16n8k32 s8, int32 accumulation).  K and V enter as the int8 codes they are - no int8 -> fp16
// conversion - and the other operand as THREE 8-bit parts: q per (head, 64-dim group) and p * v_scale per (head, chunk)
// scaled to 127, then X = rint(x * 65536) split exactly into h (signed), l (signed) and m (unsigned) bytes - 24 bits,
// as fine as FP32 itself and finer than the FP16 hi + lo split v2 uses (~22 bits).  Each part's int32 sum is exact; the three meet in
// FP32 as h + (l * 256 + m) / 65536 (m unsigned: a u8 x s8 MMA).  INT8 MMA runs ~3.1x FP16's rate on sm_120 (732 vs 233 measured), so three INT8
// MMAs cost about one FP16 MMA where v2 spends two.  p.v takes each thread's 8 consecutive dims across the 8 n-tiles
// (n-tile j, column n = dim n * 8 + j), so a thread reads 8 bytes of a V row per cell and byte-transposes 4 cells.

// the low part's MMA: unsigned A (m in 0..255), signed B

// signed A (s8), unsigned B (m in 0..255) for transposed 3-pass Q.K

// x (|x| <= 127) as X = rint(x * 65536) = h * 65536 + l * 256 + m exactly: h, l signed bytes, m an unsigned one



// 2-pass exact 16-bit signed split (|x| <= 127 -> X = rint(x * 256) = h * 256 + l, h in -127..127, l in -128..127):
// 8 full bits finer than INT8 KV while cutting IMMA count by 33% and eliminating the 40-byte stack spill in i8v3.



// four words of four bytes each (word i = cell i) -> four words of the same byte position across the cells


// v3's shared memory: ONE stage of K and one of V per warp (a warp gathers and reads only its own 64-dim slices, so
// reusing a buffer needs only that warp's own order): K(c + 1) is gathered while the block runs softmax(c) and
// p.v(c), V(c + 1) while it runs q.k(c + 1) and softmax(c + 1); and only the 12 real head rows of the partial sums
// and p.  25.5 KB instead of v2's 45.6 KB: three blocks an SM instead of two (one block an SM ran 1.54x slower than
// two - this kernel waits on latency, not on its MMAs).
struct Smem3 {
    int8_t kv[4][2][CH2][64];   // warp, K/V, cell, 64 dims in 16-byte pieces XOR-swizzled by the cell
    float sc[4][2][CH2];        // warp, K/V scale of the cell for the warp's group
    float part[4][G][CH2 + 1];  // q.k per dim group (the 12 head rows)
    float p[G][CH2 + 1];
    float alpha[16];
    float lsum[16];
    float mrow[16];
};



bool launch_i8v3(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
                 const QsaShapes& s, float* attn, int64_t n_q, strata::rt::Stream st) {
    static bool attr[64] = {};
    int dev = 0;
    strata::rt::get_device(&dev);
    const int bytes = (int) sizeof(Smem3);
    if (dev < 0 || dev >= 64) return false;
    if (!attr[dev]) {
        if ((strata::rt::Ok) !=
            strata::rt::Ok) {
            strata::rt::last_error();
            return false;
        }
        // the shared-memory side of the L1 split as large as it goes, so three blocks fit an SM
        (strata::rt::Ok);
        strata::rt::last_error();
        attr[dev] = true;
    }
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
    for (int64_t q0 = 0; q0 < n_q; q0 += 65535) {
        const int64_t nb = n_q - q0 < 65535 ? n_q - q0 : 65535;
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("prompt_attn_i8v3_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3((unsigned) nb, (unsigned) s.n_head_kv))), ::strata::rt::to_dim3((THREADS)), (size_t)(bytes), (::strata::rt::Stream)(st), q + q0 * s.n_head * HD, pools, ids + q0 * cap, steps + q0 * kStepCount, (int) s.n_head_kv,
            (int) s.page_size, scale_log2, attn + q0 * s.n_head * HD, (int) cap);
    }
    const strata::rt::Error e = strata::rt::last_error();
    if (e != strata::rt::Ok) {
        std::fprintf(stderr, "qsa_prompt_attn_batch (v3): %s\n", strata::rt::error_string(e));
        std::exit(1);
    }
    return true;
}






template <int KV_MODE, bool PF = false>
bool launch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
            const QsaShapes& s, float* attn, int64_t n_q, strata::rt::Stream st) {
    static bool attr[64] = {};   // per device, as above
    int dev = 0;
    strata::rt::get_device(&dev);
    const int bytes = (int) sizeof(Smem<KV_MODE, PF>);
    if (dev < 0 || dev >= 64) return false;
    if (!attr[dev]) {
        if ((strata::rt::Ok) !=
            strata::rt::Ok) {
            strata::rt::last_error();
            return false;
        }
        attr[dev] = true;
    }
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
    for (int64_t q0 = 0; q0 < n_q; q0 += 65535) {
        const int64_t nb = n_q - q0 < 65535 ? n_q - q0 : 65535;
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("prompt_attn_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3((unsigned) nb, (unsigned) s.n_head_kv))), ::strata::rt::to_dim3((THREADS)), (size_t)(bytes), (::strata::rt::Stream)(st), q + q0 * s.n_head * HD, pools, ids + q0 * cap, steps + q0 * kStepCount, (int) s.n_head_kv,
            (int) s.page_size, scale_log2, attn + q0 * s.n_head * HD, (int) cap);
    }
    const strata::rt::Error e = strata::rt::last_error();
    if (e != strata::rt::Ok) {
        std::fprintf(stderr, "qsa_prompt_attn_batch: %s\n", strata::rt::error_string(e));
        std::exit(1);
    }
    return true;
}


// PR #600: compiled only into the experimental build (-DSTRATA_EXPERIMENTAL_SM60=ON), the one build that runs on a
// Volta card; the ready-made engine has none of it (no extra kernels to load, the same code as before).
template <int KV_MODE>
bool launch70(const float*, const QsaAttnPools&, const int32_t*, const int32_t*, int64_t, const QsaShapes&, float*,
              int64_t, strata::rt::Stream) {
    return false;
}

// ---- S6: the int8-KV prompt attention on RDNA4 matrix cores (opt-in: STRATA_HIP_WMMA=1, gfx12 only). The design of
// the v2 kernel above with gfx12's v_wmma_f32_16x16x16_f16 (wave32) in place of m16n8k16: wave w owns dims
// [64w, 64w+64) (int8 scale group w) for q.k and p.v; q and p are split into FP16 hi + lo parts, the int8 codes enter
// exactly as FP16, the scales are applied in FP32 and the four groups' q.k partials are added in a fixed order.
// FP32-level accuracy, deterministic, but not bitwise equal to qsa_decode_attn_batch (another summation order).
// Fragment layout (16x16x16, wave32, checked on gfx1201): A lane l holds A[l % 16][(l / 16) * 8 + i], B lane l holds
// B[(l / 16) * 8 + i][l % 16], C/D lane l holds D[(l / 16) * 8 + i][l % 16], i = 0..7.
// gfx11 (RDNA3 / RDNA3.5: gfx110x, gfx115x) has the same instruction with another layout: A lane l holds all 16 k of
// row l % 16 (lanes 16..31 repeat lanes 0..15), B lane l all 16 k of column l % 16, and C/D lane l holds
// D[2 * i + l / 16][l % 16]. PA_KL is the k values per lane (8 or 16), PA_KOFF(half) the first one, PA_ROW the C row.
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) ||      defined(__gfx1151__) || defined(__gfx1152__)
#define STRATA_PA_WMMA 1
#define STRATA_PA_GFX11 1
#else
#define STRATA_PA_WMMA 0
#define STRATA_PA_GFX11 0
#endif
constexpr int PA_KL = 8;
#define PA_KOFF(half) ((half) * 8)
#define PA_ROW(i, half) ((half) * 8 + (i))
typedef _Float16 wh8 __attribute__((ext_vector_type(PA_KL)));
typedef float wf8 __attribute__((ext_vector_type(8)));
constexpr int WCH = 32;          // cells per chunk (two 16-cell tiles)
constexpr int WVS = 80;          // staged V row stride in bytes (64 codes, 16-byte aligned, banks spread)
// TR (STRATA_PA_TRIM, experiment): rows = G (12) instead of 16 in part and p. The WMMA's rows 12..15 are zero queries whose scores
// nothing reads; the kernel never stores or reads them then, and the 12 real rows see the same values in the same order.
// Less LDS a block = more blocks resident (LDS, not VGPRs, limits the occupancy here: 5 waves a SIMD).
template <int R, int VS = WVS>
struct alignas(16) SmemWT {
    float part[4][R][WCH + 1];   // q.k per dim group
    float p[R][WCH + 1];
    float vs[4][WCH];            // V scale per (group, cell)
    int valid[WCH];              // the cell has a resident pool row
    uint8_t v[4][WCH][VS];       // per wave: the chunk's V codes of its group, one row per cell
    float qmax[4];
    float alpha[16];
    float lsum[16];
    float mrow[16];
};
// R9700 Phase 17 compact LDS (13,040 B <= 13,107 B -> 5 CTAs/CU = +25% occupancy, 0 ULP!):
// p aliases part[0] (guarded by sync before next chunk writes part), v has 64B rows (0-conflict uint4 swizzle).
template <int R>
struct alignas(16) SmemWCompact {
    float part[4][R][WCH];       // 4,096 B (p aliases part[0])
    float vs[4][WCH];            //   512 B
    uint8_t v[4][WCH][64];       // 8,192 B
    uint8_t valid[WCH];          //    32 B
    float qmax[4];               //    16 B
    float alpha[16];             //    64 B
    float lsum[16];              //    64 B
    float mrow[16];              //    64 B
};
template <int TR, int R> struct SmemWSelect { using Type = SmemWT<R, TR == 3 ? 80 : ((TR == 2 || TR == 5) ? 72 : WVS)>; };
template <int R> struct SmemWSelect<4, R> { using Type = SmemWCompact<R>; };
using SmemW = SmemWT<16>;







// SPLIT = true (default): q and p carried as FP16 hi + lo pairs (two WMMAs each: FP32-level). S23 (opt-in
// STRATA_PA_FAST=1): SPLIT = false, one FP16 image each - half the matrix work, rounding-level (FP16 attention as the
// usual flash-attention kernels), quality-gated
// GATE = true (STRATA_QSA_FUSE_GATE): the attention output gate of the QSA layer in the epilogue - o16[qi * ld16 + h * HD + d] =
// half(a * (1 / (1 + expf(-qf[qi * n_head * 2 * HD + h * 2 * HD + HD + d])))) with a the value `attn` would have held: the
// expressions of the prefill's gate_attn_kernel, so the FP16 image is the same bits and `attn` is neither written nor read back.
// RPF (STRATA_PA_RPF, experiment): chunk ci + 1's id and page-table reads are issued before chunk ci's compute.  The kernel
// body is shared by prompt_attn_wmma_kernel and the VGPR-capped copies prompt_attn_wmma_nv<N> (STRATA_PA_NV, experiment:
// amdgpu_num_vgpr(N) needs a literal, so one stamped kernel per cap).  They only move loads and registers around: the
// arithmetic, its order and the output bits are the same.


// STRATA_R9700_Q4 (gfx1201, G == 8): 2-query-per-CTA exact Wave32 FP16 WMMA prompt attention.
// Packs two consecutive queries (qi0 -> WMMA rows 0..7, qi1 -> WMMA rows 8..15) into ONE 16x16x16 WMMA tile
// (100% WMMA row utilization vs 50% wasted padding!) and merges their sorted ascending top-2048 KV cell lists
// on-the-fly into WCH=32 union chunks with exact per-query bitmasks (um0, um1).
// 100% mathematically identical attention (exact same KV selections, exact same per-query qmax scaling, exact
// same masking and softmax) with ~1.7x-2.0x fewer K/V loads and WMMA ops across 4K..128K!
struct alignas(16) SmemWQ2 {
    float part[4][16][WCH + 1];
    float p[16][WCH + 1];
    int8_t v[4][WCH][72];
    float vs[4][WCH];
    uint8_t valid[WCH];
    float qmax[2][4];
    float alpha[16];
    float lsum[16];
    float mrow[16];
    int32_t ucell[2][WCH];
    int32_t sA[WCH];
    int32_t sB[WCH];
    int32_t ubuf[96];
    uint8_t uflg[96];
    uint32_t um0[2], um1[2];
    int32_t ulen[2];
};




// ---- R9700 Phase 22: gfx1201 INT8/UINT8 WMMA (382 TOPS = 2x FP16 WMMA) QSA Prompt Attention ----
// Q*K: int8 per-head Q (1-slice or 2-slice via Q_SPLIT) x int8 K (ZERO i8_to_h unpacks, exact int32 accum).
// P*V: uint8 per-head P [0..255] x transposed int8 V in LDS (9-stride 0-bank-conflict ds_load_b64, 4x fewer LDS loads,
//      ZERO ds_load_i8, ZERO i8_to_h unpacks, 2x WMMA throughput, 15,040 B LDS -> 4 CTAs/CU!).
// Optional OUT_BF16 epilogue writes BF16 directly into m.attn_h so attn_output.weight runs BF16 145 TFLOPS hipBLASLt.
typedef int pa_i2 __attribute__((ext_vector_type(2)));
typedef int pa_i8 __attribute__((ext_vector_type(8)));



struct alignas(16) SmemWI8 {
    float part[4][G][WCH];        // 4,096 B
    float p[G][WCH];              // 1,024 B
    float vs[4][WCH];             //   512 B
    uint32_t vt[4][64][9];        // 9,216 B (64 dims x 8 cell-quads, stride 9 = 0 LDS bank conflicts!)
    uint8_t valid[WCH];           //    32 B
    float qinv[G];                //    32 B
    float qsc[G];                 //    32 B
    float qdown[G];               //    32 B
    float alpha[G];               //    32 B
    float lsum[G];                //    32 B
    float mrow[G];                //    32 B
};                                // Total: 15,072 B <= 16,384 B -> 4 CTAs/CU!





// gfx12 (RDNA4): on by default on Linux (148-amd; STRATA_HIP_WMMA=0 turns it off; Windows: opt-in with =1 until tested there).  gfx11 (RDNA3 / RDNA3.5): only on request
// (STRATA_HIP_WMMA=1).  STRATA_HIP_WMMA=auto (151-amd) takes the matrix-core kernel on a gfx12 card for a batch of
// STRATA_HIP_WMMA_MIN_Q (64) or more queries and keeps the FP32 kernel for smaller calls.  The output differs from the
// old kernel's in its last bits (FP32-level accuracy, another summation order): teacher-forced KL against the old kernel
// 0.0003 (28 prompts) / 0.0014 (8 long documents) on an R9700.  A launch that fails switches the path off for the rest of
// the process (the caller then runs the FP32 kernel) instead of ending it.
int hip_wmma_mode_env() {   // -1 unset (the arch default), 0 off, 1 forced, 2 auto
    static const int mode = [] {
        const char* e = std::getenv("STRATA_HIP_WMMA");
        if (e == nullptr || e[0] == '\0') return -1;
        if (e[0] == '1') return 1;
        if (!std::strcmp(e, "auto")) return 2;
        return 0;
    }();
    return mode;
}
std::atomic<bool> g_wmma_failed{false};
// STRATA_HALO_Q4=1 (the Strix Halo switch, OFF by default; STRATA_HALO_Q4_EXACT=1 its exact form): 0 off, 1 exact, 2 fast
// for device `dev`.  Only a real Strix Halo answers non-zero: gcnArchName gfx1151, 40 compute units and
// hipDeviceAttributeIntegrated == 1.  The same rule as q4lite/q4_halo.hpp, kept local so the shared kernels need no
// q4lite header.  The fast form takes the gfx11 matrix-core prompt attention below (another summation order than the
// FP32 kernel: FP32-level, not bitwise); the exact form keeps the FP32 kernel.  A STRATA_HIP_WMMA the user set wins.
int pa_halo_mode(int dev) {
    static const int env = [] {
        const char* e = std::getenv("STRATA_HALO_Q4");
        if (!strata::core::halo_env_truthy(e)) return 0;
        const char* x = std::getenv("STRATA_HALO_Q4_EXACT");
        return strata::core::halo_env_truthy(x) ? 1 : 2;
    }();
    if (env == 0 || dev < 0 || dev >= 64) return 0;
    static int ok[64] = {};   // per device: 0 unknown, 1 Strix Halo, 2 not
    if (ok[dev] == 0) {
        strata::rt::DeviceProps p{};
        int integ = 0;
        const bool got = strata::rt::get_device_properties(&p, dev) == strata::rt::Ok && strata::rt::device_get_attribute(&integ, strata::rt::DeviceAttr::Integrated, dev) == strata::rt::Ok;
        (void) strata::rt::last_error();
        ok[dev] = got && strata::kernels::gfx_arch_is_gfx1151(p.gcnArchName) && (p.multiProcessorCount == 20 || p.multiProcessorCount == 40) && integ == 1 ? 1 : 2;
        if (ok[dev] == 1 && env == 2)
            std::fprintf(stderr, "strata: STRATA_HALO_Q4: the prompt attention on matrix cores (int8 K/V) on the Strix Halo (%s, fast form)\n", p.gcnArchName);
    }
    return ok[dev] == 1 ? env : 0;
}
// the device's class: 1 gfx11 matrix-core part, 2 gfx12 (RDNA4), 3 anything else
int hip_wmma_arch(int dev) {
    static int arch[64] = {};
    if (dev < 0 || dev >= 64) return 3;
    if (arch[dev] == 0) {
        strata::rt::DeviceProps prop{};
        if (strata::rt::get_device_properties(&prop, dev) != strata::rt::Ok) { (void) strata::rt::last_error(); return 3; }
        arch[dev] = std::strncmp(prop.gcnArchName, "gfx12", 5) == 0 ? 2
                    : strata::kernels::gfx_arch_is_gfx11_wmma(prop.gcnArchName) ? 1 : 3;
        const int mode = hip_wmma_mode_env();
        const bool arch_fast = strata::core::q4_arch_fast();
        static bool told = false;
        if (!told && (mode >= 1 || arch[dev] == 2 || (arch_fast && arch[dev] == 1))) {
            told = true;
            const bool on = (arch[dev] == 2 && (mode >= 1 || STRATA_PA_GFX12_DEFAULT || (mode < 0 && arch_fast))) ||
                            (arch[dev] == 1 && (mode >= 1 || (mode < 0 && arch_fast)));
            if (mode >= 1 || on)
                std::fprintf(stderr, "strata: %sthe prompt attention on matrix cores %s (%s)%s\n", mode >= 1 ? "STRATA_HIP_WMMA: " : "",
                             !on ? "unavailable" : ((mode == 2 || (mode < 0 && arch_fast && !(arch[dev] == 2 && STRATA_PA_GFX12_DEFAULT))) ? "chosen per call" : "on"),
                             prop.gcnArchName,
                             mode >= 1 ? "" : " by default; STRATA_HIP_WMMA=0 turns it off");
            else
                std::fprintf(stderr, "strata: the prompt attention on matrix cores is off by default on Windows (opt-in until tested on Windows); "
                                     "STRATA_HIP_WMMA=1 turns it on (%s)\n", prop.gcnArchName);
        }
    }
    return arch[dev];
}
// auto: where the matrix-core kernel beats the FP32 one (gfx12 RDNA4; also gfx11 RDNA3 / gfx1151 Strix Halo under STRATA_HIP_WMMA=auto or STRATA_Q4_ARCH=1 fast).
bool hip_wmma_auto_pick(int arch, int64_t n_q, int64_t cap) {
    if (arch != 1 && arch != 2) return false;
    if (arch == 1 && hip_wmma_mode_env() != 2 && !strata::core::q4_arch_fast()) return false;
    static const int64_t min_q = [] { const char* e = std::getenv("STRATA_HIP_WMMA_MIN_Q"); return e ? (int64_t) std::atoll(e) : (int64_t) 64; }();
    static const int64_t min_cap = [] { const char* e = std::getenv("STRATA_HIP_WMMA_MIN_CAP"); return e ? (int64_t) std::atoll(e) : (int64_t) 0; }();
    return n_q >= min_q && cap >= min_cap;
}
bool hip_wmma_usable(int64_t n_q, int64_t cap) {
    const int mode = hip_wmma_mode_env();
    if (mode == 0 || g_wmma_failed.load(std::memory_order_relaxed)) return false;
    int dev = 0;
    if (strata::rt::get_device(&dev) != strata::rt::Ok) { (void) strata::rt::last_error(); return false; }
    const int arch = hip_wmma_arch(dev);
    if (arch == 3) return false;
    if (mode == 1) return true;
    if (mode == 2) return hip_wmma_auto_pick(arch, n_q, cap);
    if (arch == 1 && pa_halo_mode(dev) == 2) return true;   // STRATA_HALO_Q4 fast form, Strix Halo only (switch off: false, the old rule below)
    if (arch == 2 && STRATA_PA_GFX12_DEFAULT) return true;   // unset: the gfx12 default (Linux; Windows is opt-in until tested there)
    if (strata::core::q4_arch_fast()) return hip_wmma_auto_pick(arch, n_q, cap);   // STRATA_Q4_ARCH=1 fast: auto-pick on gfx11 / gfx1151 and Windows gfx12
    return false;
}

// STRATA_PA_TRIM (0 off, 1 padding rows out of LDS, 2 also 72-byte V rows; default PA_TRIM_DEFAULT) and STRATA_PA_RPF (0/1; default on):
// the kernel's LDS and load-order variants.  The same arithmetic in the same order: the output bits are the same (the
// checksum of hip_prompt_attn_wmma is equal across them), only the blocks resident a WGP and the load timing change.
constexpr int PA_TRIM_DEFAULT = 2;
template <bool SPLIT, bool GATE>
void pa_launch(strata::rt::Dim3 grid, strata::rt::Stream st, const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
               int n_kv_heads, int page_size, float scale_log2, float* attn, int cap, const float* qf, uint16_t* o16, int64_t ld16) {
    static const int trim = [] { const char* e = std::getenv("STRATA_PA_TRIM"); return e != nullptr && e[0] != '\0' ? std::atoi(e) : PA_TRIM_DEFAULT; }();
    static const bool rpf = [] { const char* e = std::getenv("STRATA_PA_RPF"); return !(e != nullptr && e[0] == '0'); }();
#define STRATA_PA_L(R, T)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("prompt_attn_wmma_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), q, pools, ids, steps, n_kv_heads, page_size, scale_log2, attn, cap, qf, o16, ld16)
    static const bool r97_pipe_sub = strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_PA_PIPE", true);
    static const bool r97_5cta_sub = strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_PA_5CTA", false);
    static const bool r97_vtr_sub = strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_PA_VTR", false);
    bool use_tr5 = false, use_tr4 = false, use_tr3 = false;
    if (trim >= 2 && (r97_pipe_sub || r97_5cta_sub || r97_vtr_sub)) {
        int dev = 0;
        if (strata::rt::get_device(&dev) == strata::rt::Ok && strata::core::r9700_pf_active(dev)) {
            use_tr5 = r97_pipe_sub;
            use_tr4 = !use_tr5 && r97_5cta_sub;
            use_tr3 = !use_tr5 && !use_tr4 && r97_vtr_sub;
        } else (void) strata::rt::last_error();
    }
    if (use_tr5) { if (rpf) STRATA_PA_L(true, 5); else STRATA_PA_L(false, 5); }
    else if (use_tr4) { if (rpf) STRATA_PA_L(true, 4); else STRATA_PA_L(false, 4); }
    else if (use_tr3) { if (rpf) STRATA_PA_L(true, 3); else STRATA_PA_L(false, 3); }
    else if (trim >= 2) { if (rpf) STRATA_PA_L(true, 2); else STRATA_PA_L(false, 2); }
    else if (trim == 1) { if (rpf) STRATA_PA_L(true, 1); else STRATA_PA_L(false, 1); }
    else { if (rpf) STRATA_PA_L(true, 0); else STRATA_PA_L(false, 0); }
#undef STRATA_PA_L
}

bool launch_wmma(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
                 const QsaShapes& s, float* attn, int64_t n_q, strata::rt::Stream st, const float* gate_qf = nullptr,
                 uint16_t* gate_o16 = nullptr, int64_t gate_ld = 0, bool* out_bf16 = nullptr) {
    {   // STRATA_QSA_STAT=1 (diagnostic): how much consecutive queries' selections overlap (the row-union attention's sharing factor)
        static const bool stat_on = std::getenv("STRATA_QSA_STAT") != nullptr;
        static int stat_calls = 0;
        if (stat_on && n_q >= 2048 && stat_calls < 4) {
            ++stat_calls;
            strata::rt::stream_sync(st);
            std::vector<int32_t> h((size_t) (n_q * cap)), hs((size_t) (n_q * kStepCount));
            strata::rt::memcpy(h.data(), ids, h.size() * 4, strata::rt::CopyDeviceToHost);
            strata::rt::memcpy(hs.data(), steps, hs.size() * 4, strata::rt::CopyDeviceToHost);
            for (int R : {4, 8, 16, 32}) {
                double mean_n = 0, mean_u = 0; int64_t groups = 0;
                for (int64_t g0 = n_q / 2; g0 + R <= n_q; g0 += 4 * R) {   // the second half of the chunk (longer contexts)
                    std::vector<int32_t> all;
                    int64_t sum_n = 0;
                    for (int r = 0; r < R; ++r) {
                        const int n = hs[(size_t) (g0 + r) * kStepCount + kStepWidth];
                        sum_n += n;
                        all.insert(all.end(), h.begin() + (size_t) (g0 + r) * cap, h.begin() + (size_t) (g0 + r) * cap + n);
                    }
                    std::sort(all.begin(), all.end());
                    const int64_t u = std::unique(all.begin(), all.end()) - all.begin();
                    mean_n += (double) sum_n / R; mean_u += (double) u; ++groups;
                }
                if (groups) std::fprintf(stderr, "strata qsa stat: call %d n_q %lld cap %lld rows/group %d: mean selection %.0f, mean union %.0f (x%.2f; K/V reads per row %.2fx lower)\n",
                                         stat_calls, (long long) n_q, (long long) cap, R, mean_n / groups, mean_u / groups, mean_u / mean_n, R * mean_n / mean_u);
            }
        }
    }
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
    // STRATA_PA_FAST unset on a Strix Halo with STRATA_HALO_Q4 in its fast form: the single-FP16 q / p kernel (SPLIT = false), as
    // the GGUF engine's gfx1151 prompt set runs it; STRATA_HALO_Q4_PA_FAST=0 keeps the hi + lo split.  A STRATA_PA_FAST the user
    // set wins; with the Halo switch off nothing changes.
    static const int pa_fast_env = [] { const char* e = std::getenv("STRATA_PA_FAST"); return e == nullptr || e[0] == '\0' ? -1 : (e[0] == '1' ? 1 : 0); }();
    static const bool halo_pa_fast_sub = [] { const char* e = std::getenv("STRATA_HALO_Q4_PA_FAST"); return !(e != nullptr && e[0] == '0'); }();
    bool halo_fast = false;
    if (pa_fast_env < 0 && halo_pa_fast_sub) {
        int dev = 0;
        if (strata::rt::get_device(&dev) == strata::rt::Ok) halo_fast = pa_halo_mode(dev) == 2;
        else (void) strata::rt::last_error();
    }
    static const bool r9700_pa_fast_sub = strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_PA_FAST", true);
    bool r9700_fast = false;
    if (pa_fast_env < 0 && r9700_pa_fast_sub) {
        int dev = 0;
        if (strata::rt::get_device(&dev) == strata::rt::Ok) r9700_fast = strata::core::r9700_pf_fast(dev);
        else (void) strata::rt::last_error();
    }
    static const bool r9700_pa_q2_sub = strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_PA_Q2", false);
    bool r9700_q2 = false;
    if (r9700_pa_q2_sub && G == 8 && n_q >= 2) {
        int dev = 0;
        if (strata::rt::get_device(&dev) == strata::rt::Ok) r9700_q2 = strata::core::r9700_pf_fast(dev);
        else (void) strata::rt::last_error();
    }
    static const bool r9700_pa_iu8_sub = strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_PA_IU8", false);
    static const bool r9700_pa_iu8_qsplit = strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_PA_IU8_QSPLIT", false);
    static const bool r9700_pa_bf16_sub = strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_W16_BF16", false);
    static const int64_t min_t_iu8 = [] { const char* e = std::getenv("STRATA_PF_SWITCH_MIN_T"); return e ? (int64_t) std::atoll(e) : (int64_t) 0; }();
    const bool fast_top = pa_fast_env == 1 || halo_fast || r9700_fast;
    bool r9700_iu8 = false;
    if (r9700_pa_iu8_sub && !r9700_q2 && fast_top && n_q >= min_t_iu8 && G == 8) {
        int dev = 0;
        if (strata::rt::get_device(&dev) == strata::rt::Ok) r9700_iu8 = strata::core::r9700_pf_fast(dev) && hip_wmma_arch(dev) == 2;
        else (void) strata::rt::last_error();
    }
    bool r9700_tr5_bf16 = false;
    if (!r9700_iu8 && !r9700_q2 && fast_top && n_q >= min_t_iu8 && (gate_qf != nullptr) && (out_bf16 != nullptr) && r9700_pa_bf16_sub) {
        int dev = 0;
        if (strata::rt::get_device(&dev) == strata::rt::Ok) r9700_tr5_bf16 = strata::core::r9700_pf_fast(dev) && hip_wmma_arch(dev) == 2;
        else (void) strata::rt::last_error();
    }
    const bool do_bf16 = (r9700_iu8 && (gate_qf != nullptr) && (out_bf16 != nullptr) && r9700_pa_bf16_sub) || r9700_tr5_bf16;
    for (int64_t q0 = 0; q0 < n_q; q0 += 65534) {
        const int64_t nb = n_q - q0 < 65534 ? n_q - q0 : 65534;
        const bool fast = fast_top;
        static const int64_t min_t = [] { const char* e = std::getenv("STRATA_PF_SWITCH_MIN_T"); return e ? (int64_t) std::atoll(e) : (int64_t) 0; }();
        const float* qq = q + q0 * s.n_head * HD;
        const int32_t* idq = ids + q0 * cap;
        const int32_t* stq = steps + q0 * kStepCount;
        if (r9700_iu8) {
            const strata::rt::Dim3 grid_i8((unsigned) nb, (unsigned) s.n_head_kv);
            if (gate_qf != nullptr) {
                const float* qfq = gate_qf + (size_t) q0 * s.n_head * 2 * HD;
                uint16_t* oq = gate_o16 + (size_t) q0 * gate_ld;
                if (do_bf16) {
                    if (r9700_pa_iu8_qsplit)
                         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("prompt_attn_wmma_iu8_r9700_kernel"), ::strata::rt::to_dim3((grid_i8)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), qq, pools, idq, stq, (int) s.n_head_kv, (int) s.page_size, scale_log2, nullptr, (int) cap, qfq, oq, gate_ld);
                    else
                         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("prompt_attn_wmma_iu8_r9700_kernel"), ::strata::rt::to_dim3((grid_i8)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), qq, pools, idq, stq, (int) s.n_head_kv, (int) s.page_size, scale_log2, nullptr, (int) cap, qfq, oq, gate_ld);
                } else {
                    if (r9700_pa_iu8_qsplit)
                         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("prompt_attn_wmma_iu8_r9700_kernel"), ::strata::rt::to_dim3((grid_i8)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), qq, pools, idq, stq, (int) s.n_head_kv, (int) s.page_size, scale_log2, nullptr, (int) cap, qfq, oq, gate_ld);
                    else
                         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("prompt_attn_wmma_iu8_r9700_kernel"), ::strata::rt::to_dim3((grid_i8)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), qq, pools, idq, stq, (int) s.n_head_kv, (int) s.page_size, scale_log2, nullptr, (int) cap, qfq, oq, gate_ld);
                }
            } else {
                if (r9700_pa_iu8_qsplit)
                     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("prompt_attn_wmma_iu8_r9700_kernel"), ::strata::rt::to_dim3((grid_i8)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), qq, pools, idq, stq, (int) s.n_head_kv, (int) s.page_size, scale_log2, attn + q0 * s.n_head * HD, (int) cap, nullptr, nullptr, 0);
                else
                     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("prompt_attn_wmma_iu8_r9700_kernel"), ::strata::rt::to_dim3((grid_i8)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), qq, pools, idq, stq, (int) s.n_head_kv, (int) s.page_size, scale_log2, attn + q0 * s.n_head * HD, (int) cap, nullptr, nullptr, 0);
            }
            continue;
        }
        if (r9700_q2) {
            const strata::rt::Dim3 grid2((unsigned) ((nb + 1) / 2), (unsigned) s.n_head_kv);
            if (gate_qf != nullptr) {
                const float* qfq = gate_qf + (size_t) q0 * s.n_head * 2 * HD;
                uint16_t* o16q = gate_o16 + (size_t) q0 * gate_ld;
                if (fast && n_q >= min_t)
                     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("prompt_attn_wmma_q2_r9700_kernel"), ::strata::rt::to_dim3((grid2)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), qq, pools, idq, stq, (int) nb, (int) s.n_head_kv, (int) s.page_size, scale_log2, nullptr, (int) cap, qfq, o16q, gate_ld);
                else
                     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("prompt_attn_wmma_q2_r9700_kernel"), ::strata::rt::to_dim3((grid2)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), qq, pools, idq, stq, (int) nb, (int) s.n_head_kv, (int) s.page_size, scale_log2, nullptr, (int) cap, qfq, o16q, gate_ld);
            } else if (fast && n_q >= min_t) {
                 ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("prompt_attn_wmma_q2_r9700_kernel"), ::strata::rt::to_dim3((grid2)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), qq, pools, idq, stq, (int) nb, (int) s.n_head_kv, (int) s.page_size, scale_log2, attn + q0 * s.n_head * HD, (int) cap, nullptr, nullptr, 0);
            } else {
                 ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("prompt_attn_wmma_q2_r9700_kernel"), ::strata::rt::to_dim3((grid2)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), qq, pools, idq, stq, (int) nb, (int) s.n_head_kv, (int) s.page_size, scale_log2, attn + q0 * s.n_head * HD, (int) cap, nullptr, nullptr, 0);
            }
            continue;
        }
        const strata::rt::Dim3 grid((unsigned) nb, (unsigned) s.n_head_kv);
        if (gate_qf != nullptr) {   // STRATA_QSA_FUSE_GATE: the gated FP16 image straight from the epilogue (the same SPLIT choice)
            const float* qfq = gate_qf + (size_t) q0 * s.n_head * 2 * HD;
            uint16_t* o16q = gate_o16 + (size_t) q0 * gate_ld;
            if (r9700_tr5_bf16)
                 ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("prompt_attn_wmma_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), qq, pools, idq, stq, (int) s.n_head_kv, (int) s.page_size, scale_log2, nullptr, (int) cap, qfq, o16q, gate_ld);
            else if (fast && n_q >= min_t)
                pa_launch<false, true>(grid, st, qq, pools, idq, stq, (int) s.n_head_kv, (int) s.page_size, scale_log2, nullptr, (int) cap, qfq, o16q, gate_ld);
            else
                pa_launch<true, true>(grid, st, qq, pools, idq, stq, (int) s.n_head_kv, (int) s.page_size, scale_log2, nullptr, (int) cap, qfq, o16q, gate_ld);
        } else if (fast && n_q >= min_t)
            pa_launch<false, false>(grid, st, qq, pools, idq, stq, (int) s.n_head_kv, (int) s.page_size, scale_log2, attn + q0 * s.n_head * HD, (int) cap, nullptr, nullptr, 0);
        else
            pa_launch<true, false>(grid, st, qq, pools, idq, stq, (int) s.n_head_kv, (int) s.page_size, scale_log2, attn + q0 * s.n_head * HD, (int) cap, nullptr, nullptr, 0);
    }
    const strata::rt::Error e = strata::rt::last_error();
    if (e != strata::rt::Ok) {
        std::fprintf(stderr, "qsa_prompt_attn_batch (wmma): %s; the FP32 prompt attention runs from here on\n", strata::rt::error_string(e));
        g_wmma_failed.store(true);
        return false;
    }
    if (do_bf16 && out_bf16) *out_bf16 = true;
    return true;
}

// STRATA_HALO_Q4 fast form (Strix Halo gfx1151 only): Wave32 WMMA prompt attention for fp16 (KV_MODE=0), q4_0 (KV_MODE=2),
// and k8v4 (KV_MODE=3) KV pools so --kv fp16/q4_0/k8v4 do not fall back to the 32-query decode-kernel loop.
// Unused when STRATA_HALO_Q4 is off, in EXACT=1 mode, or on any non-Strix device.
template <int KV_MODE>
struct alignas(16) SmemWHalo {
    float part[4][G][WCH + 1];
    float p[G][WCH + 1];
    float vs[4][2][WCH];
    int valid[WCH];
    uint16_t vf16[KV_MODE == 0 ? 4 : 1][KV_MODE == 0 ? WCH : 1][KV_MODE == 0 ? 68 : 1];
    uint8_t vq4[KV_MODE != 0 ? 4 : 1][KV_MODE != 0 ? WCH : 1][KV_MODE != 0 ? 36 : 1];
    float qmax[4];
    float alpha[16];
    float lsum[16];
    float mrow[16];
};



template <int KV_MODE>
bool launch_wmma_halo_kv(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
                         const QsaShapes& s, float* attn, int64_t n_q, strata::rt::Stream st) {
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
    static const bool halo_pa_fast_sub = [] { const char* e = std::getenv("STRATA_HALO_Q4_PA_FAST"); return !(e != nullptr && e[0] == '0'); }();
    static const int pa_fast_env = [] { const char* e = std::getenv("STRATA_PA_FAST"); return e == nullptr || e[0] == '\0' ? -1 : (e[0] == '1' ? 1 : 0); }();
    const bool fast = pa_fast_env == 1 || (pa_fast_env < 0 && halo_pa_fast_sub);
    for (int64_t q0 = 0; q0 < n_q; q0 += 65535) {
        const int64_t nb = n_q - q0 < 65535 ? n_q - q0 : 65535;
        const strata::rt::Dim3 grid((unsigned) nb, (unsigned) s.n_head_kv);
        const float* qq = q + q0 * s.n_head * HD;
        const int32_t* idq = ids + q0 * cap;
        const int32_t* stq = steps + q0 * kStepCount;
        float* ao = attn + q0 * s.n_head * HD;
        if (fast)
             ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("prompt_attn_wmma_halo_kv_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), qq, pools, idq, stq, (int) s.n_head_kv, (int) s.page_size, scale_log2, ao, (int) cap);
        else
             ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("prompt_attn_wmma_halo_kv_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), qq, pools, idq, stq, (int) s.n_head_kv, (int) s.page_size, scale_log2, ao, (int) cap);
    }
    const strata::rt::Error e = strata::rt::last_error();
    if (e != strata::rt::Ok) {
        std::fprintf(stderr, "qsa_prompt_attn_batch (halo wmma kv=%d): %s; the FP32 prompt attention runs from here on\n", KV_MODE, strata::rt::error_string(e));
        g_wmma_failed.store(true);
        return false;
    }
    return true;
}


int g_pa_imma = -1;   // STRATA_PROMPT_ATTN_IMMA: -1 not read yet; qsa_prompt_attn_set_imma (tests) overrides it
}  // namespace

// STRATA_QSA_SPLIT_ATTN=1 (the idea of fork Eddoursul fd23d91): the decode attention through the
// prompt path's int8 tensor-core kernel with each query's cells split among up to 20 blocks (one wave), merged with the
// log-sum-exp rescale.  int8 KV on sm_80+ only (false otherwise: the caller keeps qsa_decode_attn_batch).  The
// partials live in the decode scratch (n_q x splits x n_head x (HD + 2) floats, within qsa_decode_attn_scratch_floats).
static bool qsa_decode_attn_split_impl(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                                       int64_t cap, const QsaShapes& s, float* scratch, uint64_t scratch_floats, float* attn,
                                       const float* q_full, void* xq_out, int64_t n_q, void* stream) {
    (void) q; (void) pools; (void) ids; (void) steps; (void) cap; (void) s; (void) scratch; (void) scratch_floats;
    (void) attn; (void) q_full; (void) xq_out; (void) n_q; (void) stream;
    return false;
}

bool qsa_decode_attn_split(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                           int64_t cap, const QsaShapes& s, float* scratch, uint64_t scratch_floats, float* attn, int64_t n_q,
                           void* stream) {
    return qsa_decode_attn_split_impl(q, pools, ids, steps, cap, s, scratch, scratch_floats, attn, nullptr, nullptr, n_q, stream);
}

bool qsa_decode_attn_split_gated_q8(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                                    int64_t cap, const QsaShapes& s, float* scratch, uint64_t scratch_floats,
                                    const float* q_full, void* xq_out, int64_t n_q, void* stream) {
    return qsa_decode_attn_split_impl(q, pools, ids, steps, cap, s, scratch, scratch_floats, nullptr, q_full, xq_out, n_q, stream);
}
void qsa_prompt_attn_set_imma(int on) { g_pa_imma = on < 0 ? -1 : (on ? 1 : 0); }
bool qsa_prompt_attn_matrix_cores_requested() {
    int dev = 0;
    if (strata::rt::get_device(&dev) != strata::rt::Ok) { (void) strata::rt::last_error(); return false; }
    const int mode = hip_wmma_mode_env(), arch = hip_wmma_arch(dev);
    return mode != 0 && arch != 3 && !g_wmma_failed.load(std::memory_order_relaxed) &&
           (mode >= 1 || (arch == 2 && STRATA_PA_GFX12_DEFAULT) || (arch == 1 && pa_halo_mode(dev) == 2) ||
            (mode < 0 && strata::core::q4_arch_fast()));
}

bool qsa_prompt_attn_matrix_cores_gfx12() {
    int dev = 0;
    if (strata::rt::get_device(&dev) != strata::rt::Ok) { (void) strata::rt::last_error(); return false; }
    return qsa_prompt_attn_matrix_cores_requested() && hip_wmma_arch(dev) == 2;
}

bool qsa_hip_wmma_active() { return qsa_prompt_attn_matrix_cores_requested(); }

bool qsa_prompt_attn_batch_gated(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                                 int64_t cap, const QsaShapes& s, const float* qf, uint16_t* o16, int64_t ld16, int64_t n_q,
                                 void* stream, bool* out_bf16) {
    (void) q; (void) pools; (void) ids; (void) steps; (void) cap; (void) s; (void) qf; (void) o16; (void) ld16; (void) n_q; (void) stream;
    return false;
}

bool qsa_prompt_attn_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                           int64_t cap, const QsaShapes& s, float* attn, int64_t n_q, void* stream) {
    if (n_q <= 0) return true;
    bool volta = false, turing = false, t75 = false;   // per call, from the CURRENT device (a layer split can mix Turing with newer cards)
    {   // sm_75 or newer: the MMA above compiles for both.  sm_80+ runs the cp.async kernel (launch_i8); Turing has
        // no cp.async, so it runs the v1 kernel (launch<1>, same accuracy, another summation order).  An older card
        // keeps the old kernel.
        // #371: the compute capability with its minor - sm_70 (V100) has no m16n8k8 (the kernels trap below sm_75)
        return false;   // gfx906: the tensor-core and WMMA kernels are not for it; the FP32 kernel runs
        static int cc[64] = {};
        int dev = 0;
        if (strata::rt::get_device(&dev) != strata::rt::Ok || dev < 0 || dev >= 64) { strata::rt::last_error(); return false; }
        if (cc[dev] == 0) {
            int major = 0, minor = 0;
            if (strata::rt::device_get_attribute(&major, strata::rt::DeviceAttr::ComputeMajor, dev) != strata::rt::Ok ||
                strata::rt::device_get_attribute(&minor, strata::rt::DeviceAttr::ComputeMinor, dev) != strata::rt::Ok) {
                strata::rt::last_error();
                return false;
            }
            // STRATA_QSA_WARP=1|attn (an A/B arm): the pre-sm_80 kernels on any card that has the Turing MMA (sm_75
            // and newer), as RTX 20 runs them.  A card below sm_75 has no m16n8k8: its builds hold a __trap() in those
            // kernels, so forcing them there killed the engine ("prefill copy_i32: unspecified launch failure" on a
            // Tesla P100); such a card ignores the switch and keeps the kernel it runs without it.
            const char* w = std::getenv("STRATA_QSA_WARP");
            const int real_cc = strata::cc_of(major, minor);
            cc[dev] = w && (!std::strcmp(w, "1") || !std::strcmp(w, "attn")) && real_cc >= 75 ? 75 : real_cc;
        }
        if (cc[dev] < 70) return false;
        volta = false;            // CUDA 13 builds without STRATA_EXPERIMENTAL_SM60 keep Tensor Core prompt attention
        if (cc[dev] < 75) return false;   // no Volta kernels in this build and the MMA kernels trap below sm_75: the caller's decode kernel runs (sm_70 in a q4-lite build without them)
        turing = cc[dev] < 80;
        t75 = cc[dev] == 75;      // a Turing card, or one run as such (STRATA_EMULATE_CC=75, STRATA_QSA_WARP=1)
    }
    // the tensor-core kernels are compiled out on AMD (its major version is not a CUDA sm); RDNA4 has its own int8-KV
    // matrix-core kernel, opt-in (STRATA_HIP_WMMA=1); everything else keeps the old kernel
    (void) turing; (void) volta;
    if (s.head_dim == HD && s.n_head == (int64_t) G * s.n_head_kv && cap > 0 && ids && steps && pools.page_table && hip_wmma_usable(n_q, cap)) {
        if (!qsa_pools_fp8(pools) && pools.k_q != nullptr && pools.v_q != nullptr && pools.k_scale != nullptr && pools.v_scale != nullptr &&
            pools.k_q4 == nullptr && pools.v_q4 == nullptr)
            return launch_wmma(q, pools, ids, steps, cap, s, attn, n_q, (strata::rt::Stream) stream);
        int dev = 0;
        if (strata::rt::get_device(&dev) == strata::rt::Ok && hip_wmma_arch(dev) == 1 && pa_halo_mode(dev) == 2 && !qsa_pools_fp8(pools)) {
            if (pools.k_q4 != nullptr && pools.v_q4 != nullptr)
                return launch_wmma_halo_kv<2>(q, pools, ids, steps, cap, s, attn, n_q, (strata::rt::Stream) stream);
            if (pools.k_q != nullptr && pools.k_scale != nullptr && pools.v_q4 != nullptr)
                return launch_wmma_halo_kv<3>(q, pools, ids, steps, cap, s, attn, n_q, (strata::rt::Stream) stream);
            // Halo's 16-bit WMMA path loads raw FP16. Keep BF16 on the format-aware fallback.
            if (pools.storage == memory::KvFormat::Fp16 && pools.k_pool != nullptr && pools.v_pool != nullptr &&
                pools.k_q == nullptr && pools.k_q4 == nullptr)
                return launch_wmma_halo_kv<0>(q, pools, ids, steps, cap, s, attn, n_q, (strata::rt::Stream) stream);
        }
    }
    if (n_q >= 16 && qsa_prompt_attn_rx6700_batch(q, pools, ids, steps, cap, s, attn, n_q, stream))
        return true;
    return false;
    if (s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !ids || !steps || !pools.page_table)
        return false;
    strata::rt::Stream st = (strata::rt::Stream) stream;
    if (pools.k_q4 != nullptr) {   // Q4_0 K and V (--kv q4_0): mode 4.  STRATA_PROMPT_ATTN_Q4=0: the old kernel (A/B)
        static const bool q4_off = [] {
            const char* v = std::getenv("STRATA_PROMPT_ATTN_Q4");
            return v != nullptr && v[0] == '0';
        }();
        // Turing runs mode 4 as pairs of m16n8k8 MMAs (another summation order than the FP32 kernel it replaces): manual
        // opt-in STRATA_PROMPT_ATTN_Q4_TC=1 (#1581, c3c: qsa_prompt_attn_parity at 4096/512 and 1500/512 on an RTX 2080 Super).
        static const bool q4_tc = [] {
            const char* v = std::getenv("STRATA_PROMPT_ATTN_Q4_TC");
            return v != nullptr && v[0] == '1';
        }();
        if (q4_off || volta || (turing && !q4_tc) || pools.v_q4 == nullptr) return false;
        return launch<4>(q, pools, ids, steps, cap, s, attn, n_q, st);
    }
    if (qsa_pools_fp8(pools) && pools.k_q != nullptr && pools.v_q4 == nullptr) {   // --kv fp8: E4M3 bytes, mode 5 (fp16 tensor-core kernel; Volta: the decode path)
        if (!pools.v_q || !pools.k_scale || !pools.v_scale || volta) return false;
        return launch<5>(q, pools, ids, steps, cap, s, attn, n_q, st);
    }
    if (pools.k_q != nullptr && pools.v_q4 != nullptr) {   // hybrid K8V4: int8 K + dequantized-q4 V
        if (!pools.k_scale) return false;
        if (volta) return launch70<3>(q, pools, ids, steps, cap, s, attn, n_q, st);
        return launch<3>(q, pools, ids, steps, cap, s, attn, n_q, st);
    }
    if (pools.k_q != nullptr) {
        if (!pools.v_q || !pools.k_scale || !pools.v_scale) return false;
        // STRATA_PROMPT_ATTN_V1=1 (debug): the first version, same accuracy, another summation order - the control
        // for how far the model amplifies an FP32-level change.  Turing always takes it: v2's cp.async does not
        // exist before sm_80.
        static const bool v1 = std::getenv("STRATA_PROMPT_ATTN_V1") != nullptr;
        if (volta) return launch70<1>(q, pools, ids, steps, cap, s, attn, n_q, st);
        // Turing: v2 with register staging instead of cp.async, opt-in (STRATA_PA_V2T=1) until measured
        static const bool v2t = [] { const char* e = std::getenv("STRATA_PA_V2T"); return e != nullptr && e[0] == '1'; }();
        if (v1 || (turing && !v2t)) {
            // #1821 (xrip): v1 with the next chunk's rows prefetched in registers and K/V sharing one buffer (two blocks an
            // SM), the same bits.  STRATA_PA_V1_PREFETCH=0 / 1 forces it off / on; unset: a Turing card with
            // STRATA_SM75_PERF=1.
            static const int pf_env = [] { const char* e = std::getenv("STRATA_PA_V1_PREFETCH"); return e ? (std::atoi(e) != 0 ? 1 : 0) : -1; }();
            if (pf_env == 1 || (pf_env < 0 && t75 && strata::sm75_series())) return launch<1, true>(q, pools, ids, steps, cap, s, attn, n_q, st);
            return launch<1>(q, pools, ids, steps, cap, s, attn, n_q, st);
        }
        // STRATA_PROMPT_ATTN_IMMA (sm_80+): both products on INT8 tensor cores (prompt_attn_i8v3_kernel).  ON by default since 0.2.7 on every
        // card that has them (Ampere and newer, CUDA builds; not Turing, Volta or Pascal, which have no int8 m16n8k32 MMA this kernel needs):
        // +1.6% / +1.8% prompt at 8K / 16K on the RTX PRO 5000 (sm_120) and +1.1% / +1.3% at 8K / 16K on 2x RTX A4000 (sm_86), decode unchanged,
        // 5 pairs each; another summation order (~1e-7), so a near-tie can flip a prompt's first token.  Sm_80, 8.9, 9.0 and the datacentre
        // Blackwells run the same kernel unmeasured.  STRATA_PROMPT_ATTN_IMMA=0 is the off switch (the v2 i8 kernel of 0.2.6), =1 as the default.
        if (g_pa_imma < 0) {
            const char* v = std::getenv("STRATA_PROMPT_ATTN_IMMA");
            g_pa_imma = v == nullptr ? 2 : (v[0] == '1' ? 1 : 0);   // 2: the default (on where the kernel can run)
        }
        if (!turing && (g_pa_imma == 1 || (g_pa_imma == 2 && strata::prompt_attn_imma_default(false, 80, strata::qwen_defaults_026())))) {
            static const int p2_mode = [] { const char* v = std::getenv("STRATA_PROMPT_ATTN_P2"); return v ? std::atoi(v) : 0; }();
            (void) p2_mode;
            strata::dispatch::Stats::get().note("kv_prompt_int8_imma");
            return launch_i8v3(q, pools, ids, steps, cap, s, attn, n_q, st);
        }
        strata::dispatch::Stats::get().note("kv_prompt_int8");
        return launch_i8(q, pools, ids, steps, cap, s, attn, n_q, st);
    }
    if (!pools.k_pool || !pools.v_pool) return false;
    if (volta && pools.storage==memory::KvFormat::Bf16)return false;
    if (volta) return launch70<0>(q, pools, ids, steps, cap, s, attn, n_q, st);
    // Return to the format-aware decode fallback. The legacy v1 kernel interprets every word as FP16.
    if(pools.storage==memory::KvFormat::Bf16)return false;
    return launch<0>(q, pools, ids, steps, cap, s, attn, n_q, st);
}

}  // namespace strata::kernels
