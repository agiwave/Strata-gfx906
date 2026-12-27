// src/kernels/cuda/verify_kernels.cu - see include/strata/kernels/verify_kernels.hpp.
//
// The per-token arithmetic of every kernel here is transcribed from its single-token original (fused_gdn.cu,
// elementwise.cu) with the same operation order, so a verify window reproduces plain decode bit for bit.
#include "strata/platform/runtime.hpp"
#include "strata/ace/kernel_refs.hpp"
#include "strata/quant/host_blocks.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/gdn_pairing.hpp"
#include "strata/core/bw_dense_defaults.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/q4_opt.hpp"
#include "strata/core/ar_router_exact.hpp"
#include "strata/core/emulate.hpp"
#include "strata/core/sm120_series.hpp"
#define STRATA_Q81_FASTMATH_DIV 1   // #3948: the q8_1 stores divide as native_mmvq.cu (--use_fast_math) does, see q8_1_finite.hpp
// #606: q8_1_ds
#include "strata/kernels/window_start.hpp"  // KVA: the draft layer's window floor
#include "strata/kernels/gfx_arch.hpp"   // #3264: the gfx12 test of the multi-block head ops
#include "strata/kernels/pdl.hpp"
#include <algorithm>
#include <type_traits>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <utility>
#include <vector>

namespace strata::kernels {
namespace {

constexpr int S = 128;          // GDN state size
static_assert(S == strata::core::kCompiledGeometry.ssm_state_size, "verify_kernels is compiled for core/geometry.hpp");
constexpr int RG = 4;
constexpr int RPG = S / RG;

void check(const char* what) {
    const strata::rt::Error e = strata::rt::last_error();
    if (e != strata::rt::Ok) { std::fprintf(stderr, "%s: %s\n", what, strata::rt::error_string(e)); std::exit(1); }
}

// STRATA_GDN_STATE_ROUND (alesha-pro/Strata qwen4-max-sm86 aa2c4662, opt-in quality probe): round the GDN state to
// FP16 (1) or BF16 (2) on its way back to memory. The state is the largest thing the recurrence reads and writes per
// step; a narrower image trades a little accuracy (the probe prints its mode once) for a smaller state footprint.
// Off by default: every write below is bitwise the FP32 store unless the probe is on.  fused_gdn.cu's single-token
// step carries its own copy of the two device helpers (a header-level cuda_fp16.h include would clash with the
// __shfl_xor_sync overloads); sync_gdn_state_round, declared in verify_kernels.hpp, is defined here.



// `commit` (one token): the history then keeps it - [hist1, hist2, x_0], each thread its channel's, after reading them











// `fast` of gdn_ab_body: bit 0 = STRATA_SMALL_UNR bit 1 (gdn_ab_fast).  The q4_lite 2048-wide read (STRATA_Q4_OPT) takes it on CUDA, as before.  A
// HIP q4_lite build compiles it only for the STRATA_RDNA23 cards: there it also needs bit 1 (2), which gdn_ab_fast sets when q4_opt_enabled(), so
// every other AMD card reads a 2048-wide row as a build without the macro did.
#define STRATA_GDN_AB_Q4W(fast) (((fast) & 2) != 0)







// Wide tiled-8 GDN alpha/beta fallback (n_embd % 256 != 0): blockIdx.y covers 8-token tiles -> ZERO register spill.


// Wide K-burst GDN alpha/beta kernel (T = 9..64, n % 256 == 0): stages 8*256=2048 floats of X per sync across 4 tokens
// (bank-conflict-free xor-4 float4 SMEM, 100% coalesced global loads) and prefetches 8 BF16 uint4 weight chunks per warp
// in parallel before __syncthreads() (1 barrier total for n=2048). Preserves exact lane-order fmaf chain and warp
// butterfly of gdn_ab_body (0-ULP bit-exact, STACK:0 LOCAL:0 on sm_86/sm_120, portable to sm_75..121 and HIP).


// 143-amdk (STRATA_FUSE_CONVAB): the conv + L2 norm and the a/b projections in ONE launch.  They read different inputs (the qkv
// projection and the layer input) and write different outputs, so they only share a node: blocks [0, conv) run the conv body,
// the following blocks (token row 0 only) the a/b body, each exactly as its own kernel.


// State-only commit kernel: each head's 128 independent state columns are split across 4 blocks of 32 columns
// (48 * 4 = 192 blocks of 128 threads across all SMs, vs 48 blocks of 512 threads), with no sq/o/norm/z/y work.
// DBG (STRATA_DBG_GDN=1, #937): a window count the launch never allowed (n_keep is read from device memory; n_max is the
// rows the window holds) is reported and the commit skipped, where the fault would be a memory-aperture violation






// engine-latency: gdn_step_commit_kernel for every GDN layer of the commit in one launch (blockIdx.z = the layer); each
// layer's blocks run gdn_step_commit_body on that layer's state and rows, exactly as its own launch did


// STRATA_GDN_COMMIT_HI=1: drop the 4-blocks/SIMD (or 4-blocks/SM) launch bound so the compiler keeps each thread's 32
// state values in registers instead of spilling.  On gfx906 the default bounded kernel is 64 VGPRs with 72 spills and
// this is 138 VGPRs, 0 spills (9/9 paired service requests +2.2%..+2.4%, median 116.8 -> 119.5 tok/s).  It is on by
// default for gfx906 (arch_defaults.cpp) and opt-in on CUDA and other HIP cards (the kernel body and arithmetic are
// the same; measure each card).


// engine-latency: gdn_conv_commit_kernel for every GDN layer in one launch (blockIdx.y = the layer)




// S26 (STRATA_QFUSE=1): the q8_1 image of a 32-column block, written by the warp that holds those columns with
// native_quantize_q8_1_kernel's quantizer (the same XOR-tree max and sum, d = amax / 127, roundf(x / d), ds = (d, sum)).
struct GdnQ81 { half2 ds; int8_t qs[32]; };




// Deferred recurrence is an experimental rank-one expansion: it preserves FP32 storage but changes rounding.
// Each CTA owns one (slot, head), including its counter. No host-side phase decision enters graph capture.




// S25 (STRATA_GDN_SPLIT=1): the same recurrence with each head's 128 state columns over 4 blocks of 32 columns
// (128 threads: the same (column, row group) threads, each with the same 32 state rows), so 4x the blocks of
// gdn_step_norm_multi_kernel - which ran one 512-thread block per head (32 blocks) and read the 2 MB state of a layer
// at ~60 GB/s. Every column's arithmetic is the original's; the output norm, which needs all 128 columns of a head,
// moves to gdn_out_norm_kernel: this kernel leaves the unnormalized output `oc` in y and the second kernel sums the
// squares by the same warps (columns 32w..32w+31, the same butterfly) in the same order.
// S26: OUT = false (the commit, whose outputs nobody reads) drops the output reduction and its two barriers; the
// norm kernel below has the old kernel's code shape (S x RG threads, rg 0 holding oc), which makes it bitwise equal -
// the 128-thread version differed from the old kernel by 1 ulp in ~7% of the outputs.
constexpr int GS_COLS = 32;



// S26: the state-only replay (the commit) with its per-token inputs prefetched - gate, beta and the v column of every
// row up front, the next row's k / q while the current one computes. The arithmetic and its order are
// gdn_step_split_kernel<false>'s (gfx1151 harness: state bitwise equal; 44.5 -> 39.1 us at 1 row, 47.4 -> 40.5 at 2,
// 53.8 -> 42.9 at 4, h_v 48). With outputs the prefetch lost (register pressure), so the window keeps the plain split.

// y = oc * rsqrt(mean(oc^2) + eps) * gamma * sigmoid(z) per head and token: gdn_step_norm_multi_kernel's tail with its
// code shape (S x RG threads; rg 0 holds oc, the other row groups contribute 0 to wsum), reading oc from y

























// E = the widest element the row size divides into (16, 4 or 1 bytes): a Q6_K head row of 2560 values is 2100 bytes










// --pipeline-windows: the drafter's chain, teacher forced (see force_token)


}  // namespace

// STRATA_GDN_STATE_ROUND's host half (declared in verify_kernels.hpp, shared with fused_gdn.cu): reads the setting
// once (the first call wins) and pushes the mode to the device flag the kernels above test on every state write.
void sync_gdn_state_round() {
    static bool done = [] {
        const char* v = std::getenv("STRATA_GDN_STATE_ROUND");
        int m = 0;
        if (v) {
            if (v[0] == '1' || v[0] == 'f' || v[0] == 'F') m = 1;
            else if (v[0] == '2' || v[0] == 'b' || v[0] == 'B') m = 2;
        }
        if (m != 0) {
            std::fprintf(stderr, "strata: STRATA_GDN_STATE_ROUND=%d (%s quality probe active)\n", m, m == 1 ? "FP16" : "BF16");
        }
        return true;
    }();
    (void) done;
}

void fetch_blobs(const unsigned long long* src, const int32_t* n, uint8_t* dst, int64_t blob_bytes, int cap, void* stream,
                 const unsigned long long* dst2, int blocks) {
    if (cap <= 0) return;
    if (blob_bytes % 16 != 0) { std::fprintf(stderr, "fetch_blobs: blob size must be a multiple of 16\n"); std::exit(1); }
    const int grid = (blocks > 0 && blocks <= 48 * 8) ? blocks : (48 * 8);
    const void* const kernel =
        ::strata::ace::detail::lookup_cached("fetch_blobs_kernel", ::strata::ace::detail::join_keys());
    ::strata::rt::launch_kernel(::strata::ace::kref(kernel), ::strata::rt::to_dim3((grid)),
                                ::strata::rt::to_dim3((256)), (size_t)(0),
                                (::strata::rt::Stream) stream, src, n, dst,
                                (long long) (blob_bytes / 16), dst2);
    check("fetch_blobs");
}
void fetch_blobs(const unsigned long long* src, const int32_t* n, uint8_t* dst, int64_t blob_bytes, int cap, void* stream,
                 const unsigned long long* dst2) {
    fetch_blobs(src, n, dst, blob_bytes, cap, stream, dst2, 0);
}
void fetch_blobs(const unsigned long long* src, const int32_t* n, uint8_t* dst, int64_t blob_bytes, int cap, void* stream) {
    fetch_blobs(src, n, dst, blob_bytes, cap, stream, nullptr);
}

void res_patch(int32_t* table, const int32_t* pairs, int n, void* stream) {
    if (n <= 0) return;
    const void* const kernel =
        ::strata::ace::detail::lookup_cached("res_patch_kernel", ::strata::ace::detail::join_keys());
    ::strata::rt::launch_kernel(::strata::ace::kref(kernel),
                                ::strata::rt::to_dim3(((n + 255) / 256 < 64 ? (n + 255) / 256 : 64)),
                                ::strata::rt::to_dim3((256)), (size_t)(0),
                                (::strata::rt::Stream) stream, table, pairs, n);
    check("res_patch");
}

void rebase_ptrs(unsigned long long* ptr, const int32_t* n, uint8_t* base, int64_t blob_bytes, void* stream,
                 const unsigned long long* dst2) {
    const void* const kernel =
        ::strata::ace::detail::lookup_cached("rebase_ptrs_kernel", ::strata::ace::detail::join_keys());
    ::strata::rt::launch_kernel(::strata::ace::kref(kernel), ::strata::rt::to_dim3((1)),
                                ::strata::rt::to_dim3((128)), (size_t)(0),
                                (::strata::rt::Stream) stream, ptr, n,
                                (unsigned long long) base, (long long) blob_bytes, dst2);
    check("rebase_ptrs");
}
void rebase_ptrs(unsigned long long* ptr, const int32_t* n, uint8_t* base, int64_t blob_bytes, void* stream) {
    rebase_ptrs(ptr, n, base, blob_bytes, stream, nullptr);
}

void add_streams_broadcast(const float* h, const float* e, float* R, int64_t n_embd, int hc, int n_tok, void* stream) {
     ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_add_streams_broadcast_kernel_v0), ::strata::rt::to_dim3((strata::rt::Dim3((unsigned) ((n_embd * hc + 255) / 256), (unsigned) n_tok))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), h, e, R, n_embd, hc);
    check("add_streams_broadcast");
}

void ident_hits(const int32_t* ids, int n, int32_t* slot, int32_t* dst, int32_t* count, void* stream) {
    if (n < 1 || n > 1024) { std::fprintf(stderr, "ident_hits: n out of range\n"); std::exit(1); }
     ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_ident_hits_kernel_v0), ::strata::rt::to_dim3((1)), ::strata::rt::to_dim3((1024)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), ids, n, slot, dst, count);
    check("ident_hits");
}

namespace {

}  // namespace

void copy_row_to_first(const int32_t* row_dev, float* a, int64_t a_n, float* b, int64_t b_n, float* c, int64_t c_n,
                       void* stream) {
     ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_copy_row_to_first_kernel_v0), ::strata::rt::to_dim3((16)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), row_dev, a, a_n, b, b_n, c, c_n);
    check("copy_row_to_first");
}

void mtp_select(const float* R_src, int64_t R_stride, const int32_t* ids, const int32_t* row_dev, float* R_dst,
                int32_t* tok_dst, int32_t* out, int j, void* stream, const float* probs, float* out_p) {
     ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_mtp_select_kernel_v0), ::strata::rt::to_dim3((1)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), R_src, R_stride, ids, row_dev, R_dst, tok_dst, out, j,
                                                            probs, out_p);
    check("mtp_select");
}

void force_token(int32_t* tok, const int32_t* force, int j, void* stream) {
     ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_force_token_kernel_v0), ::strata::rt::to_dim3((1)), ::strata::rt::to_dim3((1)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), tok, force, j);
    check("force_token");
}

void gather_rows(const uint8_t* src, int64_t row_bytes, const int32_t* ids, int64_t n, uint8_t* dst, void* stream) {
    strata::rt::Stream s = (strata::rt::Stream) stream;
    if (row_bytes % 16 == 0) {
        // ACE 的 gather_rows_kernel 只注册了 uint4 模板实参（描述表键为 mangled 类型名）。
        const void* gdesc = ::strata_ace_desc_lookup("gather_rows_kernel", "HIP_vector_type<unsignedint,4u>");
        ::strata::rt::launch_kernel(gdesc ? gdesc : ::strata::ace::unsupported_kernel("gather_rows_kernel"), ::strata::rt::to_dim3((48 * 8)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(s), (const uint4*) src, row_bytes / 16, ids, n, (uint4*) dst);
    }
    else if (row_bytes % 4 == 0)
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gather_rows_kernel"), ::strata::rt::to_dim3((48 * 8)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(s), (const uint32_t*) src, row_bytes / 4, ids, n, (uint32_t*) dst);
    else
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gather_rows_kernel"), ::strata::rt::to_dim3((48 * 8)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(s), src, row_bytes, ids, n, dst);
    check("gather_rows");
}

void map_ids(int32_t* ids, const int32_t* table, int n, void* stream) {
     ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_map_ids_kernel_v0), ::strata::rt::to_dim3((1)), ::strata::rt::to_dim3((64)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), ids, table, n);
    check("map_ids");
}

void row_top_prob(const float* logits, int n_rows, int n_vocab, const int32_t* ids, float* probs, void* stream) {
     ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_row_top_prob_kernel_v0), ::strata::rt::to_dim3((n_rows)), ::strata::rt::to_dim3((1024)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), logits, n_vocab, ids, probs);
    check("row_top_prob");
}

uint64_t argmax_rows_scratch_bytes(int) { return 0; }
void argmax_rows(const float*, int, int, void*, int32_t*, void*) {
    std::fprintf(stderr, "argmax_rows: not built for this backend\n");
    std::exit(1);
}
void argmax_rows_val_idx(const float*, int, int, int, void*, float*, int32_t*, void*) {
    std::fprintf(stderr, "argmax_rows_val_idx: not built for this backend\n");
    std::exit(1);
}
void argmax_merge_halves(const float*, const int32_t*, const float*, const int32_t*, int, int32_t*, void*) {
    std::fprintf(stderr, "argmax_merge_halves: not built for this backend\n");
    std::exit(1);
}
uint64_t row_top_prob_scratch_bytes(int) { return 0; }
void row_top_prob_split(const float* logits, int n_rows, int n_vocab, const int32_t* ids, float* probs, void*,
                        void* stream) {
    row_top_prob(logits, n_rows, n_vocab, ids, probs, stream);
}

namespace {
// grid (kNonfiniteBlocks, rows): block b of row t scans [b * per_block, +per_block) and writes its own word.  The
// test is on the bits (exponent all ones), so --use_fast_math cannot fold it away.

}  // namespace

void logits_nonfinite_rows(const float* logits, int n_rows, int n, uint32_t* flags, void* stream) {
    if (n_rows <= 0 || n <= 0) return;
    const int per_block = (n + kNonfiniteBlocks - 1) / kNonfiniteBlocks;
     ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_logits_nonfinite_kernel_v0), ::strata::rt::to_dim3((strata::rt::Dim3((unsigned) kNonfiniteBlocks, (unsigned) n_rows))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), logits, n, per_block, flags);
    check("logits_nonfinite_rows");
}

namespace {

}  // namespace

void or_u32_rows(uint32_t* dst, const uint32_t* src, int n, void* stream) {
    if (n <= 0) return;
    const int blocks = (n + 255) / 256;
     ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_or_u32_rows_kernel_v0), ::strata::rt::to_dim3((strata::rt::Dim3((unsigned) blocks))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), dst, src, n);
    check("or_u32_rows");
}


bool multi_block_head_ops() {
    return false;
}

bool argmax_rows_wanted() {
    return false;
}

namespace {

}  // namespace

void window_ids(int32_t* steps, int n, int window, int32_t* ids, int64_t ids_stride, void* stream) {
     ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_window_ids_kernel_v0), ::strata::rt::to_dim3((strata::rt::Dim3(8, (unsigned) n))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), steps, window, ids, (long long) ids_stride);
    check("window_ids");
}

namespace {
// window_ids with a floor read from (mapped) memory when the kernel RUNS: the captured graph keeps the pointer, the
// value changes between sessions.  A floor of 0 gives window_ids' selection exactly (strata::kernels::window_start).

}  // namespace

void window_ids_floor(int32_t* steps, int n, int window, int32_t* ids, int64_t ids_stride, const int32_t* floor_cell,
                      void* stream) {
     ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_window_ids_floor_kernel_v0), ::strata::rt::to_dim3((strata::rt::Dim3(8, (unsigned) n))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), steps, window, ids, (long long) ids_stride,
                                                                                    floor_cell);
    check("window_ids_floor");
}

namespace {

}  // namespace

void window_ids_floors(int32_t* steps, int n, int window, int32_t* ids, int64_t ids_stride, const int32_t* floor_cells,
                       void* stream) {
     ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_window_ids_floors_kernel_v0), ::strata::rt::to_dim3((strata::rt::Dim3(8, (unsigned) n))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), steps, window, ids, (long long) ids_stride,
                                                                                     floor_cells);
    check("window_ids_floors");
}

void dense_steps(const int32_t* cells, int n, int32_t* steps, void* stream) {
     ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_dense_steps_kernel_v0), ::strata::rt::to_dim3((1)), ::strata::rt::to_dim3((64)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), cells, n, steps);
    check("dense_steps");
}

void gdn_conv_l2_multi(const float* history, const float* qkv, const float* conv_w, float* h, int channels,
                       int qk_heads, float eps, int n_tok, void* stream, int t_begin, bool commit) {
    if (!history || !qkv || !conv_w || !h || channels % S != 0 || n_tok < 1 || n_tok > kVerifyMaxT ||
        (commit && (n_tok != 1 || t_begin != 0))) {
        std::fprintf(stderr, "gdn_conv_l2_multi: invalid arguments\n");
        std::exit(1);
    }
     ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_gdn_conv_l2_multi_kernel_v0), ::strata::rt::to_dim3((strata::rt::Dim3((unsigned) (channels / S), (unsigned) n_tok))), ::strata::rt::to_dim3((S)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), const_cast<float*>(history), qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit);
    check("gdn_conv_l2_multi");
}

void gdn_conv_l2_groups(const GdnConvGroups& groups, const float* qkv, const float* conv_w, float* h,
                        int channels, int qk_heads, float eps, bool commit, void* stream) {
    if (groups.n < 1 || groups.n > kVerifyMaxT || !qkv || !conv_w || !h || channels <= 0 || channels % S != 0) {
        std::fprintf(stderr, "gdn_conv_l2_groups: invalid arguments\n");
        std::exit(1);
    }
    int max_tok = 0;
    for (int i = 0; i < groups.n; ++i) {
        if (!groups.conv[i] || groups.first[i] < 0 || groups.ntok[i] < 1 ||
            groups.first[i] + groups.ntok[i] > kVerifyMaxT || (commit && groups.ntok[i] != 1)) {
            std::fprintf(stderr, "gdn_conv_l2_groups: invalid group %d\n", i);
            std::exit(1);
        }
        if (groups.ntok[i] > max_tok) max_tok = groups.ntok[i];
    }
     ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_gdn_conv_l2_groups_kernel_v0), ::strata::rt::to_dim3((strata::rt::Dim3((unsigned) (channels / S), (unsigned) groups.n, (unsigned) max_tok))), ::strata::rt::to_dim3((S)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), groups, qkv, conv_w, h, channels, qk_heads, eps, commit);
    check("gdn_conv_l2_groups");
}

void gdn_conv_ab_multi(const float* history, const float* qkv, const float* conv_w, float* h, int channels, int qk_heads,
                       float eps, int n_tok, int t_begin, bool commit, const float* x, const uint16_t* w_alpha,
                       const uint16_t* w_beta, const float* dt, const float* ssm_a, float* gate, float* beta, int n_embd,
                       int h_v, void* stream) {
    if (!history || !qkv || !conv_w || !h || channels % S != 0 || n_tok < 1 || n_tok > kVerifyMaxT || n_embd % 8 != 0 ||
        (commit && (n_tok != 1 || t_begin != 0))) {
        std::fprintf(stderr, "gdn_conv_ab_multi: invalid arguments\n");
        std::exit(1);
    }
    if (n_tok > 8) {
        gdn_conv_l2_multi(history, qkv, conv_w, h, channels, qk_heads, eps, n_tok, stream, t_begin, commit);
        gdn_ab_multi(x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, stream);
        return;
    }
    const int conv_blocks = channels / S, ab_blocks = (2 * h_v + 1) / 2;
    const strata::rt::Dim3 grid((unsigned) (conv_blocks + ab_blocks), (unsigned) n_tok);
    strata::rt::Stream st = (strata::rt::Stream) stream;
    float* hist = const_cast<float*>(history);
    switch (n_tok) {
        case 1:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gdn_conv_ab_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((S)), (size_t)(0), (::strata::rt::Stream)(st), conv_blocks, hist, qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok); break;
        case 2:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gdn_conv_ab_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((S)), (size_t)(0), (::strata::rt::Stream)(st), conv_blocks, hist, qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok); break;
        case 3:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gdn_conv_ab_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((S)), (size_t)(0), (::strata::rt::Stream)(st), conv_blocks, hist, qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok); break;
        case 4:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gdn_conv_ab_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((S)), (size_t)(0), (::strata::rt::Stream)(st), conv_blocks, hist, qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok); break;
        case 5:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gdn_conv_ab_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((S)), (size_t)(0), (::strata::rt::Stream)(st), conv_blocks, hist, qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok); break;
        case 6:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gdn_conv_ab_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((S)), (size_t)(0), (::strata::rt::Stream)(st), conv_blocks, hist, qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok); break;
        default:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gdn_conv_ab_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((S)), (size_t)(0), (::strata::rt::Stream)(st), conv_blocks, hist, qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok); break;
    }
    check("gdn_conv_ab_multi");
}

void gdn_conv_commit(float* history, const float* qkv, int channels, const int32_t* n_keep, void* stream) {
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gdn_conv_commit_kernel"), ::strata::rt::to_dim3(((unsigned) ((channels + 255) / 256))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), history, qkv,
                                                                                                 channels, n_keep);
    check("gdn_conv_commit");
}

static bool gdn_commit_hi() {
    static const bool v = [] {
        const char* e = std::getenv("STRATA_GDN_COMMIT_HI");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return v;
}

void gdn_conv_commit_groups(const GdnConvCommitGroups& groups, const float* qkv, int channels, void* stream) {
    if (groups.n <= 0) return;
    const strata::rt::Dim3 grid((unsigned) ((channels + 255) / 256), (unsigned) groups.n);
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gdn_conv_commit_groups_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), groups, qkv, channels);
    check("gdn_conv_commit_groups");
}




void gdn_commit_slots(GdnGroups groups, int64_t stride, int64_t offset, const float* qkv, const float* hidden,
                      const float* gate, const float* beta, int channels, int keys, int heads, int rows, int layers, void* stream) {
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gdn_commit_slots_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3(heads, 5, layers * groups.n))), ::strata::rt::to_dim3((strata::rt::Dim3(32, RG))), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream)stream), groups, stride, offset, qkv, hidden, gate, beta, channels, keys, heads, rows, layers);
    check("gdn_commit_slots");
}
bool gdn_commit_layers(float* state, int64_t state_stride, int64_t conv_off, const float* qkv, int64_t qkv_stride,
                       const float* h, int64_t h_stride, const float* gate, const float* beta, int64_t gb_stride,
                       int conv_channels, int h_k, int h_v, int n_max, int n_layers, const int32_t* n_keep, void* stream) {
    sync_gdn_state_round();
    // the per-layer commit's kernel choice (gdn_step_norm_multi below): only its state-only kernel is batched here
    static const bool per_layer = [] {
        const char* sp = std::getenv("STRATA_GDN_SPLIT");
        const char* cs = std::getenv("STRATA_GDN_COMMIT_SPLIT");
        const char* dbg = std::getenv("STRATA_DBG_GDN");
        return (sp && std::atoi(sp) == 1) || (cs && cs[0] == '0') || (dbg && dbg[0] == '1');
    }();
    // n_max: the window's rows (kVerifyLongT with --lookup-max-t; both kernels loop over the kept rows, no per-row arrays)
    if (per_layer || n_layers <= 0 || n_layers > 65535 || n_max < 1 || n_max > kVerifyLongT || n_keep == nullptr ||
        h_v <= 0 || h_k <= 0 || h_v % h_k != 0)
        return false;
    strata::rt::Stream st = (strata::rt::Stream) stream;
     ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_gdn_conv_commit_layers_kernel_v0), ::strata::rt::to_dim3((strata::rt::Dim3((unsigned) ((conv_channels + 255) / 256), (unsigned) n_layers))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(st), state + conv_off, (long long) state_stride, qkv, (long long) qkv_stride, conv_channels, n_keep);
    if (gdn_commit_hi()) {
         ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_gdn_step_commit_layers_hi_kernel_v0), ::strata::rt::to_dim3((strata::rt::Dim3((unsigned) h_v, 4u, (unsigned) n_layers))), ::strata::rt::to_dim3((strata::rt::Dim3(32, RG))), (size_t)(0), (::strata::rt::Stream)(st), state, (long long) state_stride, h, (long long) h_stride, conv_channels, gate, beta, (long long) gb_stride,
            h_k, h_v, n_keep);
    } else
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gdn_step_commit_layers_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3((unsigned) h_v, 4u, (unsigned) n_layers))), ::strata::rt::to_dim3((strata::rt::Dim3(32, RG))), (size_t)(0), (::strata::rt::Stream)(st), state, (long long) state_stride, h, (long long) h_stride, conv_channels, gate, beta, (long long) gb_stride, h_k, h_v,
        n_keep);
    check("gdn_commit_layers");
    return true;
}

// BW-DENSE STRATA_SMALL_UNR bit 1: see gdn_ab_body (bw_dense_defaults.hpp: on for a 12.0 card, else off; the variable wins)
static int gdn_ab_fast() {
    static int per_dev[64];   // 0 unknown, else bit + 1
    const char* e = std::getenv("STRATA_SMALL_UNR");
    // HIP: bit 1 (STRATA_GDN_AB_Q4W) only with bit 0 and where q4_opt_enabled() (the STRATA_RDNA23 cards; a constant false without STRATA_Q4_OPT)
    const int b = e != nullptr ? (std::atoi(e) >> 1) & 1 : 0;
    return b != 0 && strata::core::q4_opt_enabled() ? 3 : b;
}
void gdn_ab_multi(const float* x, const uint16_t* w_alpha, const uint16_t* w_beta, const float* dt, const float* ssm_a,
                  float* gate, float* beta, int n_embd, int h_v, int n_tok, void* stream) {
    if (n_embd % 8 != 0 || n_tok < 1 || n_tok > kVerifyMaxT) {
        std::fprintf(stderr, "gdn_ab_multi: invalid arguments\n");
        std::exit(1);
    }
    if (n_tok > 8) {
        if ((n_embd & 255) == 0) {
            const strata::rt::Dim3 grid((unsigned) ((2 * h_v + 7) / 8), (unsigned) ((n_tok + 3) / 4));
             ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gdn_ab_wide_kburst_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok);
            check("gdn_ab_wide_kburst");
            return;
        }
        const strata::rt::Dim3 grid((unsigned) ((2 * h_v + 1) / 2), (unsigned) ((n_tok + 7) / 8));
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gdn_ab_tiled8_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((64)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, gdn_ab_fast());
        check("gdn_ab_tiled8");
        return;
    }
    const unsigned blocks = (unsigned) ((2 * h_v + 1) / 2);
    strata::rt::Stream st = (strata::rt::Stream) stream;
    static const bool slots = [] { const char* flag = std::getenv("STRATA_AD102_GDN_COMMIT"); return flag && flag[0] == '1'; }();
    if (slots && n_tok == 8 && n_embd == 2048) {
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gdn_ab_slots_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3(blocks, 4))), ::strata::rt::to_dim3((64)), (size_t)(0), (::strata::rt::Stream)(st), x, w_alpha, w_beta, dt, ssm_a, gate, beta, h_v);
        check("gdn_ab_slots");
        return;
    }
    switch (n_tok) {
        case 1:  ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_gdn_ab_multi_kernel_v0<1, true>), ::strata::rt::to_dim3((blocks)), ::strata::rt::to_dim3((64)), (size_t)(0), (::strata::rt::Stream)(st), x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, gdn_ab_fast()); break;
        case 2:  ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_gdn_ab_multi_kernel_v0<2, true>), ::strata::rt::to_dim3((blocks)), ::strata::rt::to_dim3((64)), (size_t)(0), (::strata::rt::Stream)(st), x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, gdn_ab_fast()); break;
        case 3:  ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_gdn_ab_multi_kernel_v0<3, true>), ::strata::rt::to_dim3((blocks)), ::strata::rt::to_dim3((64)), (size_t)(0), (::strata::rt::Stream)(st), x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, gdn_ab_fast()); break;
        case 4:  ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_gdn_ab_multi_kernel_v0<4, true>), ::strata::rt::to_dim3((blocks)), ::strata::rt::to_dim3((64)), (size_t)(0), (::strata::rt::Stream)(st), x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, gdn_ab_fast()); break;
        case 5:  ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_gdn_ab_multi_kernel_v0<5, true>), ::strata::rt::to_dim3((blocks)), ::strata::rt::to_dim3((64)), (size_t)(0), (::strata::rt::Stream)(st), x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, gdn_ab_fast()); break;
        case 6:  ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_gdn_ab_multi_kernel_v0<6, true>), ::strata::rt::to_dim3((blocks)), ::strata::rt::to_dim3((64)), (size_t)(0), (::strata::rt::Stream)(st), x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, gdn_ab_fast()); break;
        default:  ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_gdn_ab_multi_kernel_v0<kVerifyNarrowT, false>), ::strata::rt::to_dim3((blocks)), ::strata::rt::to_dim3((64)), (size_t)(0), (::strata::rt::Stream)(st), x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, gdn_ab_fast()); break;
    }
    check("gdn_ab_multi");
}

void gdn_step_norm_groups_deferred(const GdnDeferredGroups& groups, const float* h, int C, const float* gate,
        const float* beta, const float* z, const float* gamma, float eps, float* y, int hk, int hv, void* stream) {
    if (groups.n < 1 || groups.n > kVerifyMaxT || !h || !gate || !beta || !z || !gamma || !y || hk <= 0 || hv <= 0 || hv % hk || C < S * (2 * hk + hv)) {
        std::fprintf(stderr, "gdn_step_norm_groups_deferred: invalid arguments\n"); std::abort();
    }
    for (int i = 0; i < groups.n; ++i) {
        if (!groups.state[i] || !groups.deferred[i] || groups.ntok[i] != 1 || groups.first[i] < 0 || groups.first[i] >= kVerifyMaxT) {
            std::fprintf(stderr, "gdn_step_norm_groups_deferred: invalid group %d\n", i); std::abort();
        }
    }
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gdn_deferred_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3((unsigned)hv, (unsigned)groups.n))), ::strata::rt::to_dim3((strata::rt::Dim3(S, RG))), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream)stream), groups, h, C, gate, beta, z, gamma, eps, y, hk, hv);
    check("gdn_step_norm_groups_deferred");
}

void gdn_deferred_flush(float* state, GdnDeferredHead* deferred, int hv, void* stream) {
    if (!state || !deferred || hv <= 0) { std::fprintf(stderr, "gdn_deferred_flush: invalid arguments\n"); std::abort(); }
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gdn_deferred_flush_kernel"), ::strata::rt::to_dim3(((unsigned)hv)), ::strata::rt::to_dim3((strata::rt::Dim3(S, RG))), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream)stream), state, deferred, hv);
    check("gdn_deferred_flush");
}


void gdn_step_norm_groups(const GdnGroups& groups, const float* h, int conv_channels, const float* gate, const float* beta,
                          const float* z, const float* gamma, float eps, float* y, int h_k, int h_v, bool commit,
                          void* stream, bool state_only) {
    sync_gdn_state_round();
    if (groups.n < 1 || groups.n > kVerifyMaxT || !h || !gate || !beta || !z || !gamma || !y || h_k <= 0 || h_v % h_k) {
        std::fprintf(stderr, "gdn_step_norm_groups: invalid arguments\n");
        std::exit(1);
    }
    for (int i = 0; i < groups.n; ++i)
        if (!groups.state[i] || groups.ntok[i] < 1 || groups.ntok[i] > kVerifyMaxT || (commit && !groups.keep[i])) {
            std::fprintf(stderr, "gdn_step_norm_groups: invalid group %d\n", i);
            std::exit(1);
        }
    const strata::rt::Dim3 g1((unsigned) h_v, (unsigned) groups.n), b1(S, RG);
    // the kernel gdn_step_norm_multi picks for these calls: a window's rows (all outputs, no keep) or a commit of
    // one-row groups (keep, t_out_begin 0)
    if (commit)
         ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_gdn_step_norm_multi_kernel_v0<false, false>), ::strata::rt::to_dim3((g1)), ::strata::rt::to_dim3((b1)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), nullptr, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, 0, nullptr, state_only ? kVerifyMaxT : 0, nullptr, groups);
    else
         ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_gdn_step_norm_multi_kernel_v0<true, false>), ::strata::rt::to_dim3((g1)), ::strata::rt::to_dim3((b1)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), nullptr, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, 0, nullptr, 0, nullptr, groups);
    check("gdn_step_norm_groups");
}

void gdn_step_norm_groups_q8(const GdnGroups& groups, const float* h, int conv_channels, const float* gate, const float* beta,
                             const float* z, const float* gamma, float eps, float* y, int h_k, int h_v, bool commit,
                             void* stream, bool state_only, void* xq_out) {
    if (state_only || xq_out == nullptr) {
        gdn_step_norm_groups(groups, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, commit, stream, state_only);
        return;
    }
    if (groups.n < 1 || groups.n > kVerifyMaxT || !h || !gate || !beta || !z || !gamma || !y || h_k <= 0 || h_v % h_k) {
        std::fprintf(stderr, "gdn_step_norm_groups_q8: invalid arguments\n");
        std::exit(1);
    }
    for (int i = 0; i < groups.n; ++i)
        if (!groups.state[i] || groups.ntok[i] < 1 || groups.ntok[i] > kVerifyMaxT || (commit && !groups.keep[i])) {
            std::fprintf(stderr, "gdn_step_norm_groups_q8: invalid group %d\n", i);
            std::exit(1);
        }
    const strata::rt::Dim3 g1((unsigned) h_v, (unsigned) groups.n), b1(S, RG);
    if (commit)
         ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_gdn_step_norm_multi_kernel_v0<false, true>), ::strata::rt::to_dim3((g1)), ::strata::rt::to_dim3((b1)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), nullptr, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, 0, nullptr, 0, (GdnQ81*) xq_out, groups);
    else
         ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_gdn_step_norm_multi_kernel_v0<true, true>), ::strata::rt::to_dim3((g1)), ::strata::rt::to_dim3((b1)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), nullptr, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, 0, nullptr, 0, (GdnQ81*) xq_out, groups);
    check("gdn_step_norm_groups_q8");
}

void gdn_step_norm_multi(float* state, const float* h, int conv_channels, const float* gate, const float* beta,
                         const float* z, const float* gamma, float eps, float* y, int h_k, int h_v, int n_tok,
                         const int32_t* n_keep, void* stream, int t_out_begin, void* xq_out) {
    sync_gdn_state_round();
    GdnQ81* const xq = static_cast<GdnQ81*>(xq_out);   // S26: non-null = also the outputs' q8_1 (STRATA_QFUSE)
    // n_tok: up to kVerifyLongT (a long window's second token group replays the state from its first token); the
    // default kernels loop over the tokens, the STRATA_GDN_SPLIT ones hold kVerifyMaxT per thread
    static const int split_min_t = [] {
        if (const char* v = std::getenv("STRATA_GDN_SPLIT")) {
            if (v[0] == '\0' || v[0] == '0') return 0;
            const int n = std::atoi(v);
            return n > 1 ? n : 2;
        }
        return 0;
    }();
    const bool split = split_min_t > 0;
    if (!state || !h || !gate || !beta || !z || !gamma || !y || h_k <= 0 || h_v % h_k || n_tok < 1 ||
        n_tok > (split ? kVerifyMaxT : kVerifyLongT)) {
        std::fprintf(stderr, "gdn_step_norm_multi: invalid arguments\n");
        std::exit(1);
    }
    // S26: the split runs where it is faster (n_tok >= split_min_t; STRATA_GDN_SPLIT=16 keeps T<=15 on single-kernel
    // fused path for fresh decode while saturating all 82 SMs with 128 blocks at T=16..64!)
    if (split && (t_out_begin >= n_tok ? (n_tok >= split_min_t) : (n_tok - t_out_begin >= split_min_t))) {
        const strata::rt::Dim3 grid((unsigned) h_v, S / GS_COLS), block(GS_COLS, RG);
        constexpr int kReplayWideT = kVerifyMaxT > 16 ? 16 : kVerifyMaxT;
        if (t_out_begin >= n_tok && n_tok <= kReplayWideT) {   // no outputs (the commit): the state only
            if (n_tok > kVerifyNarrowT)
                 ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gdn_state_replay_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((block)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), state, h, conv_channels, gate, beta, h_k, h_v, n_tok, n_keep);
            else
                 ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gdn_state_replay_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((block)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), state, h, conv_channels, gate, beta, h_k, h_v, n_tok, n_keep);
        } else if (t_out_begin >= n_tok) {
            if (n_keep != nullptr) {
                 ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gdn_step_commit_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3((unsigned) h_v, 4u))), ::strata::rt::to_dim3((strata::rt::Dim3(32, RG))), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), state, h, conv_channels, gate, beta, h_k, h_v, n_keep, n_tok);
            } else {
                 ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gdn_step_split_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((block)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), state, h, conv_channels, gate, beta, y, h_k, h_v, n_tok, nullptr, t_out_begin);
            }
        } else {
             ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gdn_step_split_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((block)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), state, h, conv_channels, gate, beta, y, h_k, h_v, n_tok, n_keep, t_out_begin);
            const strata::rt::Dim3 ng((unsigned) h_v, (unsigned) (n_tok - t_out_begin));
            if (xq)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gdn_out_norm_kernel"), ::strata::rt::to_dim3((ng)), ::strata::rt::to_dim3((strata::rt::Dim3(S, RG))), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), z, gamma, eps, y, h_v, n_tok, n_keep, t_out_begin, xq);
            else  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gdn_out_norm_kernel"), ::strata::rt::to_dim3((ng)), ::strata::rt::to_dim3((strata::rt::Dim3(S, RG))), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), z, gamma, eps, y, h_v, n_tok, n_keep, t_out_begin, nullptr);
        }
        check("gdn_step_norm_multi (split)");
        return;
    }
    static const bool commit_split = [] {
        const char* e = std::getenv("STRATA_GDN_COMMIT_SPLIT");
        return !e || e[0] != '0';
    }();
    if (commit_split && n_keep != nullptr && t_out_begin >= n_tok) {
        static const bool dbg = [] { const char* e = std::getenv("STRATA_DBG_GDN"); return e && e[0] == '1'; }();
        if (dbg)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gdn_step_commit_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3((unsigned) h_v, 4u))), ::strata::rt::to_dim3((strata::rt::Dim3(32, RG))), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), state, h, conv_channels, gate, beta, h_k, h_v, n_keep, n_tok);
        else  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gdn_step_commit_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3((unsigned) h_v, 4u))), ::strata::rt::to_dim3((strata::rt::Dim3(32, RG))), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), state, h, conv_channels, gate, beta, h_k, h_v, n_keep, n_tok);
        check("gdn_step_commit");
        return;
    }
    const strata::rt::Dim3 g1((unsigned) h_v), b1(S, RG);
    const bool all_out = n_keep == nullptr && t_out_begin <= 0;
    // 原生内核第 16 个参数是默认空的 GdnGroups（grp.n==0 表示单槽非分组形态）；
    // ACE 适配器与 filter 也按 16 参读取，必须显式补传空组。
    const strata::kernels::GdnGroups empty_groups{};
    if (xq && t_out_begin < n_tok) {
        if (all_out)  ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_gdn_step_norm_multi_kernel_v0<true, true>), ::strata::rt::to_dim3((g1)), ::strata::rt::to_dim3((b1)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), state, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, n_tok, nullptr, 0, xq, empty_groups);
        else  ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_gdn_step_norm_multi_kernel_v0<false, true>), ::strata::rt::to_dim3((g1)), ::strata::rt::to_dim3((b1)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), state, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, n_tok, n_keep, t_out_begin, xq, empty_groups);
    } else if (all_out) {
         ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_gdn_step_norm_multi_kernel_v0<true, false>), ::strata::rt::to_dim3((g1)), ::strata::rt::to_dim3((b1)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), state, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, n_tok, nullptr, 0, nullptr, empty_groups);
    } else {
         ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_gdn_step_norm_multi_kernel_v0<false, false>), ::strata::rt::to_dim3((g1)), ::strata::rt::to_dim3((b1)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), state, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, n_tok, n_keep, t_out_begin, nullptr, empty_groups);
    }
    check("gdn_step_norm_multi");
}

/* 供 ACE 统一网关登记热算子：宿主侧 &kernel 与 <<<...>>> 传给 hipLaunchKernel
 * 的 func 是同一内核句柄地址，仅 4 行胶水，不改动任何内核启动点。 */

namespace {
// the GPU's clock in ns (the same sources as gpu_stamp_kernel)




// the overlapped split's hand-off wait, bounded: spin until *flag >= value, or give up after timeout_ns (0: never),
// marking *err = 1 (mapped) so the host fails the window instead of using a stale hand-off.  The window's later
// kernels still run (on whatever the hand-off buffer holds) so the graph completes and no stream is left hanging.




// wait_flag_ge, with the GPU's clock as it arrives (t_in) and as it leaves (t_out), either may be null

}  // namespace

void wait_handoff(const uint32_t* flag, uint32_t value, uint32_t* err, unsigned long long timeout_ns, void* stream) {
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("wait_handoff_kernel"), ::strata::rt::to_dim3((1)), ::strata::rt::to_dim3((1)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), flag, value, err, timeout_ns);
    check("wait_handoff");
}

void handoff_publish(float* dst, const float* a, int64_t na, const float* b, int64_t nb, const float* c, int64_t nc,
                     uint32_t* counter, uint32_t* flag, void* stream, const uint32_t* drop) {
    const int64_t n = na + nb + nc;
    if (n <= 0 || dst == nullptr || counter == nullptr || flag == nullptr) {
        std::fprintf(stderr, "handoff_publish: invalid arguments\n");
        std::exit(1);
    }
    const int64_t nb256 = (n + 255) / 256;
    const int blocks = (int) (nb256 < 64 ? nb256 : 64);
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("handoff_publish_kernel"), ::strata::rt::to_dim3((blocks)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), dst, a, na, b, nb, c, nc, counter, flag, drop);
    check("handoff_publish");
}

namespace {
// one thread per window entry: up to kVerifyNarrowT tokens x 10 routed experts (80), so 128 (#646 had 64: a window of
// 7+ tokens lost its last entries).  A window of 9..16 rows (up to 160 entries) runs the same kernel on 256 threads;
// one block size per window class, so a narrow window launches exactly the 128-thread kernel it always did.
constexpr int kResidentPlanNarrow = 128;
constexpr int kResidentPlanMax =
    (kVerifyMaxT * (int) strata::core::kCompiledGeometry.n_expert_used > 512) ? 1024
    : (kVerifyMaxT > 16 ? 512 : (kVerifyMaxT > kVerifyNarrowT ? 256 : kResidentPlanNarrow));
static_assert(kVerifyNarrowT * 10 <= kResidentPlanNarrow, "resident_plan: one thread per entry");
static_assert(kVerifyMaxT == 128 || kVerifyMaxT * (int) strata::core::kCompiledGeometry.n_expert_used <= kResidentPlanMax, "resident_plan: one thread per entry");
// the parallel scan keeps one partial sum per warp in s_wsum[NT / 32] and packs (entries << 16 | groups) in an int
static_assert(kResidentPlanMax <= 1024 && kResidentPlanMax % 32 == 0, "resident_plan: at most 32 warps");
static_assert(kResidentPlanMax < 32768, "resident_plan: the packed entry count must stay below 2^15");


// ---- qwen4-opt (alesha-pro/Strata 0d42d69f1a): the 256 x 8 router fused with the all-resident expert plan.
// t1 and w64 kernels use zero __match_any_sync and work identically (0-ULP) on HIP gfx1201 (R9700)!
// FAST_MATH=false (default, STRATA_AR_ROUTER_EXACT=0): stock IEEE expf / div (100% byte-identical).
// FAST_MATH=true  (opt-in,  STRATA_AR_ROUTER_EXACT=1): .ftz subnormal flush + __expf + div.full.ftz.f32,
//                 matching native_router.cu (--use_fast_math: --ftz=true --prec-div=false).


















// The same plan in one block of 128 threads (n <= 128): thread i owns entry i. Groups are the distinct experts in
// order of first occurrence; group g's entries are its occurrences in increasing i - exactly the loop above
// (S26: the one-thread loop took ~44 us per call on gfx1151, 48 per window).






}  // namespace

void resident_plan(const int32_t* ids, int n_entries, int k, const int32_t* res_layer, int n_expert,
                   const uint8_t* cache_base, const unsigned long long* slot_off, long long blob, int32_t* plan,
                   long long capx, uint32_t* skip, uint32_t ring, void* stream, uint32_t* plan_err,
                   bool allow_partial) {
    if (allow_partial) {
        if (n_entries > kResidentPlanNarrow) {
            if (kResidentPlanMax > kResidentPlanNarrow && n_entries <= kResidentPlanMax)
                 ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_resident_plan_kernel_v0<kResidentPlanMax, true>), ::strata::rt::to_dim3((1)), ::strata::rt::to_dim3((kResidentPlanMax)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), ids, n_entries, k, res_layer, n_expert, cache_base, slot_off,
                                                                  blob, plan, capx, skip, ring, plan_err);
            else {
                std::fprintf(stderr, "resident_plan: %d entries, at most %d\n", n_entries, kResidentPlanMax);
                std::exit(1);
            }
        } else {
             ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_resident_plan_kernel_v0<kResidentPlanNarrow, true>), ::strata::rt::to_dim3((1)), ::strata::rt::to_dim3((kResidentPlanNarrow)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), ids, n_entries, k, res_layer, n_expert, cache_base, slot_off,
                                                                  blob, plan, capx, skip, ring, plan_err);
        }
    } else {
        if (n_entries > kResidentPlanNarrow) {
            if (kResidentPlanMax > kResidentPlanNarrow && n_entries <= kResidentPlanMax)
                 ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_resident_plan_kernel_v0<kResidentPlanMax, false>), ::strata::rt::to_dim3((1)), ::strata::rt::to_dim3((kResidentPlanMax)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), ids, n_entries, k, res_layer, n_expert, cache_base, slot_off,
                                                                  blob, plan, capx, skip, ring, plan_err);
            else {
                std::fprintf(stderr, "resident_plan: %d entries, at most %d\n", n_entries, kResidentPlanMax);
                std::exit(1);
            }
        } else {
             ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_resident_plan_kernel_v0<kResidentPlanNarrow, false>), ::strata::rt::to_dim3((1)), ::strata::rt::to_dim3((kResidentPlanNarrow)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), ids, n_entries, k, res_layer, n_expert, cache_base, slot_off,
                                                                  blob, plan, capx, skip, ring, plan_err);
        }
    }
    check("resident_plan");
}
                                // q4_opt_enabled() switches on (t1 / m4 / m8 / w64, as on CUDA); the router_gemv kernels are CUDA-only
void mtp_greedy_select_prob(const float*, int, const int32_t*, const float*, int64_t, const int32_t*,
                            float*, int32_t*, float*, int32_t*, int32_t*, int, float*, void*, void*) {}
bool route_and_plan_256x8_supported() {
    return false;
}
void route_and_plan_256x8(const float* logits, int32_t* ids, float* weights, int n_tok,
                          const int32_t* res_layer, const uint8_t* cache_base,
                          const unsigned long long* slot_off, long long blob, int32_t* plan,
                          long long capx, void* stream, uint32_t* plan_err) {
    (void)logits; (void)ids; (void)weights; (void)n_tok; (void)res_layer; (void)cache_base;
    (void)slot_off; (void)blob; (void)plan; (void)capx; (void)stream; (void)plan_err;
}
bool router_gemv_and_plan_256x8_enabled() { return false; }
bool router_gemv_and_plan_256x8(const float*, int64_t, const uint16_t*, float*, int64_t, const uint16_t*, float*, int64_t,
                                int32_t*, float*, int, bool, const int32_t*, const uint8_t*, const unsigned long long*,
                                long long, int32_t*, long long, uint32_t*, uint32_t*, void*) { return false; }
void resident_hits_plan(const int32_t* ids, int n_entries, int k, const int32_t* res_layer, int n_expert,
                        const uint8_t* cache_base, const unsigned long long* slot_off, long long blob, int32_t* plan,
                        long long capx, void* stream) {
    if (n_entries > kResidentPlanNarrow) {
        if (kResidentPlanMax > kResidentPlanNarrow && n_entries <= kResidentPlanMax)
             ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("resident_hits_plan_kernel"), ::strata::rt::to_dim3((1)), ::strata::rt::to_dim3((kResidentPlanMax)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), ids, n_entries, k, res_layer, n_expert, cache_base, slot_off, blob, plan, capx);
        else {
            std::fprintf(stderr, "resident_hits_plan: %d entries, at most %d\n", n_entries, kResidentPlanMax);
            std::exit(1);
        }
    } else {
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("resident_hits_plan_kernel"), ::strata::rt::to_dim3((1)), ::strata::rt::to_dim3((kResidentPlanNarrow)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), ids, n_entries, k, res_layer, n_expert, cache_base, slot_off, blob, plan, capx);
    }
    check("resident_hits_plan");
}
void resident_plan_pcie(const int32_t* ids, int n_entries, int k, const int32_t* res_layer, int n_expert,
                        const uint8_t* cache_base, const unsigned long long* slot_off, long long blob,
                        const unsigned long long* host_alias_layer, int max_m, int32_t* plan, long long capx,
                        long long dst2_off, uint32_t* skip, uint32_t ring, uint32_t* dev_skip_host, void* stream) {
    strata::rt::Stream st = (strata::rt::Stream) stream;
    if (n_expert <= 0 || n_entries < 0 || n_entries > kResidentPlanMax || n_entries > capx || k <= 0 || max_m < 0 ||
        res_layer == nullptr || host_alias_layer == nullptr || plan == nullptr) {
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("resident_plan_pcie_fallback_kernel"), ::strata::rt::to_dim3((1)), ::strata::rt::to_dim3((1)), (size_t)(0), (::strata::rt::Stream)(st), skip, dev_skip_host);
        check("resident_plan_pcie_fallback");
        return;
    }
    if (n_entries > kResidentPlanNarrow) {
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("resident_plan_pcie_kernel"), ::strata::rt::to_dim3((1)), ::strata::rt::to_dim3((kResidentPlanMax)), (size_t)(0), (::strata::rt::Stream)(st), ids, n_entries, k, res_layer, n_expert, cache_base, slot_off, blob, host_alias_layer, max_m,
            plan, capx, dst2_off, skip, ring, dev_skip_host);
    } else {
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("resident_plan_pcie_kernel"), ::strata::rt::to_dim3((1)), ::strata::rt::to_dim3((kResidentPlanNarrow)), (size_t)(0), (::strata::rt::Stream)(st), ids, n_entries, k, res_layer, n_expert, cache_base, slot_off, blob, host_alias_layer, max_m,
            plan, capx, dst2_off, skip, ring, dev_skip_host);
    }
    check("resident_plan_pcie");
}
void route_tail_renorm(const int32_t* ids, float* weights, const int32_t* res_layer, int n_tok, int k, int n_expert,
                       int tail_rank, void* stream) {
    const int n_entries = n_tok * k;
    if (tail_rank <= 0 || n_entries <= 0) return;
    if (n_entries > kResidentPlanNarrow) {
        if (kResidentPlanMax > kResidentPlanNarrow && n_entries <= kResidentPlanMax)
             ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("route_tail_renorm_kernel"), ::strata::rt::to_dim3((1)), ::strata::rt::to_dim3((kResidentPlanMax)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), ids, weights, res_layer, n_tok, k, n_expert, tail_rank);
        else {
            std::fprintf(stderr, "route_tail_renorm: %d entries, at most %d\n", n_entries, kResidentPlanMax);
            std::exit(1);
        }
    } else {
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("route_tail_renorm_kernel"), ::strata::rt::to_dim3((1)), ::strata::rt::to_dim3((kResidentPlanNarrow)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), ids, weights, res_layer, n_tok, k, n_expert, tail_rank);
    }
    check("route_tail_renorm");
}
void wait_flag_ge_or(const uint32_t* flag, uint32_t value, const uint32_t* skip, void* stream) {
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("wait_flag_ge_or_kernel"), ::strata::rt::to_dim3((1)), ::strata::rt::to_dim3((1)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), flag, value, skip);
    check("wait_flag_ge_or");
}
void copy_i32_from_mapped_unless(int32_t* dst, const int32_t* src, long long n, const uint32_t* skip, uint32_t value,
                                 void* stream) {
    if (n <= 0) return;
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("copy_i32_unless_kernel"), ::strata::rt::to_dim3((1)), ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), dst, (const volatile int32_t*) src, (int) n, skip, value);
    check("copy_i32_from_mapped_unless");
}
void copy_or_zero_from_mapped(float* dst, const float* src, long long n, const uint32_t* skip, uint32_t value,
                              void* stream) {
    if (n <= 0) return;
    const long long n4 = n / 4;
    const int blocks = (int) ((n4 + 255) / 256 < 64 ? (n4 + 255) / 256 : 64);
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("copy_or_zero_kernel"), ::strata::rt::to_dim3((blocks)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), (float4*) dst, (const volatile float4*) src, n4, skip,
                                                                    value);
    check("copy_or_zero_from_mapped");
}

namespace {

}  // namespace
void wait_copy_i32_from_mapped(const uint32_t* flag, uint32_t value, int32_t* dst, const int32_t* src, int64_t n,
                               void* stream) {
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("wait_copy_i32_kernel"), ::strata::rt::to_dim3((1)), ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), flag, value, dst, src, (int) n);
    check("wait_copy_i32_from_mapped");
}

void wait_flag_ge(const uint32_t* flag, uint32_t value, void* stream) {
     ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_wait_flag_ge_kernel_v0), ::strata::rt::to_dim3((1)), ::strata::rt::to_dim3((1)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), flag, value);
    check("wait_flag_ge");
}

namespace {
constexpr unsigned kL2PfChunk = 16384;   // bytes one bulk prefetch covers
// BW-5: one thread per 16 KiB chunk (strided); the hint is asynchronous, so the kernel itself ends in a few microseconds
// while the L2 fills.  Nothing is read into registers and nothing is written.

}  // namespace

void l2_prefetch_ranges(const L2PrefetchSet& set, void* stream) {
    if (set.n <= 0) return;
    L2PrefetchSet s = set;
    unsigned total = 0;
    for (int i = 0; i < s.n; ++i) {
        s.first_chunk[i] = total;
        total += (unsigned) ((s.bytes[i] + kL2PfChunk - 1) / kL2PfChunk);
    }
    s.first_chunk[s.n] = total;
    if (total == 0) return;
    static const int blocks_env = [] { const char* e = std::getenv("STRATA_L2_PF_BLOCKS"); return e != nullptr ? std::atoi(e) : 8; }();
    const unsigned blocks = (unsigned) std::max(1, std::min(blocks_env, 64));
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("l2_prefetch_kernel"), ::strata::rt::to_dim3((blocks)), ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), s, total);
    check("l2_prefetch_ranges");
}

void wait_flag_ge_stamped(const uint32_t* flag, uint32_t value, unsigned long long* t_in, unsigned long long* t_out,
                          void* stream) {
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("wait_flag_ge_stamped_kernel"), ::strata::rt::to_dim3((1)), ::strata::rt::to_dim3((1)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), flag, value, t_in, t_out);
    check("wait_flag_ge_stamped");
}

void embedding_gather_dev(const uint8_t* codes, const float* scales, const float* offsets, const int32_t* tokens,
                          int n_tok, int64_t n, int code_bits, int code_bias, int group_elems, uint64_t row_codes,
                          uint64_t row_groups, float* out, void* stream) {
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("embedding_gather_dev_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3((unsigned) ((n + 255) / 256), (unsigned) n_tok))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), codes, scales, offsets, tokens, n, code_bits, code_bias,
                                                           group_elems, row_codes, row_groups, out);
    check("embedding_gather_dev");
}

void broadcast_streams(const float* x, float* R, int64_t n_embd, int hc, int n_tok, void* stream) {
     ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_broadcast_streams_kernel_v0), ::strata::rt::to_dim3((strata::rt::Dim3((unsigned) ((n_embd * hc + 255) / 256), (unsigned) n_tok))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), x, R, n_embd, hc);
    check("broadcast_streams");
}

void hc_mean_streams(const float* R, float* out, int64_t n_embd, int hc, void* stream) {
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("hc_mean_streams_kernel"), ::strata::rt::to_dim3(((unsigned) ((n_embd + 255) / 256))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), R, out, n_embd, hc);
    check("hc_mean_streams");
}

void route_marginal_stats(const int32_t* ids, int n, int k, unsigned long long* acc, void* stream) {
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("route_marginal_stats_kernel"), ::strata::rt::to_dim3((1)), ::strata::rt::to_dim3((32)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), ids, n, k, acc);
    check("route_marginal_stats");
}

void copy_indexed(float* dst, const float* src, int64_t stride, const int32_t* index, int64_t n, void* stream) {
    const unsigned blocks = (unsigned) ((n + 255) / 256 < 64 ? (n + 255) / 256 : 64);
     ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_copy_indexed_kernel_v0), ::strata::rt::to_dim3((blocks)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), dst, src, stride, index, n);
    check("copy_indexed");
}

// a GPU timestamp (ns, %globaltimer) into buf[i] - the verify window's stage profiler.  Pdl: launched inside a PDL
// stretch, the stamp lets the next kernel launch at once and takes its time when the one before it has finished.
namespace {

}  // namespace
namespace {

}  // namespace
void gpu_noop(void* stream) {  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("noop_kernel"), ::strata::rt::to_dim3((1)), ::strata::rt::to_dim3((32)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream)); }
void gpu_stamp(unsigned long long* buf, int i, void* stream) {
    if (pdl_scope()) ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gpu_stamp_kernel"), strata::rt::Dim3(1), strata::rt::Dim3(1), 0, (strata::rt::Stream) stream, buf, i);
    else  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gpu_stamp_kernel"), ::strata::rt::to_dim3((1)), ::strata::rt::to_dim3((1)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), buf, i);
}

namespace {

}  // namespace
void copy_rows_strided(float* dst, const float* src, int64_t rows, int64_t w, int64_t src_w, void* stream) {
    if (rows <= 0 || w <= 0) return;
    if ((w & 3) || (src_w & 3) || src_w < w || ((uintptr_t) dst & 15) || ((uintptr_t) src & 15)) {
        std::fprintf(stderr, "copy_rows_strided: widths must be multiples of 4 floats (src_w >= w), pointers 16-byte "
                             "aligned\n");
        std::exit(1);
    }
    const long long total = (long long) rows * (w / 4);
    const unsigned blocks = (unsigned) ((total + 255) / 256 < 256 ? (total + 255) / 256 : 256);
     ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_copy_rows_strided_kernel_v0), ::strata::rt::to_dim3((blocks)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), (float4*) dst, (const float4*) src, rows,
                                                                         (int) (w / 4), (int) (src_w / 4));
    check("copy_rows_strided");
}

// ---- programmatic dependent launch (pdl.hpp)
bool& pdl_scope() {
    static thread_local bool on = false;
    return on;
}

bool pdl_supported() {
    return false;   // HIP; or a CUDA runtime without the capture-dependency query pdl_launch_ok needs
}




void gdn_mixer_coop_init_r97() {
}

bool gdn_mixer_coop_r97(float* state, const float* conv_hist, const float* qkv, const float* conv_w,
                        float* h_out, const float* xm, const uint16_t* wa, const uint16_t* wb,
                        const float* dt, const float* ssm_a, float* gate_out, float* beta_out,
                        const float* z, const float* gamma, float eps, float* y_out,
                        int conv_channels, int h_k, int h_v, int n_tok, void* xq_out, void* stream) {
    (void) state; (void) conv_hist; (void) qkv; (void) conv_w; (void) h_out; (void) xm;
    (void) wa; (void) wb; (void) dt; (void) ssm_a; (void) gate_out; (void) beta_out;
    (void) z; (void) gamma; (void) eps; (void) y_out; (void) conv_channels;
    (void) h_k; (void) h_v; (void) n_tok; (void) xq_out; (void) stream;
    return false;
}

}  // namespace strata::kernels
