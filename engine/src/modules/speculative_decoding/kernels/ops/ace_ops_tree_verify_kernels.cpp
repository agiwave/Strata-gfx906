// src/kernels/cuda/tree_verify_kernels.cu - Spec S2 UBTree + Bole/TreeWY CUDA kernels.
//
// Standalone compilation unit (zero edits to verify_kernels.cu / dflash2.cu / qsa_decode_attn.cu).
// Every kernel compiles cleanly on sm_75..sm_120 and HIP with 0 stack spills and 0 odd-UR LDGSTS.
#include "strata/platform/runtime.hpp"
#include "strata/ace/kernel_refs.hpp"
#include "strata/quant/host_blocks.hpp"
#include "strata/kernels/tree_verify_kernels.hpp"
#include "strata/kernels/gdn_pairing.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/core/emulate.hpp"
#include "strata/core/geometry.hpp"
#define STRATA_Q81_FASTMATH_DIV 1
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace strata::kernels {
namespace {

constexpr int S = 128;
static_assert(S == strata::core::kCompiledGeometry.ssm_state_size,
              "tree_verify_kernels is compiled for core/geometry.hpp");
constexpr int kDf2TopK = 16;
constexpr int kKvQ8Group = 64;

void check(const char* what) {
    const strata::rt::Error e = strata::rt::last_error();
    if (e != strata::rt::Ok) {
        std::fprintf(stderr, "tree_verify_kernels (%s): %s\n", what, strata::rt::error_string(e));
        std::exit(1);
    }
}








// ============================================================================
// 1a. Exact Logits Tail-Mass Sink (crushes out-of-top16 chimeras on tree forks)
// ============================================================================


constexpr int kTailParts = 16;





// ============================================================================
// 1. Zero-Retrain DFlash2 UBTree Best-First Selector (1 block of 256 threads)
// ============================================================================


// ============================================================================
// 2. Tree-Aware GDN Conv1D (d_conv=4) + SiLU + L2-Norm (read-only hist)
// ============================================================================


// ============================================================================
// 3. 0-ULP Bit-Exact 1-Warp BV=8 Heavy-Child-Last DFS GDN Tree Verify (PDL)
//    Theorem: for any rooted tree of T <= 14, visiting each branching node's
//    heaviest child LAST and popping the saved parent state right before it
//    bounds stack depth <= 2 (exhaustively verified on all 5,914 trees T=1..8).
//    Grid: (h_v, S/8) = 512 CTAs; Block: 32 threads (1 warp, 0 __syncthreads).
//    SMEM: 9,280 B (< 10 KiB), STACK: 0 B, 0-ULP bitwise equal to gdn_step_norm_multi.
// ============================================================================
constexpr int kTreeDfsCols = 8;
constexpr int kTreeDfsRG = 4;
constexpr int kTreeDfsRPG = S / kTreeDfsRG;  // 32



struct TreeGdnQ81 { half2 ds; int8_t qs[32]; };







// ============================================================================
// 4. QSA Tree Ancestor Cell Append (zero change to qsa_decode_attn.cu!)
// ============================================================================






// ============================================================================
// 5. Batched GDN Tree Commit (Conv + State along arbitrary path[0..n_keep-1])
// ============================================================================


constexpr int kCommitCols = 32;
constexpr int kCommitRG = 4;
constexpr int kCommitRPG = S / kCommitRG;



// ============================================================================
// 6. In-Place QSA KV / Indexer / Tap Compaction (safe since path[k] >= k)
// ============================================================================








// ============================================================================
// 7. Fast 1-CTA Exact Top-4 + Softmax Probability Extractor for MTP Tree Fusion
// ============================================================================


}  // namespace

void df2_logits_tail_sink(const float* logits, int n_vocab, const float* topval, int rows,
                          float* out_log_z_tail, void* stream, float* part_scratch) {
    if (rows < 1 || rows > 15 || n_vocab < kDf2TopK)   // a 16-row block has 15 draft rows
        throw std::invalid_argument("df2_logits_tail_sink: rows must be in [1, 15] and n_vocab >= 16");
    strata::rt::Stream cs = (strata::rt::Stream) stream;
    if (part_scratch != nullptr) {
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("df2_logits_tail_sink_part_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3((unsigned) kTailParts, (unsigned) rows))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(cs), logits, n_vocab, part_scratch);
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("df2_logits_tail_sink_fin_kernel"), ::strata::rt::to_dim3(((unsigned) rows)), ::strata::rt::to_dim3((32)), (size_t)(0), (::strata::rt::Stream)(cs), part_scratch, topval, out_log_z_tail);
    } else {
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("df2_logits_tail_sink_kernel"), ::strata::rt::to_dim3(((unsigned) rows)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(cs), logits, n_vocab, topval, out_log_z_tail);
    }
    check("df2_logits_tail_sink");
}

void df2_select_tree(const float* hp, const float* unary, const int32_t* tok,
                     const uint16_t* pred_cb, const uint16_t* succ_cb, int rank, int rows,
                     const int32_t* anchor_tok, int32_t* out_tok, int32_t* out_parent,
                     int32_t* out_depth, uint32_t* out_anc, float* out_reach,
                     int32_t* flat_tok, float* flat_prob, void* stream, bool cb_q4,
                     const float* log_z_tail) {
    if (rank != 256) throw std::invalid_argument("df2_select_tree: selector rank must be 256");
    if (rows < 1 || rows >= kTreeMaxT) throw std::invalid_argument("df2_select_tree: rows must be in [1, 7]");
    if (cb_q4) {
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("df2_select_tree_kernel"), ::strata::rt::to_dim3((1)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), hp, unary, tok, pred_cb, succ_cb, rank, rows, anchor_tok,
            out_tok, out_parent, out_depth, out_anc, out_reach, flat_tok, flat_prob, log_z_tail);
    } else {
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("df2_select_tree_kernel"), ::strata::rt::to_dim3((1)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), hp, unary, tok, pred_cb, succ_cb, rank, rows, anchor_tok,
            out_tok, out_parent, out_depth, out_anc, out_reach, flat_tok, flat_prob, log_z_tail);
    }
    check("df2_select_tree");
}

void gdn_conv_l2_tree(const float* hist, const float* qkv, const float* w, float* h,
                      int C, int qk_heads, float eps, int T, const int32_t* d_parent, void* stream) {
    if (T < 1 || T > 32 || (C % S) != 0)
        throw std::invalid_argument("gdn_conv_l2_tree: invalid T or C");
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gdn_conv_l2_tree_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3((unsigned) (C / S), (unsigned) T))), ::strata::rt::to_dim3((S)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), hist, qkv, w, h, C, qk_heads, eps, d_parent);
    check("gdn_conv_l2_tree");
}

void gdn_tree_wy_norm(const float* state, const float* hbuf, int C, const float* gate,
                      const float* beta, const float* z, const float* gamma, float eps,
                      float* y, int h_k, int h_v, int T, const int32_t* d_parent,
                      const uint32_t* d_anc_mask, void* stream, void* xq_q8_1,
                      const int32_t* d_dfs_ops) {
    (void) d_anc_mask;
    if (T < 1 || T > 32) throw std::invalid_argument("gdn_tree_wy_norm: T out of range [1, 32]");
    if (d_dfs_ops == nullptr) throw std::invalid_argument("gdn_tree_wy_norm: d_dfs_ops required");
    (void) d_parent;
    strata::rt::Stream cs = static_cast<strata::rt::Stream>(stream);
    const strata::rt::Dim3 dfs_grid((unsigned) h_v, (unsigned) (S / kTreeDfsCols));
    if (T <= kTreeMaxT) {
        ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gdn_tree_dfs_split8_kernel"), dfs_grid, strata::rt::Dim3(32), 0, cs,
                   state, hbuf, C, gate, beta, y, h_k, h_v, T, d_dfs_ops);
    } else if (T <= 16) {
        ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gdn_tree_dfs_split8_kernel"), dfs_grid, strata::rt::Dim3(32), 0, cs,
                   state, hbuf, C, gate, beta, y, h_k, h_v, T, d_dfs_ops);
    } else {
        ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gdn_tree_dfs_split8_kernel"), dfs_grid, strata::rt::Dim3(32), 0, cs,
                   state, hbuf, C, gate, beta, y, h_k, h_v, T, d_dfs_ops);
    }
    const strata::rt::Dim3 norm_grid((unsigned) h_v, (unsigned) T);
    if (xq_q8_1 != nullptr) {
        ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gdn_tree_out_norm_kernel"), norm_grid, strata::rt::Dim3(S), 0, cs,
                   y, z, gamma, eps, h_v, reinterpret_cast<TreeGdnQ81*>(xq_q8_1));
    } else {
        ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gdn_tree_out_norm_kernel"), norm_grid, strata::rt::Dim3(S), 0, cs,
                   y, z, gamma, eps, h_v, static_cast<TreeGdnQ81*>(nullptr));
    }
    check("gdn_tree_wy_norm");
}

void qsa_tree_fill_sel_steps(const int32_t* step_in, int32_t* step_attn,
                             const uint32_t* d_anc_mask, int T, const QsaShapes& s, void* stream) {
    if (T < 1 || T > 32) throw std::invalid_argument("qsa_tree_fill_sel_steps: T out of range [1, 32]");
    const int32_t w_max = (int32_t) (s.idx_top_k + s.idx_block - 1);
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("qsa_tree_fill_sel_steps_kernel"), ::strata::rt::to_dim3((1)), ::strata::rt::to_dim3((32)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), step_in, step_attn, d_anc_mask, T, (int32_t) s.idx_block, w_max);
    check("qsa_tree_fill_sel_steps");
}

void qsa_tree_remap_sel_ids(int32_t* sel, const int32_t* step_in, const int32_t* step_attn,
                            const uint32_t* d_anc_mask, int T, int64_t cap, void* stream) {
    if (T < 1 || T > 32) throw std::invalid_argument("qsa_tree_remap_sel_ids: T out of range [1, 32]");
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("qsa_tree_remap_sel_ids_kernel"), ::strata::rt::to_dim3(((unsigned) T)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), sel, step_in, step_attn, d_anc_mask, cap);
    check("qsa_tree_remap_sel_ids");
}

void qsa_tree_append_ancestors(int32_t* sel, const int32_t* step_in, int32_t* step_attn,
                               const uint32_t* d_anc_mask, int T, int64_t cap, void* stream) {
    if (T < 1 || T > 32) throw std::invalid_argument("qsa_tree_append_ancestors: T out of range [1, 32]");
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("qsa_tree_append_ancestors_kernel"), ::strata::rt::to_dim3(((unsigned) T)), ::strata::rt::to_dim3((32)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), sel, step_in, step_attn, d_anc_mask, cap);
    check("qsa_tree_append_ancestors");
}

void gdn_tree_commit_layers(float* state_base, int64_t state_layer_stride, int64_t conv_offset,
                            const float* qkv_base, int64_t qkv_layer_stride,
                            const float* h_base, int64_t h_layer_stride,
                            const float* gate_base, const float* beta_base, int64_t gb_layer_stride,
                            int C, int h_k, int h_v, int n_layers, const int32_t* d_tree_commit,
                            void* stream) {
    if (n_layers <= 0) return;
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gdn_tree_conv_commit_layers_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3((unsigned) ((C + 255) / 256), (unsigned) n_layers))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), state_base, state_layer_stride, conv_offset, qkv_base, qkv_layer_stride, C, d_tree_commit);
    check("gdn_tree_conv_commit_layers");
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gdn_tree_state_commit_layers_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3((unsigned) h_v, (unsigned) (S / kCommitCols), (unsigned) n_layers))), ::strata::rt::to_dim3((strata::rt::Dim3(kCommitCols, kCommitRG))), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), state_base, state_layer_stride, h_base, h_layer_stride, gate_base, beta_base, gb_layer_stride,
        C, h_k, h_v, d_tree_commit);
    check("gdn_tree_state_commit_layers");
}

void qsa_tree_compact_kv_layers(const QsaTreeKvLayers& layers, int n_layers, const QsaShapes& s,
                                const int32_t* d_tree_commit, void* stream) {
    if (n_layers <= 0) return;
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("qsa_tree_compact_kv_layers_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3((unsigned) s.n_head_kv, (unsigned) n_layers))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), layers, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size, d_tree_commit);
    check("qsa_tree_compact_kv_layers");
}

void qsa_tree_compact_idx_raw_layers(float* idx_raw_base, int64_t layer_stride, int id_dim,
                                     int n_layers, const int32_t* d_tree_commit, void* stream) {
    if (n_layers <= 0) return;
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("qsa_tree_compact_idx_raw_layers_kernel"), ::strata::rt::to_dim3(((unsigned) n_layers)), ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), idx_raw_base, layer_stride, id_dim, d_tree_commit);
    check("qsa_tree_compact_idx_raw_layers");
}

void tap_tree_compact(float* tap_dev, int64_t row_floats, const int32_t* d_tree_commit, void* stream) {
    if (row_floats <= 0) return;
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("tap_tree_compact_kernel"), ::strata::rt::to_dim3(((unsigned) ((row_floats + 255) / 256))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), tap_dev, row_floats, d_tree_commit);
    check("tap_tree_compact");
}



struct alignas(16) MtpTop4Part {
    float   val[4];
    int32_t idx[4];
    float   lmax;
    float   lsum;
    float   pad[2];
};





void mtp_top4_prob(const float* logits, int n_vocab, const int32_t* dvocab,
                   int32_t* out_tok4, float* out_prob4, void* stream, void* scratch) {
    if (!logits || n_vocab <= 0 || !out_tok4 || !out_prob4) return;
    if (scratch != nullptr && n_vocab >= 4096) {
        auto* parts = static_cast<MtpTop4Part*>(scratch);
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("mtp_top4_stage1_kernel"), ::strata::rt::to_dim3((64)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(static_cast<strata::rt::Stream>(stream)), logits, n_vocab, parts);
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("mtp_top4_stage2_kernel"), ::strata::rt::to_dim3((1)), ::strata::rt::to_dim3((64)), (size_t)(0), (::strata::rt::Stream)(static_cast<strata::rt::Stream>(stream)), parts, 64, dvocab, out_tok4, out_prob4);
        check("mtp_top4_prob_64cta");
        return;
    }
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("mtp_top4_prob_kernel"), ::strata::rt::to_dim3((1)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(static_cast<strata::rt::Stream>(stream)), logits, n_vocab, dvocab, out_tok4, out_prob4);
    check("mtp_top4_prob");
}

}  // namespace strata::kernels
