// include/strata/core/block_types.hpp - 共享宿主块状态/缓冲区类型（框架/基础设施头，不是计算模块公共头）。
// 模型模块、计算块模块与 memory/session 基础设施共用这些纯数据结构；模型层编排声明保留在 qwen4 模块私有 layer.hpp。
#pragma once
#include "strata/memory/kv_format.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/shared_kv_plan.hpp"
#include "strata/kernels/gr.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/ple.hpp"
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>
namespace strata::core {
struct Doorbell;
struct ModelGeometry;
struct QsaState;
struct SessionState;

struct SharedKvStats {
    int64_t total_pages = 0;
    int64_t used_pages = 0;
    int64_t peak_used_pages = 0;
    int64_t page_size = 4;
    uint64_t pool_bytes = 0;
    uint64_t alloc_ops = 0;
    uint64_t free_ops = 0;
    uint64_t cow_page_copies = 0;
    uint64_t prefix_share_calls = 0;
    uint64_t prefix_shared_pages = 0;
    uint64_t evict_ops = 0;
    uint64_t evicted_pages = 0;
};

struct SharedKvLayer {
    uint16_t* k_pool = nullptr;
    uint16_t* v_pool = nullptr;
    int8_t*   k_q = nullptr;
    int8_t*   v_q = nullptr;
    uint16_t* k_scale = nullptr;
    uint16_t* v_scale = nullptr;
    uint8_t*  k_q4 = nullptr;
    uint8_t*  v_q4 = nullptr;
};

struct SharedKvArena {
    int device = 0;
    int kv_format = strata::kernels::kKvInt8;
    bool kv_rot = false;
    int64_t n_qsa_layers = 0;
    int64_t qsa_ord0 = 0;
    int64_t total_pages = 0;
    int64_t page_size = 4;
    int64_t n_head_kv = 2;
    int64_t head_dim = 256;

    void* device_buf = nullptr;
    uint64_t device_bytes = 0;
    std::vector<SharedKvLayer> layers;

    // Per-page byte strides for each active pool array (up to 4: k, v, k_scale, v_scale)
    int n_arrays = 0;
    size_t array_page_bytes[4] = {};

    // B2 (STRATA_SHARED_IDX_POOL=1): pooled CoW FP32 idx_pooled plane carved inside device_buf
    // (1:1 bijection with KV pages: logical block b == logical KV page b -> phys page via page_table).
    bool idx_pooled_enabled = false;
    size_t idx_page_bytes = 0;
    std::vector<float*> idx_pooled;

    std::mutex mu;
    SharedKvPageCore core;

    SharedKvArena() = default;
    SharedKvArena(const SharedKvArena&) = delete;
    SharedKvArena& operator=(const SharedKvArena&) = delete;
    ~SharedKvArena();

    SharedKvStats stats();
    int64_t free_pages();
    void note_eviction(int64_t pages_freed);
    void* layer_array_ptr(int64_t local_layer, int array_idx) const;
    float* layer_idx_pooled_ptr(int64_t local_layer) const;
};

struct SharedKvBinding {
    std::shared_ptr<SharedKvArena> arena;
    int32_t* host_page_table = nullptr;  // pinned if possible, else heap
    bool host_pinned = false;
    int32_t* dev_page_table = nullptr;   // owned by SessionState arena (fixed address)
    int64_t max_pages = 0;
    int64_t active_pages = 0;

    SharedKvBinding() = default;
    SharedKvBinding(const SharedKvBinding&) = delete;
    SharedKvBinding& operator=(const SharedKvBinding&) = delete;
    ~SharedKvBinding();
};

/// Configuration passed optionally to session_bytes / session_init for shared paged KV and/or slim batch slots.
/// When `arena` is null and `borrow_scratch` is true (STRATA_SLOT_SLIM), the session borrows `share_rope_from`
/// and omits unused single-token scratch arenas (0-ULP).
struct SharedKvSessionConfig {
    std::shared_ptr<SharedKvArena> arena;
    const QsaState* share_rope_from = nullptr;
    bool borrow_scratch = false;
    const SessionState* scratch_owner = nullptr;
};

struct GdnBuffers {
    // the activation, in the formats the contract asks for.  BOTH quantized images are produced for every
    // layer, because WHICH ONE A WEIGHT WANTS IS A PROPERTY OF THE WEIGHT and the pack mixes them by layer -
    // `attn_qkv` alone is IQ4_XS on 13 layers, Q3_K on 18, Q4_K on 4 and S2 on 1.
    uint8_t* x_q8k = nullptr;      ///< n_embd, block_q8_K
    uint8_t* x_q8_0 = nullptr;     ///< n_embd, block_q8_0
    uint16_t* x_bf16 = nullptr;    ///< n_embd, bf16 bits

    // the qkv path
    float* qkv = nullptr;          ///< conv_channels
    float* conv_out = nullptr;     ///< conv_channels
    float* h = nullptr;            ///< conv_channels = silu(conv_out), and it IS q|k|v in place

    // the per-head scalars and the recurrence
    float* alpha = nullptr;        ///< h_v
    float* beta = nullptr;         ///< h_v
    float* gate = nullptr;         ///< h_v
    float* o = nullptr;            ///< h_v * S
    float* z = nullptr;            ///< value_dim
    float* y = nullptr;            ///< value_dim
    uint8_t* y_q8k = nullptr;      ///< value_dim, block_q8_K
    uint8_t* y_q8_0 = nullptr;     ///< value_dim, block_q8_0

    // the recurrent state, which outlives the call
    float* state = nullptr;        ///< S * h_v * S
    float* conv_state = nullptr;   ///< conv_channels * (d_conv-1)
};

struct MoEBuffers {
    uint16_t* x_bf16 = nullptr;   ///< n_embd, for the ROUTER's weight, which is BF16
    uint16_t* x_f16 = nullptr;    ///< n_embd, for the SHARED EXPERT's weights (see the note in `moe_layer`)
    float* logits = nullptr;      ///< n_expert
    int* ids = nullptr;           ///< k
    float* weights = nullptr;     ///< k
    float* shared = nullptr;      ///< n_embd
    float* sh_scratch = nullptr;  ///< shared_expert_scratch_bytes(n_ff): the shared expert's own scratch
    uint8_t* x_q8_0 = nullptr;    ///< n_embd, block_q8_0 - the shared expert's weights want Q8_0 on the layers
                                  ///< whose types are Q2_0/Q4_0/Q5_0/Q8_0/IQ4_NL, which is most of them
    uint8_t* x_q8k = nullptr;     ///< n_embd, block_q8_K - and Q8_K on the K-quant ones
};

struct QsaState {
    memory::KvFormat storage=memory::KvFormat::Fp16;
    uint16_t* k_pool = nullptr;      ///< [page][kv_head][page_size][head_dim] fp16 (null in INT8 mode)
    uint16_t* v_pool = nullptr;
    /// Plan v0.3 P7: INT8 KV (qsa_set_kv_int8). Codes [page][kv_head][page_size][head_dim], one FP16 scale per 64.
    bool kv_int8 = false;
    int8_t* k_q = nullptr;
    int8_t* v_q = nullptr;
    uint16_t* k_scale = nullptr;
    uint16_t* v_scale = nullptr;
    /// PR #21: Q4_0 KV with Walsh-Hadamard rotation (qsa_set_kv_q4, kv_q4.hpp): 144 B per cell and head
    bool kv_q4 = false;
    uint8_t* k_q4 = nullptr;
    uint8_t* v_q4 = nullptr;
    /// Hybrid K8V4: K in INT8 (unrotated - the scores stay exact), V in rotated Q4_0 (kv_q4.hpp): 816 B per cell.
    /// Uses k_q/k_scale + v_q4. Mode 0 only (no KV streaming, no ring); under this setting the MTP drafter's
    /// ring state stays plain INT8, so the block movers never see the hybrid layout.
    bool kv_hybrid = false;
    /// K and V go through kv_q4.hpp's Walsh-Hadamard rotation before they are stored, the queries too, the output
    /// back: always for Q4_0, for INT8 by qsa_set_kv_int8_rotate (spreads outlier channels over the scale groups)
    bool kv_rot = false;
    int32_t* page_table = nullptr;   ///< (n_pages,) logical page -> physical page (-1: not resident, streamed)
    int64_t n_pages = 0;
    int64_t max_cells = 0;

    /// KV STREAMING (docs/kv-streaming-design.md, `kv_stream.hpp`). `kv_mode` 0: every page in VRAM, identity
    /// table (n_slots == n_pages, no host copy). 1: streamed - the authoritative K/V in `host`, `n_slots` pages
    /// in VRAM, `map` resolves the selection's blocks on device. 2: a ring (the MTP drafter's window) - `n_slots`
    /// pages at `block % n_slots`, with the host copy for a resume. The pool pointers above point at the slots.
    int kv_mode = 0;
    int64_t n_slots = 0;
    /// The elastic K/V (qsa_set_kv_elastic): this state's pools are in a VMM range mapped only as far as the
    /// context needs - its index in layer.cpp's registry; -1: carved from the arena as before.
    int32_t kv_elastic = -1;
    /// S10 Shared Paged KV Pool (#9057): non-null when this state shares physical pages from a SharedKvArena.
    std::shared_ptr<SharedKvBinding> shared_kv;
    int32_t shared_kv_layer_idx = -1;
    strata::kernels::KvHostPools host;
    // The device aliases in `host` are not necessarily CPU addresses.  These
    // bounds identify the allocation from which those aliases were carved.
    uint8_t* host_cpu_base = nullptr;
    uint8_t* host_device_base = nullptr;
    size_t host_allocation_bytes = 0;
    strata::kernels::KvStreamMap map;
    int64_t idx_pooled_rows = 0;     ///< rows of `idx_pooled` (states without an indexer, e.g. MTP drafter, keep 2)
    bool idx_pooled_f16 = false;     ///< Metal: pooled indexer keys stored as fp16 (2 B/elem instead of 4 B)
    int64_t kv_ring_cells = 0;       ///< Metal: MTP draft KV ring capacity in cells (0 = full linear max_cells)
    int64_t* kv_ring_pos = nullptr;  ///< Metal: logical cell index stored in each physical ring slot [kv_ring_cells] (-1 = empty)

    float* idx_tail = nullptr;       ///< (idx_block - 1, idx_dim): the raw tail of the block being filled
    float* idx_dead = nullptr;       ///< (idx_dim,): the spare slot's key, CONSTANT for the sequence
    float* idx_pooled = nullptr;     ///< (max_cells/idx_block + 2, idx_dim) or SharedKvArena pooled rows when shared
    float* idx_pooled_allocation = nullptr;
    size_t idx_pooled_allocation_bytes = 0;
    int8_t* idx_pooled_q8 = nullptr;         ///< STRATA_E12_DECODE=1: split-plane INT8 shadow [idx_pooled_rows, idx_dim]
    uint32_t* idx_pooled_q8_meta = nullptr;  ///< STRATA_E12_DECODE=1: packed {f16 scale, bf16_ru r_eff} [idx_pooled_rows]
    float* idx_pooled_host_cpu = nullptr;    ///< STRATA_E12_DECODE_HOST_FP32=1: pinned UVA host backing for idx_pooled
    bool idx_pooled_shared = false;  ///< STRATA_SHARED_IDX_POOL=1: idx_pooled lives in SharedKvArena (paged via page_table)
    int32_t* idx_block_pos = nullptr;

    float* cos_tab = nullptr;        ///< (max_cells, n_rot/2), built on the HOST in float64
    bool owns_rope = false;          ///< built the table above (not borrowed with share_rope): it releases it
    float* sin_tab = nullptr;

    /// THE PER-TOKEN COUNTS, IN DEVICE MEMORY - the whole reason this layer can be a graph.  `qsa_step_fill`
    /// computes all four from the position, so one H2D per token updates every count every kernel needs.
    int32_t* step = nullptr;
    int32_t* attention_status = nullptr; ///< per-layer device status, captured D2H to host_step[kStepCount]
    /// The rope positions, (n_head,) int32, all equal to the current position.  `rope_neox_apply` reads its
    /// positions from the DEVICE, so a host scalar here would be an illegal access (and uncapturable).
    int32_t* pos_dev = nullptr;

    /// PINNED HOST STAGING AT FIXED ADDRESSES, and they are not an optimisation.  The uploads in `qsa_layer`
    /// copy FROM these, so a CUDA graph captures the SOURCE POINTER - and the first version of the layer filled
    /// a stack array and a local `std::vector` instead.  Those addresses are dead by the time the graph is
    /// replayed, which is this project's own recorded pitfall ("graph inputs live at fixed addresses") walked
    /// straight into: the replay would read whatever the stack held, and the step counts would be wrong in a way
    /// that looks like a working token.
    ///
    /// Pinned as well as fixed, because a pageable source would make `cudaMemcpyAsync` a synchronous staged
    /// copy and give back the overlap the doorbell protocol exists for.
    int32_t* host_step = nullptr;    ///< (kStepCount + 1,) pinned; final element is attention status
    int32_t* host_pos = nullptr;     ///< (n_head,) pinned
};

struct QsaBuffers {
    uint8_t* x_q8_0 = nullptr;     ///< n_embd, block_q8_0 - `attn_q` is Q2_0, whose vec_dot_type is Q8_0
    uint8_t* x_q8k = nullptr;      ///< n_embd, block_q8_K - the three K-quant projections
    uint16_t* x_bf16 = nullptr;    ///< n_embd - the two BF16 indexer projections
    float* q_full = nullptr;       ///< n_head * 2 * head_dim: the raw `attn_q` output, q | gate per head
    float* qcur = nullptr;         ///< n_head * head_dim: the FIRST half of each head, contiguously
    float* kcur = nullptr;         ///< n_head_kv * head_dim
    float* vcur = nullptr;         ///< n_head_kv * head_dim
    float* idx_raw = nullptr;      ///< idx_key_dim: NEVER normed and NEVER rotated
    float* q_idx = nullptr;        ///< idx_q_heads * idx_key_dim
    float* cell_scores = nullptr;  ///< max_cells
    int32_t* ids = nullptr;        ///< cap = qsa_selection_width(kTopkMaxCells, s)
    uint16_t* k_scratch = nullptr; ///< cap * n_head_kv * head_dim
    uint16_t* v_scratch = nullptr;
    float* attn = nullptr;         ///< n_head * head_dim
    uint16_t* attn16 = nullptr;    ///< n_head * head_dim, for a fp16-activation consumer
    /// `attn * sigmoid(gate)` in f32 and then in Q8_K - what `attn_output` ACTUALLY wants.  Its weights are
    /// Q4_K/Q5_K/Q6_K, whose `vec_dot_type` is Q8_K, and the fp16 path is worth 0.66-1.41% against the
    /// reference.  `docs/activation-contract.md`.
    float* attn32 = nullptr;
    uint8_t* attn_q8k = nullptr;
    float* attn_scratch = nullptr;   ///< plan v0.3 P3: split-K decode attention partials
};

struct Doorbell {
    int64_t n_embd = 0;
    int64_t k = 0;
    // the HOST's view
    float* h_x_f = nullptr;        ///< n_embd
    int32_t* h_ids = nullptr;      ///< k
    float* h_weights = nullptr;    ///< k
    uint32_t* h_seq = nullptr;     ///< 1
    /// Plan v0.3 P3 token graph: the HOST's answer.  The host writes the ring value it has served (after the
    /// pool's output is in place); the device's `doorbell_wait` spins until the flag equals the ring.
    uint32_t* h_flag = nullptr;    ///< 1
    // the DEVICE's view of the same bytes
    float* d_x_f = nullptr;
    int32_t* d_ids = nullptr;
    float* d_weights = nullptr;
    uint32_t* d_seq = nullptr;
    uint32_t* d_flag = nullptr;
};

struct BlockBuffers {
    float* R = nullptr;                       ///< (hc, n_embd)
    float* mixed = nullptr;                   ///< n_embd: what the mixer consumes
    float* block_out = nullptr;               ///< n_embd: what a half produces
    float* inject = nullptr;                  ///< hc: `gr_read`'s per-stream injection, reused per half
    /// Plan v0.3 P3 fused GR: the FFN half's injection lives here (the attention half's stays in `inject`),
    /// because the fused read of one half reads the other half's injection while writing its own.
    float* inject2 = nullptr;                 ///< hc
    float* gr_rs = nullptr;                   ///< hc: the fused read's per-stream 1/rms
    uint8_t* head_q8k = nullptr;              ///< `q8k_bytes(n_embd)`: the head's Q8_K activation image
    strata::kernels::GrWorkspace gr;          ///< `gr_read`'s scratch

    /// THE HALF-LEVEL C1 ORACLE, and it is a HOST buffer of `(2 * n_embd + 2 * hc + n_head * head_dim)` floats
    /// PER LAYER: `[0, n_embd)` the attention half's `block_out`, `[n_embd, 2*n_embd)` the MoE half's, the two
    /// `hc`-vectors of `inject`, and finally the QSA layers' PRE-GATE attention (`n_head * head_dim`, unused by
    /// GDN).  The residual ladder (`session_loop`'s `dump_layers`) says WHICH LAYER diverges; this says which
    /// stage, and it is the only way to separate the reference's `linear_attn_out-<l>` from its `ffn_out-<l>`
    /// without re-deriving one of them.  The copies are issued from inside `block_layer_pre`/`_post`, so they
    /// are recorded as nodes of the per-layer captured graph and replay with the layer they belong to.  Null
    /// means no dumping, which is the default and costs nothing.
    float* dump = nullptr;
};

struct PleRun {
    /// Null when the PLE is not wired (no table, or a pack without `blk.1.ple_*`).  Then `block_layer_pre`
    /// SKIPS the module entirely, which is what every measurement before this change did.
    strata::kernels::PleTable* table = nullptr;
    strata::kernels::PleWeights w;
    /// The session's PLE state, by pointer so `block_layer_pre` needs no `SessionState`.
    const int32_t* token = nullptr;    ///< the token being decoded
    const int32_t* prev = nullptr;     ///< (2,) predecessors, OLDEST FIRST, `-1` where there is none
    float* hist = nullptr;             ///< NG_HIST x hc_dim NORMALIZED history, row-fastest
    /// The gathered 2560-wide row vector on the DEVICE, and the host staging it is copied from: `gather`
    /// writes HOST memory (the table is a host mapping) and the block wants the device.
    float* emb_dev = nullptr;
    float* emb_host = nullptr;
    /// Internal workspace plus a disjoint normalized export for the next history row.
    /// Allocate ple_run_scratch_bytes(), not merely the lower-level ple_block_scratch_bytes().
    float* scratch = nullptr;
    strata::kernels::PleConsts consts;
    bool ready() const {
        return table != nullptr && table->is_open() && hist != nullptr && emb_dev != nullptr &&
               emb_host != nullptr && scratch != nullptr && token != nullptr && prev != nullptr &&
               ((w.key_codes != nullptr && w.key_scales != nullptr) || w.key_bf16 != nullptr ||
                w.key_native_data != nullptr) &&
               w.value_bf16 != nullptr &&
               w.norm_key != nullptr && w.norm_query != nullptr && w.norm_conv != nullptr &&
               w.conv1d_f16 != nullptr;
    }
};

inline int qsa_kv_format(const QsaState& st) {
    if (st.kv_hybrid) return strata::kernels::kKvHybrid;   // K8V4: its own three runs (kv_stream.cu)
    return st.kv_q4 ? strata::kernels::kKvQ4 : st.kv_int8 ? strata::kernels::kKvInt8 : strata::kernels::kKvF16;
}

/// KV streaming: the pools a reader sees (the VRAM slots) for one QSA state.
strata::kernels::QsaAttnPools qsa_attn_pools(const QsaState& st);
/// KV streaming: 在流式模式下把本次选择需要的块迁入 VRAM 槽位。
void qsa_kv_resolve(const QsaState& st, const ModelGeometry& g, const int32_t* ids, const int32_t* steps, int64_t n_q,
                    int64_t cap, void* stream);

}  // namespace strata::core
