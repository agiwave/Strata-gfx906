// src/modules/sparse_attention/block.hpp
#pragma once

#include "strata/compute/block_common.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/block_types.hpp"
#include "strata/core/layout.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/memory/kv_format.hpp"
#include "strata/operations/selector.hpp"
#include "strata/prefill/gemm.hpp"

#include <cstdint>
#include <string>

namespace strata::sparse_attention {
using strata::compute::BlockTiming;

/// STRATA_QSA_FUSE_NR / STRATA_QSA_FUSE_GATE 策略查询（在块实现内一次性读取，热路径不再读环境）。
bool qsa_fuse_nr();
bool qsa_fuse_gate();

/// 把 KV staging/cache 视图转成 attention 读池。
strata::kernels::QsaAttnPools pools_of(const strata::kernels::KvHostPools& h, const int32_t* table,
                                       memory::KvFormat storage);

/// Batched QSA mixer for one prompt slice: projections, K norm/rope, KV append (host mirror/staging),
/// Q/indexer-Q norm/rope, indexer append, block selection, prompt attention, gate and output projection.
struct QsaMixerArgs {
    strata::prefill::Gemm& gemm;
    const core::ModelGeometry& g;
    const core::LayerView& v;
    const core::QsaState& st;
    const strata::kernels::QsaShapes& s;
    const uint16_t* mixed_h = nullptr;
    const uint16_t* mixed_bf = nullptr;
    const uint16_t* mixed_bf_lo = nullptr;
    float* Kc = nullptr;
    float* Vc = nullptr;
    float* Qf = nullptr;
    float* q_idx = nullptr;
    float* idx_raw = nullptr;
    float* q = nullptr;
    float* attn = nullptr;
    uint16_t* attn_h = nullptr;
    float* attn_scratch = nullptr;
    float* bo = nullptr;
    float* sel_scores = nullptr;
    int32_t* sel_ids = nullptr;
    const int32_t* steps_dev = nullptr;
    const int32_t* steps_host = nullptr;
    const strata::kernels::KvHostPools* stage = nullptr;
    const int32_t* ident_table = nullptr;
    int64_t n = 0;
    int64_t p0 = 0;
    int64_t ld_a = 0;
    int64_t max_cells = 0;
    int64_t sel_batch = 0;
    int64_t max_blocks = 0;
    int64_t attn_batch = 0;
    int64_t cap = 0;
    int64_t max_rows = 0;
    strata::operations::SelectorOp selector_op{};
    bool allow_shared_index = false;
    bool unstage_hybrid = false;
    bool mirror_exclude_dma = false;
    bool proj_x_bf16 = false;
    bool q_idx_after_rot = false;
    bool per_token_idx = false;
    bool old_sel = false;
    bool old_attn = false;
    bool kv_host_dma = true;
    bool allow_o_bf16 = false;
    void* stream = nullptr;
    BlockTiming timing{};
    std::string* err = nullptr;
};

bool qsa_prefill_mixer(const QsaMixerArgs& args);

/// 解码 QSA 策略开关（由执行器解析，块内不读全局配置）。
struct QsaDecodePolicy {
    bool fast_select = false;
    bool fast_attn = false;
    bool native_bf16_projections = false;
    bool native_flash_attn_short = false;
    bool publish_kernel = true;
};

/// 单 token 解码 QSA mixer：投影、KV 追加、indexer、选择、注意力、门控与输出投影。
struct QsaDecodeArgs {
    const core::WeightTable& tables;
    const core::ModelGeometry& geometry;
    int64_t layer = 0;
    int64_t pos = 0;
    int32_t pos_base = 0;
    const core::QsaState& state;
    const core::QsaBuffers& buffers;
    const float* x = nullptr;
    float* out = nullptr;
    void* stream = nullptr;
    float* dump = nullptr;
    QsaDecodePolicy policy{};
};
bool qsa_decode_mixer(const QsaDecodeArgs& args, std::string& err);

}  // namespace strata::sparse_attention
