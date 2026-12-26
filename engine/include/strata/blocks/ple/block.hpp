// include/strata/blocks/ple/block.hpp - PLE 计算块（per-layer embedding 更新）。
#pragma once

#include "strata/core/geometry.hpp"
#include "strata/kernels/ple.hpp"
#include "strata/prefill/gemm.hpp"

#include <cstdint>
#include <string>

namespace strata::core {
struct BlockBuffers;
struct PleRun;
}  // namespace strata::core

namespace strata::blocks {

/// 单 token 解码 PLE 更新：可选先应用上一层挂起的 FFN 写回，再执行 PLE block 与历史推进。
struct PleDecodeArgs {
    const core::ModelGeometry& geometry;
    const core::BlockBuffers& buffers;
    const strata::core::PleRun* ple = nullptr;
    bool has_hook = false;   ///< 当前层是否带 PLE hook（由拓扑决定）
    void* stream = nullptr;
};
/// 返回时 `pending_ffn` 若被本块应用则置为 false，供随后的 HC read 决定是否折叠写回。
bool ple_decode_token(const PleDecodeArgs& args, bool& pending_ffn, std::string& err);

/// Batched PLE update for one prompt slice: key/value GEMMs over sub-batches carved from `region`, followed by
/// the per-token PLE post-ops (history advance, residual update).  `low_part` requests the BF16 low-part GEMM
/// (STRATA_PREFILL_BF16X2, decided by the executor so this block stays free of environment reads).
bool ple_prefill_batch(strata::prefill::Gemm& gemm, uint8_t* region, const strata::kernels::PleWeights& pw,
                       const float* emb_base, float* r_base, float* hist, int64_t rows, int64_t step, bool low_part,
                       int64_t n_embd, int64_t r_stride, void* stream, std::string& err, const char* where);

// 模块桥接参数（保持旧 C++ 调用签名兼容，供 per_layer_embedding 模块 compute 使用）。
struct PleDecodeBridgeArgs {
    const PleDecodeArgs* base = nullptr;
    bool* pending_ffn = nullptr;
};
struct PlePrefillBatchArgs {
    strata::prefill::Gemm* gemm = nullptr;
    uint8_t* region = nullptr;
    const strata::kernels::PleWeights* pw = nullptr;
    const float* emb_base = nullptr;
    float* r_base = nullptr;
    float* hist = nullptr;
    int64_t rows = 0;
    int64_t step = 0;
    bool low_part = false;
    int64_t n_embd = 0;
    int64_t r_stride = 0;
    void* stream = nullptr;
    std::string* err = nullptr;
    const char* where = nullptr;
};

}  // namespace strata::blocks
