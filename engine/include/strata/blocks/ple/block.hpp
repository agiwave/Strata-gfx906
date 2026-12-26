// include/strata/blocks/ple/block.hpp - PLE 计算块（per-layer embedding 更新）。
#pragma once

#include "strata/kernels/ple.hpp"
#include "strata/prefill/gemm.hpp"

#include <cstdint>
#include <string>

namespace strata::blocks {

/// Batched PLE update for one prompt slice: key/value GEMMs over sub-batches carved from `region`, followed by
/// the per-token PLE post-ops (history advance, residual update).  `low_part` requests the BF16 low-part GEMM
/// (STRATA_PREFILL_BF16X2, decided by the executor so this block stays free of environment reads).
bool ple_prefill_batch(strata::prefill::Gemm& gemm, uint8_t* region, const strata::kernels::PleWeights& pw,
                       const float* emb_base, float* r_base, float* hist, int64_t rows, int64_t step, bool low_part,
                       int64_t n_embd, int64_t r_stride, void* stream, std::string& err, const char* where);

}  // namespace strata::blocks
