// include/strata/blocks/gdn/block.hpp - GDN 计算块（线性注意力 mixer）。
#pragma once

#include "strata/blocks/block.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/layout.hpp"
#include "strata/prefill/gemm.hpp"

#include <cstdint>
#include <string>

namespace strata::blocks {

/// Batched GDN mixer for one prompt slice: qkv/gate projections, alpha/beta gates, conv (optionally fused with
/// the recurrence), gated output projection.  Decode uses the per-token kernels in core::gdn_layer; this is the
/// shared batched composition for both prefill walkers.
struct GdnMixerArgs {
    strata::prefill::Gemm& gemm;
    const core::ModelGeometry& g;
    const core::LayerView& v;
    const uint16_t* mixed_h = nullptr;
    const uint16_t* mixed_bf = nullptr;
    const uint16_t* mixed_bf_lo = nullptr;
    float* qkv = nullptr;
    float* z = nullptr;
    float* ab = nullptr;
    float* gate = nullptr;
    float* beta = nullptr;
    float* hbuf = nullptr;
    float* y = nullptr;
    uint16_t* y_h = nullptr;
    float* bo = nullptr;
    float* state = nullptr;
    float* conv = nullptr;
    int64_t n = 0;
    int64_t ld_y = 0;
    bool allow_fused = false;
    bool proj_x_bf16 = false;
    void* stream = nullptr;
    BlockTiming timing{};
    std::string* err = nullptr;
};

bool gdn_prefill_mixer(const GdnMixerArgs& args);

}  // namespace strata::blocks
