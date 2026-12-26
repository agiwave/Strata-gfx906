// src/modules/gated_deltanet/block.hpp
#pragma once

#include "strata/compute/block_common.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/layout.hpp"
#include "strata/core/weights.hpp"
#include "strata/prefill/gemm.hpp"

#include <cstdint>
#include <string>

namespace strata::core {
struct GdnBuffers;
}  // namespace strata::core

namespace strata::gated_deltanet {
using strata::compute::BlockTiming;

/// 解码 GDN 阶段计时回调（由执行器注入，块内不依赖 prefill 计时器）。
struct GdnDecodeTiming {
    void* ctx = nullptr;
    void (*mark)(void* ctx, int64_t layer, int slot, bool begin, void* stream) = nullptr;
    void begin(int64_t layer, int slot, void* stream) const {
        if (mark) mark(ctx, layer, slot, true, stream);
    }
    void end(int64_t layer, int slot, void* stream) const {
        if (mark) mark(ctx, layer, slot, false, stream);
    }
};

/// 解码 GDN 策略开关（由执行器解析，块内不读全局配置）。
struct GdnDecodePolicy {
    bool fused_gdn = false;
    bool native_bf16_projections = false;
};

/// 单 token 解码 GDN mixer：qkv/gate 投影、conv、L2 归一、alpha/beta 门控、递推与输出投影。
struct GdnDecodeArgs {
    const core::WeightTable& tables;
    const core::ModelGeometry& geometry;
    int64_t layer = 0;
    const core::GdnBuffers& buffers;
    const float* mixed = nullptr;
    float* out = nullptr;
    void* stream = nullptr;
    GdnDecodePolicy policy{};
    GdnDecodeTiming timing{};
};
bool gdn_decode_mixer(const GdnDecodeArgs& args, std::string& err);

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

}  // namespace strata::gated_deltanet
