// src/blocks/gdn/block.cpp - 见 include/strata/blocks/gdn/block.hpp。
#include "strata/blocks/gdn/block.hpp"

#include "strata/blocks/projection.hpp"
#include "strata/core/weights.hpp"
#include "strata/platform/runtime.hpp"
#include "strata/prefill/kernels.hpp"

namespace strata::blocks {
namespace {

constexpr float kEps = 1e-6f;

const core::WeightRef* need_weight(const core::LayerView& v, const char* suffix, std::string& err) {
    const core::WeightRef* r = v.get(suffix);
    if (!r) err = v.name(suffix) + " is missing";
    return r;
}

}  // namespace

bool gdn_prefill_mixer(const GdnMixerArgs& args) {
    const core::LayerView& v = args.v;
    const strata::rt::Stream cs = (strata::rt::Stream) args.stream;
    constexpr int64_t kHv = strata::core::kCompiledGeometry.ssm_v_heads;
    const core::WeightRef* wqkv = need_weight(v, "attn_qkv.weight", *args.err);
    const core::WeightRef* wg = need_weight(v, "attn_gate.weight", *args.err);
    const core::WeightRef* wo = need_weight(v, "ssm_out.weight", *args.err);
    const core::WeightRef* wa = need_weight(v, "ssm_alpha.weight", *args.err);
    const core::WeightRef* wb = need_weight(v, "ssm_beta.weight", *args.err);
    const core::WeightRef* wc = need_weight(v, "ssm_conv1d.weight", *args.err);
    const core::WeightRef* wnm = need_weight(v, "ssm_norm.weight", *args.err);
    const core::WeightRef* wdt = need_weight(v, "ssm_dt.bias", *args.err);
    const core::WeightRef* wsa = need_weight(v, "ssm_a", *args.err);
    if (!wqkv || !wg || !wo || !wa || !wb || !wc || !wnm || !wdt || !wsa) return false;
    const uint16_t* x_bf16 = args.proj_x_bf16 ? args.mixed_bf : nullptr;
    if (!native_proj(args.gemm, wqkv, args.mixed_h, args.qkv, args.n, v.name("attn_qkv.weight"), *args.err, 0, 0,
                     x_bf16)) return false;
    if (!native_proj(args.gemm, wg, args.mixed_h, args.z, args.n, v.name("attn_gate.weight"), *args.err, 0, 0,
                     x_bf16)) return false;
    if (!bf16_proj(args.gemm, wa, args.mixed_bf, args.ab, args.n, v.name("ssm_alpha.weight"), *args.err, 2 * kHv,
                   args.mixed_bf_lo)) return false;
    if (!bf16_proj(args.gemm, wb, args.mixed_bf, args.ab + kHv, args.n, v.name("ssm_beta.weight"), *args.err,
                   2 * kHv, args.mixed_bf_lo)) return false;
    args.timing.mark(BlockStage::Conv);
    strata::prefill::gdn_gates(args.ab, (const float*) wdt->data, (const float*) wsa->data, args.gate, args.beta,
                               args.n, cs);
    bool fused_gdn = false;
    bool gdn_y_bf16 = false;
    if (args.allow_fused) {
        fused_gdn = strata::prefill::gdn_conv_recurrence_fused(
            args.conv, args.qkv, (const float*) wc->data, args.hbuf, args.state, args.gate, args.beta, args.z,
            (const float*) wnm->data, kEps, kEps, args.y, args.y_h, args.n, cs, 0, &gdn_y_bf16);
    }
    if (!fused_gdn) {
        strata::prefill::gdn_conv(args.conv, args.qkv, (const float*) wc->data, args.hbuf, args.n, kEps, cs);
    }
    args.timing.mark(BlockStage::Recurrence);
    if (!fused_gdn) {
        strata::prefill::gdn_recurrence(args.state, args.hbuf, args.gate, args.beta, args.z,
                                        (const float*) wnm->data, kEps, args.y, args.y_h, args.n, cs, args.ld_y);
    }
    args.timing.mark(BlockStage::Output);
    if (!native_proj(args.gemm, wo, args.y_h, args.bo, args.n, v.name("ssm_out.weight"), *args.err, 0, args.ld_y,
                     gdn_y_bf16 ? args.y_h : nullptr)) return false;
    return true;
}

}  // namespace strata::blocks
