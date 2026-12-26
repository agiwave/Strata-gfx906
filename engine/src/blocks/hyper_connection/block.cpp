// src/blocks/hyper_connection/block.cpp - 见 include/strata/blocks/hyper_connection/block.hpp。
#include "strata/blocks/hyper_connection/block.hpp"

#include "strata/blocks/projection.hpp"
#include "strata/core/native_dense.hpp"
#include "strata/core/weights.hpp"
#include "strata/platform/runtime.hpp"
#include "strata/prefill/kernels.hpp"

#include "../../prefill/wmma_gemm.h"

#include <algorithm>

namespace strata::blocks {
namespace {

constexpr float kEps = 1e-6f;
constexpr int64_t kHDim = strata::core::kCompiledGeometry.n_embd;
constexpr int64_t kHc = strata::core::kCompiledGeometry.hc;
constexpr int64_t kD = kHDim * kHc;
constexpr int64_t kLr = strata::core::kCompiledGeometry.hc_lr;
constexpr int64_t kXnPad = 64;

const core::WeightRef* need_weight(const core::LayerView& v, const char* suffix, std::string& err) {
    const core::WeightRef* r = v.get(suffix);
    if (!r) err = v.name(suffix) + " is missing";
    return r;
}

}  // namespace

bool hc_prefill_read(const HcReadArgs& args) {
    const core::LayerView& v = args.v;
    const strata::rt::Stream cs = (strata::rt::Stream) args.stream;
    const int64_t T = args.T;
    std::string& err = *args.err;
    const char* pre = args.half == 0 ? "hc_attn_" : "hc_ffn_";
    const std::string sn = std::string(pre) + "norm.weight", sd = std::string(pre) + "down.weight",
                      su = std::string(pre) + "up.weight", si = std::string(pre) + "inject.weight";
    const core::WeightRef* wn = need_weight(v, sn.c_str(), err);
    const core::WeightRef* wd = need_weight(v, sd.c_str(), err);
    const core::WeightRef* wu = need_weight(v, su.c_str(), err);
    const core::WeightRef* wi = need_weight(v, si.c_str(), err);
    if (!wn || !wd || !wu || !wi) return false;
    core::WeightRef wd_q8, wu_q8;
    if (!wd->data && wd->hc_q8 && !wu->data && wu->hc_q8) {
        wd_q8 = *wd;
        wu_q8 = *wu;
        wd_q8.data = core::NativeDense::hc_bf16_view(*wd, cs, 0, 0);
        wu_q8.data = core::NativeDense::hc_bf16_view(*wu, cs, 1, 0);
        if (!wd_q8.data || !wu_q8.data) {
            err = "prefill (suffix batch): Q8_0 HC dequant failed";
            return false;
        }
        wd = &wd_q8;
        wu = &wu_q8;
    }
    const int64_t ldx = args.hc_pad && T >= std::max<int64_t>(args.switch_min_t, 64) && !args.gr_unfused &&
                                !args.xn16_lo
                            ? kD + kXnPad
                            : kD;
    const bool xf16 = args.xn_f16 && !args.xn16_lo && ldx == kD;
    if (args.gr_unfused) {
        strata::prefill::gr_norm(args.R, (const float*) wn->data, kEps, args.xn, args.xn16, T, cs, args.xn16_lo,
                                 xf16);
    } else {
        strata::prefill::gr_norm_rs(args.R, (const float*) wn->data, kEps, args.rs, args.xn16, T, cs, args.xn16_lo,
                                    ldx, xf16);
    }
    bool hcd = false, hdown = false;
    if (wd->q8_scale == nullptr && ldx != kD && !args.pf_hcdown) {
        hdown = wd->kind == core::WeightKind::Bf16InF32 && wd->data && wd->ne0 == kD && wd->ne1 == kLr &&
                args.gemm.bf16_hcd_exact(args.xn16, ldx, (const uint16_t*) wd->data, args.lo, T, kLr, kD);
    } else if (wd->q8_scale == nullptr && ldx != kD) {
        if (wd->kind != core::WeightKind::Bf16InF32 || !wd->data || wd->ne0 != kD || wd->ne1 != kLr ||
            wi->kind != core::WeightKind::Bf16InF32 || !wi->data || wi->ne0 != kD || wi->ne1 != kHc ||
            !strata_pf_hcdown_bf16(args.xn16, ldx, (const uint16_t*) wd->data, (const uint16_t*) wi->data, kLr,
                                   kHc, args.lo, args.inj, T, kD, cs)) {
            err = "prefill (suffix batch): STRATA_PF_HCDOWN failed";
            return false;
        }
        hcd = true;
    }
    if (!hcd && !hdown &&
        !bf16_proj(args.gemm, wd, args.xn16, args.lo, T, sd, err, 0, args.xn16_lo, ldx != kD ? ldx : 0, cs, xf16))
        return false;
    strata::prefill::gr_silu(args.lo, args.lo16, T, cs, args.lo16_lo);
    bool upmixed = false;
    if (wu->q8_scale == nullptr && args.hc_upmix && T >= std::max(args.switch_min_t, args.hc_upmix_min_t) &&
        !args.gr_unfused && !args.lo16_lo && !args.mixed_bf_lo && wu->kind == core::WeightKind::Bf16InF32 &&
        wu->data && wu->ne0 == kLr && wu->ne1 == kD) {
        upmixed = strata::prefill::gr_upmix(args.lo16, (const uint16_t*) wu->data, args.R, args.rs,
                                            (const float*) wn->data, args.mixed, args.mixed_bf, args.mixed_h, T, cs);
    }
    if (!upmixed && !bf16_proj(args.gemm, wu, args.lo16, args.gated, T, su, err, 0, args.lo16_lo, 0, cs)) return false;
    if (!hcd && !bf16_proj(args.gemm, wi, args.xn16, args.inj, T, si, err, 0, args.xn16_lo, ldx != kD ? ldx : 0, cs,
                           xf16))
        return false;
    if (!upmixed) {
        if (args.gr_unfused)
            strata::prefill::gr_mix(args.xn, args.gated, args.mixed, args.mixed_bf, T, cs, args.mixed_h,
                                    args.mixed_bf_lo);
        else
            strata::prefill::gr_mix_r(args.R, args.rs, (const float*) wn->data, args.gated, args.mixed, args.mixed_bf,
                                      T, cs, args.mixed_h, args.mixed_bf_lo);
    }
    if (wd_q8.data) {
        core::NativeDense::hc_bf16_release(cs, 0, 0);
        core::NativeDense::hc_bf16_release(cs, 1, 0);
    }
    return true;
}

}  // namespace strata::blocks
