// src/blocks/hyper_connection/block.cpp - 见 include/strata/blocks/hyper_connection/block.hpp。
#include "strata/blocks/hyper_connection/block.hpp"

#include "strata/blocks/projection.hpp"
#include "strata/core/layer.hpp"
#include "strata/core/native_dense.hpp"
#include "strata/core/weights.hpp"
#include "strata/kernels/cvec.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/gr.hpp"
#include "strata/platform/runtime.hpp"
#include "strata/prefill/kernels.hpp"

#include "../../prefill/wmma_gemm.h"

#include <algorithm>
#include <exception>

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

bool hc_decode_read(const HcDecodeReadArgs& args, std::string& err) {
    const core::ModelGeometry& g = args.geometry;
    const core::LayerView v(args.tables, args.layer);
    const strata::rt::Stream stream = (strata::rt::Stream) args.stream;
    const strata::kernels::GrShapes gs{g.n_embd, g.hc, g.hc_lr};
    // 两个 half 的 GR 张量名称只差前缀；保持对两半都做引擎形态检查。
    const char* pre[2] = {"hc_attn_", "hc_ffn_"};
    const core::WeightRef* w_norm[2];
    const core::WeightRef* w_down[2];
    const core::WeightRef* w_up[2];
    const core::WeightRef* w_inject[2];
    for (int h = 0; h < 2; ++h) {
        const std::string a = std::string(pre[h]) + "norm.weight";
        const std::string d = std::string(pre[h]) + "down.weight";
        const std::string u = std::string(pre[h]) + "up.weight";
        const std::string i = std::string(pre[h]) + "inject.weight";
        w_norm[h] = v.get(a.c_str());
        w_down[h] = v.get(d.c_str());
        w_up[h] = v.get(u.c_str());
        w_inject[h] = v.get(i.c_str());
        if (!w_norm[h] || !w_down[h] || !w_up[h] || !w_inject[h]) {
            err = v.name((std::string(pre[h]) + "{norm,down,up,inject}.weight").c_str()) + " is missing";
            return false;
        }
        if (w_down[h]->kind != core::WeightKind::Bf16InF32 || w_up[h]->kind != core::WeightKind::Bf16InF32 ||
            w_inject[h]->kind != core::WeightKind::Bf16InF32 || w_norm[h]->kind != core::WeightKind::F32) {
            err = v.name(pre[h]) + "has the wrong engine forms (norm must be F32, the other three bf16)";
            return false;
        }
    }
    const core::BlockBuffers& bb = args.buffers;
    const int half = args.half;
    float* R = bb.R;
    if (args.fused) {
        strata::kernels::FusedGrArgs fa;
        fa.R = R;
        fa.R_out = R;
        fa.apply = args.apply;
        fa.bo_prev = args.bo_prev;
        fa.inj_prev = args.inj_prev;
        fa.w_norm = (const float*) w_norm[half]->data;
        fa.w_down = core::NativeDense::hc_bf16_view(*w_down[half], stream, 0, 1);
        fa.w_up = core::NativeDense::hc_bf16_view(*w_up[half], stream, 1, 1);
        fa.s_down = w_down[half]->q8_scale;
        fa.s_up = w_up[half]->q8_scale;
        fa.w_inject = (const uint16_t*) w_inject[half]->data;
        fa.eps = kEps;
        fa.lo = bb.gr.lo;
        fa.rs = bb.gr_rs;
        fa.inject_out = args.inject_out;
        fa.mixed = bb.mixed;
        strata::kernels::fused_gr_read(fa, stream);
    } else {
        const core::WeightRef& wd = *w_down[half];
        const core::WeightRef& wu = *w_up[half];
        if (wd.q8_scale || wu.q8_scale) {
            err = "STRATA_HC_REQ8 needs the fused hyper-connection read";
            return false;
        }
        strata::kernels::gr_read(R, (const float*) w_norm[half]->data,
                                 core::NativeDense::hc_bf16_view(wd, stream, 0, 1),
                                 core::NativeDense::hc_bf16_view(wu, stream, 1, 1),
                                 (const uint16_t*) w_inject[half]->data, kEps, gs, bb.gr, bb.mixed, bb.inject,
                                 stream);
    }
    return true;
}

bool hc_decode_write(const HcDecodeWriteArgs& args, std::string& err) {
    const core::ModelGeometry& g = args.geometry;
    const core::BlockBuffers& bb = args.buffers;
    const strata::rt::Stream stream = (strata::rt::Stream) args.stream;
    const strata::kernels::GrShapes gs{g.n_embd, g.hc, g.hc_lr};
    try {
        if (!args.fused) {
            strata::kernels::gr_write(bb.R, bb.block_out, bb.inject, gs, bb.R, stream);
            if (args.steer)
                strata::kernels::cvec_apply(bb.R, args.layer, 1, g.hc * g.n_embd, nullptr, 0, nullptr, 0, false,
                                            stream);
        } else if (args.layer == g.n_layers - 1) {
            strata::kernels::gr_write(bb.R, bb.block_out, bb.inject2, gs, bb.R, stream);
            if (args.steer)
                strata::kernels::cvec_apply(bb.R, args.layer, 1, g.hc * g.n_embd, nullptr, 0, nullptr, 0, false,
                                            stream);
        } else if (args.steer) {
            strata::kernels::cvec_apply(bb.R, args.layer, 1, g.hc * g.n_embd, bb.block_out, g.n_embd, bb.inject2,
                                        g.hc, true, stream);
        }
    } catch (const std::exception& e) {
        err = std::string("block_layer_post: ") + e.what();
        return false;
    }
    return true;
}

}  // namespace strata::blocks
