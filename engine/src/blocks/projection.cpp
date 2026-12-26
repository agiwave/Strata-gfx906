// src/blocks/projection.cpp - 见 include/strata/blocks/projection.hpp。
#include "strata/blocks/projection.hpp"

#include "strata/core/per_device_scratch.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/s2_gemv_q8.hpp"
#include "strata/platform/runtime.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>

namespace strata::blocks {

bool sform_of(const core::WeightRef& r, strata::kernels::SForm& f, const std::string& name, std::string& err) {
    if (!r.quantized()) {
        err = name + " is not a quantized tensor, so it has no S-form";
        return false;
    }
    f.code_bits = r.code_bits;
    f.code_bias = r.code_bias;
    f.group_elems = r.group_elems;
    f.codebook = r.codebook_iq4nl ? strata::kernels::Codebook::Iq4Nl : strata::kernels::Codebook::Affine;
    f.has_offset = r.has_offset;
    f.act_kind = r.act_kind;
    return true;
}

bool plane_ptrs(const core::WeightRef& r, const std::string& name, Planes& out, std::string& err) {
    if (r.code_bits != 2 && r.code_bits != 4 && r.code_bits != 8) {
        err = name + ": code_bits " + std::to_string(r.code_bits) + " is not an S2/S4/S8 form";
        return false;
    }
    const uint64_t end = r.codes_bytes + r.scales_bytes + r.offset_bytes;
    if (r.codes_bytes == 0 || r.scales_bytes == 0 || end != r.bytes) {
        char buf[320];
        std::snprintf(buf, sizeof buf,
                      "%s: the planes add up to %llu B but the tensor is %llu B (codes %llu, scales %llu, "
                      "offsets %llu) - what the loader recorded is not the layout that was loaded",
                      name.c_str(), (unsigned long long) end, (unsigned long long) r.bytes,
                      (unsigned long long) r.codes_bytes, (unsigned long long) r.scales_bytes,
                      (unsigned long long) r.offset_bytes);
        err = buf;
        return false;
    }
    if (r.has_offset != (r.offset_bytes != 0)) {
        err = name + ": has_offset is " + std::to_string(r.has_offset ? 1 : 0) + " but the offset plane is " +
              std::to_string(r.offset_bytes) + " B";
        return false;
    }
    const uint8_t* base = (const uint8_t*) r.data;
    out.codes = base;
    out.scales = (const float*) (base + r.codes_bytes);
    out.offset = r.offset_bytes ? (const float*) (base + r.codes_bytes + r.scales_bytes) : nullptr;
    return true;
}

bool gemv_quantized(const core::WeightRef& w, const Planes& p, const strata::kernels::SForm& f, const uint8_t* x80, const uint8_t* xq8k,                    float* y, int64_t n_in, int64_t n_out, const std::string& name, void* stream,                    std::string& err, const float* x_f32, bool x_q8_1_ready) {
    using namespace strata::kernels;
    if (w.native_data) {
        if (!x_f32 || !w.native_q8_1 || !stream || n_in != w.ne0 || n_out != w.ne1) {
            err = name + ": native projection requires matching FP32 input and session scratch";
            return false;
        }
        try {
            // Plan v0.3 P3: a caller whose previous native projection quantized the SAME x into the shared
            // scratch, with no native projection in between, passes x_q8_1_ready and the quantize is skipped.
            if (!x_q8_1_ready) native_quantize_q8_1(x_f32, w.native_q8_1, (int) n_in, 1, stream);
            native_mmvq(w.native_type, w.native_data, w.native_q8_1, y,
                        (int) n_in, (int) n_out, 1, stream);
        } catch (const std::exception& error) {
            err = name + ": " + error.what();
            return false;
        }
        return true;
    }
    if ((w.code_bits == 2 || !w.wants_q8k()) ? !x80 : !xq8k) {
        err = name + ": missing canonical quantized activation";
        return false;
    }
    if (w.code_bits == 2) {
// S2 carries no offset plane and no SForm: its attributes are fixed (2 bits, group 64, bias -1), which
// is why `s2_gemv_q8` takes neither.
if (w.has_offset || p.offset != nullptr) {            err = name + ": an S2 form must have no offset plane";            return false;        }        if (w.group_elems != 64 || w.code_bias != -1) {            err = name + ": an S2 form must be group 64 with bias -1, this one is group " +                  std::to_string(w.group_elems) + " with bias " + std::to_string(w.code_bias);            return false;        }        s2_gemv_q8(x80, p.codes, p.scales, y, n_in, n_out, 32, stream);        return true;    }
// **A LEGACY 4/8-BIT FORM WANTS Q8_0, NOT Q8_K, AND `code_bits` CANNOT TELL YOU WHICH.**  This used to be
// `code_bits == 2 ? Q8_0 : Q8_K`, which is CORRECT ONLY BY LUCK: every legacy tensor in this pack apart
// from `ffn_down_shexp` is Q2_0, whose attributes happen to be S2's.  Q5_0 and Q5_K are both 8-bit with
// bias -16 and differ only in `has_offset`; IQ4_NL and IQ4_XS differ in NOTHING the S-form carries.  The
// kind therefore comes from the manifest's `source_type`, through the index (LEDGER L54/L55).
if (!w.wants_q8k()) {        s_gemv_q8_0_split(x80, p.codes, p.scales, p.offset, y, n_in, n_out, f, stream);        return true;    }    s_gemv_q8k_split(xq8k, p.codes, p.scales, p.offset, y, n_in, n_out, f, stream);    return true;}

namespace {

// STRATA_COLD_TRACE=1 (diagnostic): the wall time of the first 80 dense projections of the process, each
// synchronized, to show which first calls pay a one-time cost.
struct ColdTrace {
    bool on = false;
    int n = 0;
    std::chrono::steady_clock::time_point t0;
    ColdTrace() {
        const char* e = std::getenv("STRATA_COLD_TRACE");
        on = e != nullptr && e[0] == '1';
    }
    bool begin() {
        if (!on || n >= 80) return false;
        strata::rt::device_sync();
        t0 = std::chrono::steady_clock::now();
        return true;
    }
    void end(const char* what, const std::string& name, int64_t T, int64_t N, int64_t K) {
        strata::rt::device_sync();
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        ++n;
        std::fprintf(stderr, "strata cold-trace: #%d %s %s T=%lld N=%lld K=%lld %.2f ms\n", n, what, name.c_str(),
                     (long long) T, (long long) N, (long long) K, ms);
    }
};
ColdTrace g_cold;

}  // namespace

bool native_proj(strata::prefill::Gemm& gm, const core::WeightRef* w, const uint16_t* X, float* Y, int64_t T,
                 const std::string& name, std::string& err, int64_t ldy, int64_t ldx, const uint16_t* X_bf16) {
    if (!w->native_data) {
        err = "prefill: " + name + " has no native GGUF blocks (run with --native)";
        return false;
    }
    const bool ct = g_cold.begin();
    gm.native(X, w->native_type, w->native_data, Y, T, w->ne1, w->ne0, ldy, 0.0f, ldx, X_bf16);
    if (ct) g_cold.end("native", name, T, w->ne1, w->ne0);
    return true;
}

bool bf16_proj(strata::prefill::Gemm& gm, const core::WeightRef* w, const uint16_t* X, float* Y, int64_t T,
               const std::string& name, std::string& err, int64_t ldy, const uint16_t* X_lo, int64_t ldx,
               void* stream, bool x_f16) {
    if (w->kind != core::WeightKind::Bf16InF32 || !w->data) {
        err = "prefill: " + name + " is not a resident BF16 tensor";
        return false;
    }
    const uint16_t* wb = (const uint16_t*) w->data;
    strata::core::PerDeviceScratch<uint16_t>::Lease hc_lease;
    if (w->q8_scale != nullptr) {
        // STRATA_HC_REQ8: the GEMM takes bf16, so the int8 codes are expanded into a per-device reused scratch
        int hc_dev = -1;
        if (strata::rt::get_device(&hc_dev) != strata::rt::Ok || hc_dev < 0) {
            (void) strata::rt::last_error();
            err = "prefill: the STRATA_HC_REQ8 device";
            return false;
        }
        static strata::core::PerDeviceScratch<uint16_t> s_hc_req8;
        hc_lease = s_hc_req8.ensure(
            hc_dev, w->elements, w->elements,
            [&] { (void) strata::rt::stream_sync((strata::rt::Stream) stream); },
            [](uint16_t* p) { (void) strata::rt::free(p); },
            [](uint16_t** p, int64_t elems) {
                if (strata::rt::malloc((void**) p, (size_t) elems * sizeof(uint16_t)) == strata::rt::Ok) return true;
                (void) strata::rt::last_error();
                return false;
            });
        if (hc_lease.ptr == nullptr) {
            err = "prefill: the STRATA_HC_REQ8 scratch";
            return false;
        }
        strata::kernels::hc_q8_to_bf16(w->data, w->q8_scale, hc_lease.ptr, (long long) w->elements, stream);
        wb = hc_lease.ptr;
    }
    const bool ct = g_cold.begin();
    const bool transient_w = (w->hc_q8 != nullptr || w->q8_scale != nullptr);
    gm.set_bf16_nocache(transient_w);
    gm.bf16(X, wb, Y, T, w->ne1 > 0 ? w->ne1 : 1, w->ne0, ldy, 0.0f, ldx, x_f16);
    if (ct) g_cold.end("bf16", name, T, w->ne1, w->ne0);
    if (X_lo) gm.bf16(X_lo, wb, Y, T, w->ne1 > 0 ? w->ne1 : 1, w->ne0, ldy, 1.0f);
    if (transient_w) gm.set_bf16_nocache(false);
    return true;
}

}  // namespace strata::blocks
