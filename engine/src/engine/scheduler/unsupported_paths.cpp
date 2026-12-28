// src/engine/scheduler/unsupported_paths.cpp - 旧原生设备路径的统一不支持实现。
//
// ACE 是唯一计算后端，设备差异由 /home/bing/agierCompute 屏蔽。
// 这里不再出现按厂商/架构命名的 *_absent.cpp；所有已移除的旧原生路径
// 统一返回 false（查询）或以一致的错误信息终止（被误调用时）。
#include "strata/kernels/nvfp4_decode_sm120.hpp"
#include "strata/prefill/moe_mmq.hpp"
#include "strata/prefill/moe_fp4_tc.hpp"
#include "strata/prefill/moe_fp8_mxf_tc.hpp"

#include <cstdio>
#include <cstdlib>

namespace {

[[noreturn]] void unsupported(const char* what) {
    std::fprintf(stderr, "strata: %s is not available: ACE is the only compute backend; "
                         "this legacy native path has been removed\n", what);
    std::fflush(stderr);
    std::abort();
}

}  // namespace

namespace strata::kernels {

void nvfp4_decode_sm120_set_override(int) noexcept {}
bool nvfp4_decode_sm120_available() noexcept { return false; }
bool nvfp4_decode_sm120_grouped(const NativeExpertLayout&, const unsigned long long*, const int32_t*,
                                const int32_t*, const int32_t*, const int32_t*, int64_t, int64_t,
                                const void*, void*, float*, void*) {
    return false;
}

}  // namespace strata::kernels

namespace strata::prefill::mmq {

bool built() { return false; }
bool supported(int) { return false; }
bool fits(int, int64_t) { return false; }
Nvfp4Mode nvfp4_mode() { return Nvfp4Mode::FP16; }
bool fp4_activations(int) { return false; }
void quantize(const float*, const int32_t*, void*, int, int64_t, int64_t, int64_t, void*, float*) {
    unsupported("mmq::quantize");
}
void quantize_scatter(const float*, const int32_t*, const int32_t*, void*, int, int64_t, int64_t,
                      int64_t, int, void*) {
    unsupported("mmq::quantize_scatter");
}
void scale_gu_rows(float*, int64_t, int64_t, const int32_t*, int, const float*, int64_t, int64_t, void*) {
    unsupported("mmq::scale_gu_rows");
}
void scale_down_rows(float*, int64_t, const int32_t*, int, const float*, int64_t, void*) {
    unsupported("mmq::scale_down_rows");
}
Context::Context() {}
Context::~Context() {}
void Context::run(const Product&, void*) { unsupported("mmq::Context::run"); }
bool swiglu_quant_ok(int) { return false; }
void swiglu_quant(const float*, void*, int64_t, bool, void*) { unsupported("mmq::swiglu_quant"); }
void f16_to_f32(const uint16_t*, float*, int64_t, void*) { unsupported("mmq::f16_to_f32"); }
void set_bounds(int32_t*, int32_t, void*) { unsupported("mmq::set_bounds"); }
bool tab_built() { return false; }
bool tab_fits(int, int64_t) { return false; }
size_t overread_bytes(int, int64_t) { return 0; }
bool whole_tiles(int, int64_t, int) { return false; }
bool launch_splits_k(int, int64_t, int64_t, int) { return false; }
int direct_mode() { return 0; }
size_t direct_slot_guard() { return 0; }
void prep_group(const GuardTab&, size_t, void*, void*, size_t, void*) { unsupported("mmq::prep_group"); }

}  // namespace strata::prefill::mmq

namespace strata::prefill::fp4_tc {

bool built() { return false; }
bool available() { return false; }
bool wanted() { return false; }
void set_model_has_input_scale(bool) {}
bool model_has_input_scale() { return true; }
void quantize_act(const float*, int64_t, int64_t, void*, void*) { unsupported("fp4_tc::quantize_act"); }
void experts(const strata::prefill::fused::Batch&, const strata::prefill::fused::NativeGeom&, int, int64_t,
             const void*, const void*, const int32_t*, void*, float*, void*) {
    unsupported("fp4_tc::experts");
}

}  // namespace strata::prefill::fp4_tc

namespace strata::prefill::fp8_mxf_tc {

bool built() { return false; }
bool available() { return false; }
bool wanted(int, int) { return false; }
void want_dm_f16(bool) {}
bool dm_f16_used() { return false; }
void quantize_act(const float*, int64_t, int64_t, void*, void*) { unsupported("fp8_mxf_tc::quantize_act"); }
void experts(const strata::prefill::fused::Batch&, const strata::prefill::fused::NativeGeom&, int, int64_t,
             const void*, const void*, const int32_t*, void*, float*, void*) {
    unsupported("fp8_mxf_tc::experts");
}

}  // namespace strata::prefill::fp8_mxf_tc
