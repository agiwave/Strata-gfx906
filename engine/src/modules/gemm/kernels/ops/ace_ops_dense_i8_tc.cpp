// 设备专用 INT8 Tensor Core 稠密 GEMM 路径已移除；统一走 ACE 通用计算。
#include "strata/kernels/dense_i8_tc.hpp"

namespace strata::kernels {

bool dense_i8_tc_supported() { return false; }
bool dense_i8_tc_type_ok(int) noexcept { return false; }
bool dense_i8_tc_decode_enabled() { return false; }
bool dense_i8_tc_prefill_enabled() { return false; }
bool dense_i8_tc_mmvq(int, const void*, const void*, float*, int, int, int, void*) { return false; }
bool dense_i8_tc_w8a8_prepare(int, const void*, int, int, void*) { return false; }
bool dense_i8_tc_mmvq_exact_cuda(int, const void*, const void*, float*, int, int, int, void*) { return false; }
bool dense_i8_tc_q8_small_fuse_enabled() { return false; }
bool dense_i8_tc_q8_multi_mmvq(const void*, int, int, const DenseI8TcQ8Out*, int, void*) { return false; }
bool dense_i8_tc_q8_multi_mmvq(int, const void*, int, int, const void*, float*, int, const void*, float*, int,
                               const void*, float*, int, void*) { return false; }
bool dense_i8_tc_mmvq_exact_r97(int, const void*, const void*, float*, int, int, int, void*) { return false; }
bool dense_i8_tc_mmvq_pair_exact_r97(int, const void*, const void*, const void*, float*, float*, int, int, int, void*) { return false; }
bool dense_i8_tc_mmvq_multi_r97(const DenseI8SegR97*, int, const void*, int, int, void*) { return false; }
size_t dense_i8_tc_prefill_scratch_bytes(int64_t, int64_t) { return 0; }
bool dense_i8_tc_prefill(const uint16_t*, int, const void*, float*, int64_t, int64_t, int64_t, int64_t, float,
                         void*, size_t, void*) { return false; }

}  // namespace strata::kernels
