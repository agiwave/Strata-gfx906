// ACE-only 构建的 NVFP4 解码兼容 stub（旧 CUDA sm_120 路径已移除）。
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
#include "strata/kernels/nvfp4_decode_sm120.hpp"

namespace strata::kernels {

void nvfp4_decode_sm120_set_override(int) noexcept {}

bool nvfp4_decode_sm120_available() noexcept { return false; }

bool nvfp4_decode_sm120_grouped(const NativeExpertLayout&, const unsigned long long*, const int32_t*,
                                const int32_t*, const int32_t*, const int32_t*, int64_t, int64_t,
                                const void*, void*, float*, void*) {
    return false;
}

}  // namespace strata::kernels
