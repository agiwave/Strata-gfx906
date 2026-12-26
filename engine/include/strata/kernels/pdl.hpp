// include/strata/kernels/pdl.hpp - PDL 相关状态查询（ACE-only 构建下 PDL 不再启用）。
//
// ACE 统一后端自行管理流与内核依赖；这里只保留宿主侧查询接口，所有内核启动直接走
// strata::rt::launch_kernel / ACE 网关。
#pragma once
#include "strata/platform/runtime.hpp"
#include "strata/ace/kernel_refs.hpp"
#include "strata/core/dispatch_stats.hpp"

namespace strata::kernels {

/// Whether launches on this thread may carry the PDL attribute (set by the verify window's recorder).
bool& pdl_scope();

/// The current device runs PDL. ACE-only 构建下恒为 false。
bool pdl_supported();

#define STRATA_PDL_RESTRICT __restrict__
inline constexpr bool kPdlPrefetch = false;

}  // namespace strata::kernels
