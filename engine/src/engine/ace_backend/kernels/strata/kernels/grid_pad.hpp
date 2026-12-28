// 网格尺寸由 ACE 后端统一决定。
#pragma once

namespace strata::kernels {

inline unsigned grid_pad(unsigned blocks, unsigned /*threads_per_block*/) { return blocks; }

}  // namespace strata::kernels
