// Visibility of a key in the speculative block (context masking is separate).
#pragma once

#define STRATA_DF2_MASK_HD    
namespace strata::kernels {
STRATA_DF2_MASK_HD constexpr bool df2_block_key_visible(bool causal, int query_row, int key_row) {
    return !causal || key_row <= query_row;
}
}  // namespace strata::kernels
#undef STRATA_DF2_MASK_HD
