// include/strata/scheduler/prefill_loan.hpp - 与模型无关的提示布局借用与尾块规则。
#pragma once

#include <cstdint>

namespace strata::scheduler::loan_rules {

/// 按实际 token 数决定所走的 walk，并据此限制借用的 chunk：低于 floor 的片段最多借用 floor - 1。
constexpr int64_t walk_chunk(int64_t tokens, int64_t chunk, int64_t floor) {
    return (tokens > 0 && chunk > 0 && tokens < floor && chunk >= floor) ? floor - 1 : chunk;
}

/// 一段提示在 chunks of `chunk` 下，末尾短于 floor 的块所需的尾块行数；否则为 0。
/// chunk 本身低于 floor 时不是融合布局，取 min(chunk, tokens)。
constexpr int64_t tail_need(int64_t tokens, int64_t chunk, int64_t floor) {
    if (tokens <= 0 || chunk <= 0) return 0;
    if (chunk < floor) return tokens < chunk ? tokens : chunk;
    const int64_t last = tokens > chunk ? tokens - ((tokens - 1) / chunk) * chunk : tokens;
    return last < floor ? last : 0;
}

/// 按 256-token 网格为 tail_need 切出布局尾块，上限 floor - 1。
constexpr int64_t tail_layout(int64_t need, int64_t floor) {
    if (need <= 0 || floor <= 1) return 0;
    const int64_t grid = (need + 255) / 256 * 256;
    return grid < floor - 1 ? grid : floor - 1;
}

/// 一段提示的布局尾块。
constexpr int64_t segment_tail(int64_t tokens, int64_t chunk, int64_t floor) {
    return tail_layout(tail_need(tokens, chunk, floor), floor);
}

/// 在保持布局 chunk 不变时尾块只增不减；不足时直接回到 today 的 floor - 1。
constexpr int64_t next_tail(int64_t layout_chunk, int64_t layout_tail, int64_t want, int64_t need, int64_t floor) {
    if (layout_tail >= 0 && layout_chunk == want) return layout_tail >= need ? layout_tail : (floor > 1 ? floor - 1 : 0);
    return need;
}

/// 已按 lent_chunk/lent_tail 借出的布局能否直接服务后续 tokens 而不重新布局。
constexpr bool reuse_ok(int64_t want, int64_t tokens, int64_t lent_chunk, int64_t lent_tail, int64_t floor) {
    return want <= lent_chunk && tail_need(tokens, lent_chunk, floor) <= lent_tail;
}

}  // namespace strata::scheduler::loan_rules
