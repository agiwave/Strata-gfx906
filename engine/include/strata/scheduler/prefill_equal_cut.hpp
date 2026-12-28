// include/strata/scheduler/prefill_equal_cut.hpp - 与模型无关的长提示等分切块规则。
#pragma once

#include <cstdint>
#include <limits>

namespace strata::scheduler::equal_cut {

/// 一段提示的切分方式。
enum class Cut {
    today,    // 满块加余块
    opt_in,   // 显式开启的等分（最后一块短于 floor 时回退 today）
    equal,    // n = ceil(tokens / max_chunk) 个等长块，每块不低于 floor
};

/// 环境变量 "0" 保持 today；单设备默认 equal；多设备仅 "1" 取 opt_in。
constexpr Cut pick(const char* env, bool one_gpu) {
    if (env != nullptr && env[0] == '0') return Cut::today;
    if (one_gpu) return Cut::equal;
    return env != nullptr && env[0] == '1' ? Cut::opt_in : Cut::today;
}

/// 按 256-token 网格向上取整，且不超过 max_chunk。
constexpr int64_t today_chunk(int64_t tokens, int64_t max_chunk) {
    if (tokens <= 0 || max_chunk <= 0) return 0;
    const int64_t rounded = tokens > std::numeric_limits<int64_t>::max() - 255 ? tokens : ((tokens + 255) / 256) * 256;
    return rounded < max_chunk ? rounded : max_chunk;
}

/// 等分块的最小阈值：配置 chunk >= kEqualMinApplies 时生效，避免过短的流式块掩盖专家拷贝开销。
inline constexpr int64_t kEqualMinChunk = 6144;
inline constexpr int64_t kEqualMinChunk2 = 5400;
inline constexpr int64_t kEqualMinApplies = 8192;
constexpr int64_t equal_min_chunk(int64_t n) {
    return n == 2 ? kEqualMinChunk2 : kEqualMinChunk;
}
constexpr bool short_equal(int64_t per, int64_t n, int64_t max_chunk) {
    return max_chunk >= kEqualMinApplies && per < equal_min_chunk(n);
}

/// 一段提示按 chunk 切分的块数。
constexpr int64_t chunk_count(int64_t tokens, int64_t chunk) {
    return tokens <= 0 || chunk <= 0 ? 0 : tokens / chunk + (tokens % chunk != 0);
}

/// 显式开启的等分：n 块、每块按 256 网格取整，n <= 1 或末块短于 floor 时回退 today。
constexpr int64_t opt_in_chunk(int64_t tokens, int64_t max_chunk, int64_t floor) {
    const int64_t plain = today_chunk(tokens, max_chunk);
    if (tokens <= 0 || max_chunk <= 0) return plain;
    const int64_t n = chunk_count(tokens, max_chunk);
    const int64_t last = tokens - (n - 1) * max_chunk;
    if (n <= 1 || last < floor) return plain;
    const int64_t per = tokens / n + (tokens % n != 0);
    const int64_t rounded = per > std::numeric_limits<int64_t>::max() - 255 ? per : ((per + 255) / 256) * 256;
    return rounded < max_chunk ? rounded : max_chunk;
}

/// 等分切块：n 块、每块 E = ceil(tokens / n)，不按 256 取整以保证末块不低于 floor；
/// 过短或末块低于 floor 时回退 today。
constexpr int64_t equal_chunk(int64_t tokens, int64_t max_chunk, int64_t floor) {
    const int64_t plain = today_chunk(tokens, max_chunk);
    if (tokens <= max_chunk || max_chunk <= 0) return plain;
    const int64_t n = chunk_count(tokens, max_chunk);
    const int64_t per = tokens / n + (tokens % n != 0);
    const int64_t last = tokens - (n - 1) * per;
    if (per > max_chunk || last < floor || last <= 0) return plain;
    if (short_equal(per, n, max_chunk)) return plain;
    return per;
}

/// 仅因最小等分块阈值被拒绝的等分块大小，否则为 0。
constexpr int64_t declined_equal(int64_t tokens, int64_t max_chunk, int64_t floor) {
    if (tokens <= max_chunk || max_chunk <= 0) return 0;
    const int64_t n = chunk_count(tokens, max_chunk);
    const int64_t per = tokens / n + (tokens % n != 0);
    const int64_t last = tokens - (n - 1) * per;
    if (per > max_chunk || last < floor || last <= 0) return 0;
    return short_equal(per, n, max_chunk) ? per : 0;
}

/// today 切法的借用放不下而等分切法放得下时，保留等分。
constexpr bool keep_equal(int64_t today_need, int64_t equal_need, int64_t room) {
    const bool today_fits = today_need > 0 && today_need <= room;
    const bool equal_fits = equal_need > 0 && equal_need <= room;
    return !today_fits && equal_fits;
}

/// 按 cut 返回一段提示的 chunk，不超过 max_chunk。
constexpr int64_t chunk(Cut cut, int64_t tokens, int64_t max_chunk, int64_t floor) {
    return cut == Cut::equal ? equal_chunk(tokens, max_chunk, floor)
         : cut == Cut::opt_in ? opt_in_chunk(tokens, max_chunk, floor)
                              : today_chunk(tokens, max_chunk);
}

/// 等分借用的槽位不得大于 today 的借用。
constexpr bool loan_ok(int64_t equal_slots, int64_t today_slots) {
    return equal_slots > 0 && today_slots > 0 && equal_slots <= today_slots;
}

}  // namespace strata::scheduler::equal_cut
