#pragma once
#include <cstdint>
namespace strata::scheduler {
struct SelectorOp {
    bool rows=false;
    bool pack_prompt_keys=true;
    constexpr bool pack_keys(int64_t queries, int64_t reach, uint64_t scratch) const noexcept {
        return pack_prompt_keys && queries>=512 && reach>=4096 && reach<=int64_t(scratch/256)-31;
    }
    bool cluster=true;
    bool old=false, capacity_guard=false, any_card=false, sm70_perf=true;
    int min_blocks=-1, thread=-1, halve=-1;
    bool multi=true, stream=true;
    bool log_thread=false;
    bool early_exit=true, lsa=false;
    int split=-1, sample=-1;
    int wide_threshold=0, block512=-1;
    bool sm75_perf=true, e12=false;
    constexpr bool score_defaults(int cc) const noexcept {
        return (cc==75 && sm75_perf) || (cc==70 && sm70_perf);
    }
};
}
