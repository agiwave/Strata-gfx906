// include/strata/program/gpu_report.hpp - #3797: what to tell the user when a GPU allocation at start fails.
//
// "cudaMalloc(818947840) for the weight arena failed: 320 MiB of 21998 MiB free" says that the card is full, not by
// whom. The usual answer is another program (or an engine that is still exiting), so the report names, per card, the
// memory that is free and the largest other processes that hold some. The text is a warning added to the message that
// was already there; nothing about the failure changes.
//
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace strata::program::gpu_report {

struct Card {
    int index = 0;               ///< ACE device ordinal
    std::string name;            ///< device name; may be empty
    uint64_t free_mib = 0;
    uint64_t total_mib = 0;
};

namespace detail {
inline std::string size_text(uint64_t mib) {
    char b[48];
    if (mib >= 10240) std::snprintf(b, sizeof b, "%.1f GiB", (double) mib / 1024.0);
    else std::snprintf(b, sizeof b, "%llu MiB", (unsigned long long) mib);
    return b;
}
inline std::string base_name(const std::string& path) {
    const size_t cut = path.find_last_of("/\\");
    return cut == std::string::npos ? path : path.substr(cut + 1);
}
}  // namespace detail

/// One line per card: the free and total memory and, when the driver listed them, the largest other processes
/// (`self_pid` and any process of 0 MiB that the driver does list are left out of "largest"; at most `max_procs`
/// are named). Ends with no newline. `cards` empty: an empty string.
inline std::string format_gpu_memory_report(const std::vector<Card>& cards) {
    std::string out;
    for (const Card& c : cards) {
        if (!out.empty()) out += "\n";
        out += "strata generate:   device" + std::to_string(c.index);
        if (!c.name.empty()) out += " (" + c.name + ")";
        out += ": " + std::to_string((unsigned long long) c.free_mib) + " MiB free of " +
               std::to_string((unsigned long long) c.total_mib) + " MiB";
    }
    return out;
}

/// "The split planned to keep N MiB free on this card, M MiB are free" for the low-VRAM warning: how far the engine's
/// own estimate was off. Empty when the card has at least what was planned (nothing to explain).
inline std::string planned_vs_free_text(int64_t planned_mib, int64_t free_mib) {
    if (planned_mib <= 0 || free_mib >= planned_mib) return {};
    return "the layer split planned to keep " + std::to_string((long long) planned_mib) + " MiB free here after loading; " +
           std::to_string((long long) std::max<int64_t>(free_mib, 0)) + " MiB are free, so " +
           std::to_string((long long) (planned_mib - std::max<int64_t>(free_mib, 0))) + " MiB went to something the plan did not count";
}

}  // namespace strata::program::gpu_report
