// include/strata/core/device_policy.hpp - multi-device architecture, configuration layer
// (docs/MULTI_DEVICE_ARCHITECTURE.md section 6): structured user intent instead of the positional
// "--device-policy hot-cold[-ple]" string.
//
// Pure parsing and validation, no GPU and no global state, so every rule is unit-tested on a CPU runner.
// The old --device-policy string keeps working through device_policy_spec_from_legacy().
#pragma once

#include <cctype>
#include <cstdint>
#include <string>
#include <vector>

#include "strata/core/device_backend.hpp"

namespace strata::core {

/// One device reference, e.g. "cuda:0", "hip:0", "cpu" (ordinal 0).
struct DeviceRef {
    DeviceKind kind = DeviceKind::Unknown;
    int ordinal = 0;
    bool operator==(const DeviceRef& o) const { return kind == o.kind && ordinal == o.ordinal; }
};

inline std::string device_ref_text(const DeviceRef& r) {
    if (r.kind == DeviceKind::Cpu) return "cpu";
    return std::string(device_kind_name(r.kind)) + ":" + std::to_string(r.ordinal);
}

inline std::string trim_copy(std::string_view s) {
    size_t b = 0, e = s.size();
    while (b < e && std::isspace((unsigned char) s[b])) ++b;
    while (e > b && std::isspace((unsigned char) s[e - 1])) --e;
    return std::string(s.substr(b, e - b));
}

/// Parses one reference: "cuda:N", "hip:N", "cpu" (also "cpu:0"), "metal[:N]", "sycl[:N]".
inline bool parse_device_ref(std::string_view text, DeviceRef& out, std::string& err) {
    const std::string t = trim_copy(text);
    if (t.empty()) { err = "empty device reference"; return false; }
    const size_t colon = t.find(':');
    const std::string kind_s = trim_copy(t.substr(0, colon == std::string::npos ? t.size() : colon));
    const DeviceKind kind = device_kind_from_name(kind_s);
    if (kind == DeviceKind::Unknown) {
        err = "unknown device kind '" + kind_s + "' (use cuda, hip, cpu, metal or sycl)";
        return false;
    }
    int ordinal = 0;
    if (colon != std::string::npos) {
        const std::string num_s = trim_copy(t.substr(colon + 1));
        if (num_s.empty() || num_s.find_first_not_of("0123456789") != std::string::npos) {
            err = "device '" + t + "': ordinal must be a non-negative integer";
            return false;
        }
        try {
            ordinal = std::stoi(num_s);
        } catch (...) {
            err = "device '" + t + "': ordinal is out of range";
            return false;
        }
        if (kind == DeviceKind::Cpu && ordinal != 0) {
            err = "device '" + t + "': the CPU pool has one ordinal (0)";
            return false;
        }
    }
    out = DeviceRef{kind, ordinal};
    return true;
}

using DeviceOrder = std::vector<DeviceRef>;

/// Parses "cuda:0,hip:0,cpu" into an ordered device list.  Rejects empty entries, unknown kinds and duplicates.
inline bool parse_device_order(std::string_view text, DeviceOrder& out, std::string& err) {
    out.clear();
    size_t at = 0;
    while (at <= text.size()) {
        const size_t comma = text.find(',', at);
        const std::string_view part = text.substr(at, comma == std::string_view::npos ? std::string_view::npos : comma - at);
        if (trim_copy(part).empty()) {
            err = "device order has an empty entry";
            return false;
        }
        DeviceRef ref;
        if (!parse_device_ref(part, ref, err)) return false;
        for (const DeviceRef& have : out)
            if (have == ref) {
                err = "device '" + device_ref_text(ref) + "' appears twice in the device order";
                return false;
            }
        out.push_back(ref);
        if (comma == std::string_view::npos) break;
        at = comma + 1;
    }
    if (out.empty()) { err = "device order is empty"; return false; }
    return true;
}

/// Parses a byte budget value: an integer with an optional binary suffix (B, KiB, MiB, GiB, K, M, G).
/// Floats are refused: budgets are exact byte counts.
inline bool parse_byte_budget(std::string_view text, uint64_t& out, std::string& err) {
    const std::string t = trim_copy(text);
    if (t.empty()) { err = "empty byte budget"; return false; }
    size_t i = 0;
    while (i < t.size() && std::isdigit((unsigned char) t[i])) ++i;
    if (i == 0) { err = "budget '" + t + "': expected an integer byte count"; return false; }
    if (i < t.size() && (t[i] == '.' || t[i] == 'e' || t[i] == 'E')) {
        err = "budget '" + t + "': use an integer byte count, not a float";
        return false;
    }
    uint64_t value = 0;
    for (size_t j = 0; j < i; ++j) {
        const uint64_t d = (uint64_t) (t[j] - '0');
        if (value > (UINT64_MAX - d) / 10) { err = "budget '" + t + "': out of range"; return false; }
        value = value * 10 + d;
    }
    const std::string suffix = trim_copy(t.substr(i));
    uint64_t mult = 1;
    if (suffix.empty() || suffix == "B") mult = 1;
    else if (suffix == "K" || suffix == "KiB") mult = 1024ull;
    else if (suffix == "M" || suffix == "MiB") mult = 1024ull * 1024ull;
    else if (suffix == "G" || suffix == "GiB") mult = 1024ull * 1024ull * 1024ull;
    else if (suffix == "KB") mult = 1000ull;
    else if (suffix == "MB") mult = 1000ull * 1000ull;
    else if (suffix == "GB") mult = 1000ull * 1000ull * 1000ull;
    else { err = "budget '" + t + "': unknown suffix '" + suffix + "' (use B, KiB, MiB, GiB)"; return false; }
    if (value > UINT64_MAX / mult) { err = "budget '" + t + "': out of range"; return false; }
    out = value * mult;
    return true;
}

/// Parses --device-budget entries for an ordered device list.  Each entry is `device=bytes` or a positional
/// `bytes` (assigned to the next device without a budget).  Bytes are exact integers with an optional suffix.
/// Output `budgets` has one entry per device in `order`; 0 means "not set" (the engine sizes it).
inline bool parse_device_budgets(std::string_view text, const std::vector<std::string>& order,
                                 std::vector<uint64_t>& budgets, std::string& err) {
    budgets.assign(order.size(), 0);
    const std::string all = trim_copy(text);
    if (all.empty()) return true;
    size_t at = 0;
    while (at <= all.size()) {
        const size_t comma = all.find(',', at);
        const std::string e = trim_copy(all.substr(at, comma == std::string::npos ? std::string::npos : comma - at));
        if (!e.empty()) {
            const size_t eq = e.find('=');
            uint64_t bytes = 0;
            if (eq == std::string::npos) {
                if (!parse_byte_budget(e, bytes, err)) return false;
                size_t slot = order.size();
                for (size_t i = 0; i < budgets.size(); ++i)
                    if (budgets[i] == 0) { slot = i; break; }
                if (slot == order.size()) { err = "device budget '" + e + "': more positional budgets than devices"; return false; }
                budgets[slot] = bytes;
            } else {
                const std::string key = trim_copy(e.substr(0, eq));
                if (!parse_byte_budget(e.substr(eq + 1), bytes, err)) return false;
                bool set = false;
                for (size_t i = 0; i < order.size(); ++i) {
                    if (order[i] == key) {
                        if (budgets[i] != 0) { err = "device budget for '" + key + "' appears twice"; return false; }
                        budgets[i] = bytes;
                        set = true;
                        break;
                    }
                }
                if (!set) { err = "device budget names '" + key + "' which is not in --device-order"; return false; }
            }
        }
        if (comma == std::string::npos) break;
        at = comma + 1;
    }
    return true;
}

/// Structured user intent (docs/MULTI_DEVICE_ARCHITECTURE.md 6.1).
struct DevicePolicySpec {
    std::vector<std::string> device_order;   ///< ["cuda:0", "hip:0", "cpu"]; empty = auto-detect
    int64_t expert_budget_gib = -1;          ///< -1 = automatic (per-device free_bytes)
    int64_t ple_budget_gib = -1;
    bool allow_cpu_fallback = true;          ///< allow CPU as the last tier
    bool allow_ssd_fallback = true;          ///< allow SSD/file tier fallback
    std::string placement_hint = "capacity_first";   ///< "capacity_first" | "latency_first"
    std::string scheduler = "layered";       ///< "layered" | "parallel" | "hybrid"
    bool order_flag = false;                 ///< --device-order was given (wins over --device-policy)
};

inline bool valid_scheduler_name(std::string_view s) {
    return s == "layered" || s == "parallel" || s == "hybrid";
}

/// Parses --device-order and --scheduler into a DevicePolicySpec.  Empty values keep the defaults.
inline bool parse_device_policy_spec(std::string_view device_order_flag, std::string_view scheduler_flag,
                                     DevicePolicySpec& out, std::string& err) {
    out = DevicePolicySpec{};
    const std::string order_s = trim_copy(device_order_flag);
    if (!order_s.empty()) {
        DeviceOrder order;
        if (!parse_device_order(order_s, order, err)) return false;
        out.order_flag = true;
        for (const DeviceRef& r : order) out.device_order.push_back(device_ref_text(r));
    }
    const std::string sched = trim_copy(scheduler_flag);
    if (!sched.empty()) {
        if (!valid_scheduler_name(sched)) {
            err = "unknown scheduler '" + sched + "' (use layered, parallel or hybrid)";
            return false;
        }
        out.scheduler = sched;
    }
    return true;
}

/// The legacy policy string as a structured spec: "cuda-hip" -> ["cuda:0", "hip:0"], "cuda-cpu" -> ["cuda:0", "cpu"].
/// Returns false (and leaves `out` empty) when the string is not HOT-COLD[-PLE].
inline bool device_policy_spec_from_legacy(std::string_view policy, DevicePolicySpec& out, std::string& err) {
    out = DevicePolicySpec{};
    std::string pol = trim_copy(policy);
    if (pol.empty()) { err = "empty device policy"; return false; }
    for (char& c : pol)
        if (c == ':' || c == ',') c = '-';
    std::vector<std::string> parts;
    size_t at = 0;
    while (at <= pol.size()) {
        const size_t dash = pol.find('-', at);
        parts.push_back(pol.substr(at, dash == std::string::npos ? std::string::npos : dash - at));
        if (dash == std::string::npos) break;
        at = dash + 1;
    }
    if (parts.size() < 2 || parts.size() > 3 || parts[0].empty() || parts[1].empty()) {
        err = "use HOT-COLD[-PLE], e.g. cuda-cpu, cuda-ram, cuda-hip, hip-cpu";
        return false;
    }
    auto role_ref = [&](const std::string& role) -> bool {
        if (role == "cpu") { out.device_order.push_back("cpu"); return true; }
        if (role == "ram") return true;   // hot device's pinned host RAM: no separate device ref
        if (role == "cuda" || role == "hip" || role == "metal" || role == "sycl") {
            out.device_order.push_back(role + ":0");
            return true;
        }
        return false;
    };
    for (const std::string& role : parts)
        if (!role_ref(role)) {
            err = "unknown device role '" + role + "'";
            return false;
        }
    return true;
}

}  // namespace strata::core
