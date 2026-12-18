// include/strata/core/placement_table.hpp - multi-device architecture, placement layer
// (docs/MULTI_DEVICE_ARCHITECTURE.md section 4).
//
// A pure solver: model block sizes, ranked (layer, expert) pairs, and per-device memory budgets in priority
// order in; a PlacementTable out.  Device order is the only structural input: earlier devices get the hottest
// blocks that fit, and the remainder overflows to later devices (or is left unowned -> file/SSD fallback).
// Experts are atomic units (a single expert is never split across devices).
//
// Dense models have no routed experts.  For them the same table carries layer_owner: whole dense layers are
// placed in priority order, which is what the layered scheduler splits a dense model over.
#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "strata/core/device_backend.hpp"

namespace strata::core {

/// The single source of truth for "which device owns this block".
struct PlacementTable {
    int n_layers = 0;
    int n_experts = 0;
    std::vector<int8_t> expert_owner;            ///< [n_layers * n_experts], -1 = file/SSD fallback
    std::vector<int8_t> layer_owner;             ///< [n_layers] dense layer owner (extension for dense models)
    int ple_owner = -1;                          ///< device index, -1 = file/CPU fallback
    std::vector<std::vector<DeviceBlock>> warm_plan;   ///< per-device blocks to warm at start
    double est_window_ms = 0.0;

    int owner(int layer, int expert) const {
        if (layer < 0 || expert < 0 || layer >= n_layers || expert >= n_experts || expert_owner.empty()) return -1;
        return (int) expert_owner[(size_t) layer * (size_t) n_experts + (size_t) expert];
    }
    bool is_local(int device, int layer, int expert) const { return owner(layer, expert) == device; }
    int layer_owner_of(int layer) const {
        if (layer < 0 || layer >= n_layers || layer_owner.empty()) return -1;
        return (int) layer_owner[(size_t) layer];
    }
};

/// One device's budget, in priority order (index in the device order == index in the table).
struct PlacementDevice {
    uint64_t budget_bytes = 0;   ///< bytes available for model blocks on this device
    bool ple_capable = true;     ///< can this device hold the PLE table and gather its rows?
    uint64_t context_bytes = 0;  ///< KV/context reserve taken from budget_bytes before any block is placed
};

/// Placement solver input.
struct PlacementSolveInput {
    int n_layers = 0;
    int n_experts = 0;                         ///< 0 for a dense model
    std::vector<uint64_t> layer_blob_bytes;    ///< one expert's bytes per layer (single entry applies to all)
    uint64_t dense_layer_bytes = 0;            ///< > 0: assign whole layers to devices by priority order
    uint64_t ple_bytes = 0;                    ///< 0 = no PLE table
    std::vector<std::pair<int, int>> ranked;   ///< (layer, expert), hottest first
    std::vector<PlacementDevice> devices;      ///< priority order; device index i == devices[i]
    bool allow_ssd_fallback = true;            ///< leftover blocks get owner -1 (file/SSD)
    int ple_only_device = -1;                  ///< hint: device index that must hold PLE when capable/fits (-1: auto)
};

/// Solves the placement.  Pure function; deterministic.  Returns false with `err` on invalid input.
inline bool solve_placement(const PlacementSolveInput& in, PlacementTable& out, std::string& err) {
    out = PlacementTable{};
    err.clear();
    if (in.n_layers < 0 || in.n_experts < 0) { err = "negative layer or expert count"; return false; }
    if (in.devices.size() > 127) { err = "more than 127 devices (the table stores an int8 device index)"; return false; }
    if (in.n_layers > 0 && in.layer_blob_bytes.empty() && in.n_experts > 0) {
        err = "expert placement needs at least one layer_blob_bytes entry";
        return false;
    }
    if (in.n_layers > 0 && in.dense_layer_bytes > 0 && in.n_experts > 0)
        ;  // both may coexist; experts are placed first
    out.n_layers = in.n_layers;
    out.n_experts = in.n_experts;
    out.layer_owner.assign((size_t) in.n_layers, (int8_t) -1);
    out.expert_owner.assign((size_t) in.n_layers * (size_t) in.n_experts, (int8_t) -1);
    out.ple_owner = -1;
    if (in.devices.empty()) {
        if (in.n_layers > 0 || in.n_experts > 0 || in.ple_bytes > 0) err = "no devices to place blocks on";
        return err.empty();
    }
    std::vector<uint64_t> remaining(in.devices.size());
    for (size_t i = 0; i < in.devices.size(); ++i)
        remaining[i] = in.devices[i].budget_bytes > in.devices[i].context_bytes
                           ? in.devices[i].budget_bytes - in.devices[i].context_bytes : 0;
    auto first_fit = [&](uint64_t bytes) -> int {
        for (size_t i = 0; i < remaining.size(); ++i)
            if (remaining[i] >= bytes) return (int) i;
        return -1;
    };

    auto blob_of = [&](int layer) -> uint64_t {
        if (in.layer_blob_bytes.empty()) return 0;
        return in.layer_blob_bytes.size() == 1 ? in.layer_blob_bytes[0]
                                               : in.layer_blob_bytes[(size_t) layer];
    };

    // Priority: dense layers (mandatory), then PLE (used on every token), then routed experts (hottest first).
    if (in.dense_layer_bytes > 0)
        for (int l = 0; l < in.n_layers; ++l) {
            const int d = first_fit(in.dense_layer_bytes);
            if (d < 0) continue;
            remaining[(size_t) d] -= in.dense_layer_bytes;
            out.layer_owner[(size_t) l] = (int8_t) d;
        }

    if (in.ple_bytes > 0) {
        int d = -1;
        const int hint = in.ple_only_device;
        if (hint >= 0 && (size_t) hint < remaining.size() && in.devices[(size_t) hint].ple_capable &&
            remaining[(size_t) hint] >= in.ple_bytes)
            d = hint;
        else
            for (size_t i = 0; i < remaining.size(); ++i)
                if (in.devices[i].ple_capable && remaining[i] >= in.ple_bytes) { d = (int) i; break; }
        if (d >= 0) {
            remaining[(size_t) d] -= in.ple_bytes;
            out.ple_owner = d;
        }
    }

    if (in.n_experts > 0 && in.n_layers > 0) {
        // Ranked pairs first (hottest first), then the unlisted pairs in (layer, expert) order.
        std::vector<uint8_t> seen((size_t) in.n_layers * (size_t) in.n_experts, 0);
        auto place_pair = [&](int l, int e) {
            if (l < 0 || e < 0 || l >= in.n_layers || e >= in.n_experts) return;
            const size_t idx = (size_t) l * (size_t) in.n_experts + (size_t) e;
            if (seen[idx]) return;
            seen[idx] = 1;
            const uint64_t bytes = blob_of(l);
            const int d = first_fit(bytes);
            if (d < 0) return;   // stays -1: file/SSD fallback
            remaining[(size_t) d] -= bytes;
            out.expert_owner[idx] = (int8_t) d;
        };
        for (const auto& pr : in.ranked) place_pair(pr.first, pr.second);
        for (int l = 0; l < in.n_layers; ++l)
            for (int e = 0; e < in.n_experts; ++e) place_pair(l, e);
    }
    return true;
}

}  // namespace strata::core
