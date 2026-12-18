// tests/core/placement_table_test.cpp - the placement solver (docs/MULTI_DEVICE_ARCHITECTURE.md section 4).
// Pure CPU, no GPU, no model.  Covers the dense Qwen3.5-0.8B-shaped layer split and the Qwen4 35B expert
// placement (40 layers x 256 experts) over cuda/hip/cpu.
#include "strata/core/placement_table.hpp"

#include <cstdio>
#include <string>
#include <vector>

using namespace strata::core;

namespace {
int g_fail = 0;
void check(bool ok, const std::string& what) {
    if (ok) return;
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    ++g_fail;
}
constexpr uint64_t GiB = 1ull << 30;
constexpr uint64_t MiB = 1ull << 20;
constexpr uint64_t KiB = 1ull << 10;
}  // namespace

int main() {
    // ---- dense model, step 4 scenario: device order hip:0 (0.4 GiB) then cpu (10 GiB) ----
    // Qwen3.5-0.8B Q8_0: 25 blocks (24 trunk + 1 MTP), 795 MiB total, ~33 MiB a block.
    {
        PlacementSolveInput in;
        in.n_layers = 25;
        in.n_experts = 0;
        in.dense_layer_bytes = 34 * MiB;
        in.devices = {{(uint64_t) (0.4 * GiB), true}, {10 * GiB, true}};
        PlacementTable t;
        std::string err;
        check(solve_placement(in, t, err), "dense hip+cpu solves: " + err);
        int on_hip = 0, on_cpu = 0, unowned = 0;
        for (int l = 0; l < 25; ++l) {
            const int d = t.layer_owner_of(l);
            if (d == 0) ++on_hip;
            else if (d == 1) ++on_cpu;
            else ++unowned;
        }
        check(unowned == 0, "dense: every layer is placed");
        check(on_hip > 0 && on_cpu > 0, "dense: hip takes the first layers, cpu takes the overflow");
        check((uint64_t) on_hip * in.dense_layer_bytes <= (uint64_t) (0.4 * GiB), "dense: hip stays within its 0.4 GiB budget");
        check((uint64_t) on_cpu * in.dense_layer_bytes <= 10 * GiB, "dense: cpu stays within 10 GiB");
        check(on_hip == 12, "dense: 0.4 GiB holds 12 layers of 34 MiB (floor)");
        check(on_hip + on_cpu == 25, "dense: no layer is lost");
        // priority order: the first layers go to the first device
        for (int l = 0; l < on_hip; ++l) check(t.layer_owner_of(l) == 0, "dense: early layers on the first device");
        for (int l = on_hip; l < 25; ++l) check(t.layer_owner_of(l) == 1, "dense: later layers on the next device");
    }

    // ---- dense three-device scenario: cuda:0 (0.3 GiB) + hip:0 (0.4 GiB) + cpu (10 GiB) ----
    // Qwen3.5-0.8B Q8_0: 25 blocks of ~34 MiB.  The first GPU takes 9 layers, the second 12, CPU the last 4.
    {
        PlacementSolveInput in;
        in.n_layers = 25;
        in.n_experts = 0;
        in.dense_layer_bytes = 34 * MiB;
        in.devices = {{(uint64_t) (0.3 * GiB), true}, {(uint64_t) (0.4 * GiB), true}, {10 * GiB, true}};
        PlacementTable t;
        std::string err;
        check(solve_placement(in, t, err), "dense cuda+hip+cpu solves: " + err);
        int on_cuda = 0, on_hip = 0, on_cpu = 0, unowned = 0;
        for (int l = 0; l < 25; ++l) {
            const int d = t.layer_owner_of(l);
            if (d == 0) ++on_cuda;
            else if (d == 1) ++on_hip;
            else if (d == 2) ++on_cpu;
            else ++unowned;
        }
        check(unowned == 0, "dense 3-device: every layer is placed");
        check(on_cuda == 9, "dense 3-device: 0.3 GiB holds 9 layers of 34 MiB (floor)");
        check(on_hip == 12, "dense 3-device: 0.4 GiB holds 12 layers of 34 MiB (floor)");
        check(on_cpu == 4, "dense 3-device: cpu takes the 4 overflow layers");
        check((uint64_t) on_cuda * in.dense_layer_bytes <= (uint64_t) (0.3 * GiB), "dense 3-device: cuda within budget");
        check((uint64_t) on_hip * in.dense_layer_bytes <= (uint64_t) (0.4 * GiB), "dense 3-device: hip within budget");
        check((uint64_t) on_cpu * in.dense_layer_bytes <= 10 * GiB, "dense 3-device: cpu within budget");
        for (int l = 0; l < 9; ++l) check(t.layer_owner_of(l) == 0, "dense 3-device: first 9 layers on cuda");
        for (int l = 9; l < 21; ++l) check(t.layer_owner_of(l) == 1, "dense 3-device: next 12 layers on hip");
        for (int l = 21; l < 25; ++l) check(t.layer_owner_of(l) == 2, "dense 3-device: last 4 layers on cpu");
    }

    // ---- dense with a device too small for even one layer: overflow to cpu ----
    {
        PlacementSolveInput in;
        in.n_layers = 4;
        in.dense_layer_bytes = 100 * MiB;
        in.devices = {{50 * MiB, true}, {1 * GiB, true}};
        PlacementTable t;
        std::string err;
        check(solve_placement(in, t, err), "dense tiny-first solves");
        check(t.layer_owner_of(0) == 1 && t.layer_owner_of(3) == 1, "dense: a device below one layer gets none, overflow goes on");
    }

    // ---- dense with nobody fitting: layers stay unowned (-1 = file/SSD fallback) ----
    {
        PlacementSolveInput in;
        in.n_layers = 3;
        in.dense_layer_bytes = 100 * MiB;
        in.devices = {{10 * MiB, true}};
        in.allow_ssd_fallback = true;
        PlacementTable t;
        std::string err;
        check(solve_placement(in, t, err), "dense no-fit solves");
        check(t.layer_owner_of(0) == -1 && t.layer_owner_of(2) == -1, "dense: no fit leaves layer unowned");
    }

    // ---- step 4 scenario with experts: hip 0.4 GiB cannot hold the model, cpu 10 GiB does ----
    {
        PlacementSolveInput in;
        in.n_layers = 20;
        in.n_experts = 16;
        in.layer_blob_bytes = {4 * MiB};   // 320 experts x 4 MiB = 1.25 GiB, more than hip's 0.4 GiB
        in.ranked = {{0, 0}, {1, 1}, {2, 2}, {3, 3}};
        in.devices = {{(uint64_t) (0.4 * GiB), true}, {10 * GiB, true}};
        PlacementTable t;
        std::string err;
        check(solve_placement(in, t, err), "expert hip+cpu solves: " + err);
        int hip = 0, cpu = 0, none = 0;
        for (int l = 0; l < 20; ++l)
            for (int e = 0; e < 16; ++e) {
                const int d = t.owner(l, e);
                if (d == 0) ++hip;
                else if (d == 1) ++cpu;
                else ++none;
            }
        check(none == 0, "experts: every expert is placed on some device");
        check(hip > 0 && cpu > 0, "experts: hip holds what fits, cpu holds the overflow");
        check((uint64_t) hip * 4 * MiB <= (uint64_t) (0.4 * GiB), "experts: hip stays within its budget");
        check((uint64_t) cpu * 4 * MiB <= 10 * GiB, "experts: cpu stays within its budget");
        check(hip + cpu == 20 * 16, "experts: none is dropped");
        check(t.is_local(0, 0, 0) && t.is_local(0, 1, 1), "experts: hottest ranked pairs sit on the priority device");
    }

    // ---- step 5 scenario: Qwen4 35B (40 layers x 256 experts) over cuda / hip / cpu ----
    // ~4.5 MiB a blob = 40 GiB of experts; cuda 10 GiB usable, hip 20 GiB usable, cpu 9 GiB usable.
    {
        PlacementSolveInput in;
        in.n_layers = 40;
        in.n_experts = 256;
        in.layer_blob_bytes = {45 * MiB / 10};
        in.devices = {{10 * GiB, true}, {20 * GiB, true}, {9 * GiB, true}};
        PlacementTable t;
        std::string err;
        check(solve_placement(in, t, err), "qwen4 cuda+hip+cpu solves: " + err);
        uint64_t bytes[3] = {0, 0, 0};
        uint64_t count[3] = {0, 0, 0};
        int none = 0;
        for (int l = 0; l < 40; ++l)
            for (int e = 0; e < 256; ++e) {
                const int d = t.owner(l, e);
                if (d < 0) { ++none; continue; }
                bytes[d] += in.layer_blob_bytes[0];
                ++count[d];
            }
        check(none > 0, "qwen4: the coldest experts stay on the file/SSD fallback (-1)");
        check(count[0] > 0 && count[1] > 0 && count[2] > 0, "qwen4: cuda, hip and cpu all hold experts");
        check(bytes[0] <= 10 * GiB && bytes[1] <= 20 * GiB && bytes[2] <= 9 * GiB, "qwen4: every device stays within its budget");
        check(count[0] + count[1] + count[2] + (uint64_t) none == 40 * 256, "qwen4: every pair has exactly one owner");
    }

    // ---- PLE placement: first capable device that fits; skips an incapable one ----
    {
        PlacementSolveInput in;
        in.n_layers = 0;
        in.ple_bytes = 2 * GiB;
        in.devices = {{3 * GiB, false}, {1 * GiB, true}, {8 * GiB, true}};
        PlacementTable t;
        std::string err;
        check(solve_placement(in, t, err), "PLE placement solves");
        check(t.ple_owner == 2, "PLE skips an incapable device and a too-small one");
        in.devices = {{3 * GiB, true}, {8 * GiB, true}};
        check(solve_placement(in, t, err) && t.ple_owner == 0, "PLE takes the first capable device with room");
        in.devices = {{1 * GiB, true}};
        check(solve_placement(in, t, err) && t.ple_owner == -1, "PLE stays unowned when no device fits");
    }

    // ---- context reserve: KV/context takes budget before experts ----
    {
        PlacementSolveInput in;
        in.n_layers = 4;
        in.n_experts = 8;
        in.layer_blob_bytes = {1 * GiB};
        in.devices = {{10 * GiB, true, 2 * GiB}};   // 10 GiB total, 2 GiB context -> 8 experts fit
        PlacementTable t;
        std::string err;
        check(solve_placement(in, t, err), "context reserve solves: " + err);
        int placed = 0;
        for (int l = 0; l < 4; ++l)
            for (int e = 0; e < 8; ++e)
                if (t.owner(l, e) == 0) ++placed;
        check(placed == 8, "context reserve: 2 GiB context leaves 8 GiB for 8 experts");
    }

    // ---- PLE has priority over cold experts; when PLE does not fit it stays unowned and experts still use the budget ----
    {
        PlacementSolveInput in;
        in.n_layers = 10;
        in.n_experts = 1;
        in.layer_blob_bytes = {1 * GiB};
        in.ple_bytes = 3 * GiB;
        in.devices = {{10 * GiB, true}};
        PlacementTable t;
        std::string err;
        check(solve_placement(in, t, err), "PLE priority solves: " + err);
        check(t.ple_owner == 0, "PLE priority: PLE takes the first device");
        int placed = 0;
        for (int l = 0; l < 10; ++l) if (t.owner(l, 0) == 0) ++placed;
        check(placed == 7, "PLE priority: 3 GiB PLE leaves 7 GiB for 7 experts");

        in.ple_bytes = 12 * GiB;
        check(solve_placement(in, t, err), "PLE too large solves: " + err);
        check(t.ple_owner == -1, "PLE too large: PLE stays unowned (CPU fallback)");
        placed = 0;
        for (int l = 0; l < 10; ++l) if (t.owner(l, 0) == 0) ++placed;
        check(placed == 10, "PLE too large: experts still use the full 10 GiB budget");
    }

    // ---- invalid input ----
    {
        PlacementSolveInput in;
        in.n_layers = 2;
        in.n_experts = 4;
        in.layer_blob_bytes = {1 * MiB};
        in.devices.clear();
        PlacementTable t;
        std::string err;
        check(!solve_placement(in, t, err) && !err.empty(), "no devices is an error");
    }

    std::printf(g_fail ? "placement_table_test: %d FAILED\n" : "placement_table_test: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
