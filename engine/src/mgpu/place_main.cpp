// src/mgpu/place_main.cpp - `strata-place`: turn a measured topology (strata-topo --json) into a layer-split / expert-placement recommendation.
//
// CPU only (links strata_mgpu_core, no GPU header): it reads the DeviceSet JSON and runs the pure planners of placement.hpp.  It changes nothing on
// the machine and starts no engine.  The model's numbers are ESTIMATES (placement.hpp): the output says so and gives the predicted window time of
// the recommendation next to the same model with only the primary card, so a person can see whether the extra cards pay before committing a run.
#include "strata/mgpu/placement.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace strata::mgpu;

namespace {

constexpr uint64_t kMiB = 1ull << 20;
constexpr uint64_t kGiB = 1ull << 30;

void usage() {
    std::fputs("usage: strata-place --topology FILE [--json]\n"
               "                   --layers N --experts N --top-k K --expert-mib M\n"
               "                   [--dense-mib M] [--kv-per-layer-mib M] [--budget-mib M]\n"
               "                   [--expert-budget-mib N,N,...] [--window-rows T] [--hidden H]\n"
               "                   [--host-ram-mib M] [--share F,F,...] [--mem-eff F]\n"
               "  Reads a topology written by `strata-topo --json` and prints the suggested layer split and expert placement.\n"
               "  The model is an estimate (placement.hpp): the predicted ms per window is shown for the recommendation and for the\n"
               "  primary card alone.  Nothing is changed, no model is loaded, no GPU is opened.\n"
               "  --topology FILE            DeviceSet JSON from strata-topo --json (use - for stdin)\n"
               "  --layers / --experts / --top-k / --expert-mib   the MoE model: layers, experts per layer, routed top-k, one expert's bytes\n"
               "  --dense-mib M              dense/attention weights per layer is M/layers; default 0\n"
               "  --kv-per-layer-mib M       KV bytes per layer per card (taken from every card's budget); default 0\n"
               "  --budget-mib M             usable VRAM per card (default: vram_free of each card)\n"
               "  --expert-budget-mib N,N    room for experts on each card in device order (default: budget - dense - KV)\n"
               "  --window-rows T            rows in one decode/verify window (default 8)\n"
               "  --hidden H                 activation width in floats (default 2560)\n"
               "  --host-ram-mib M           RAM budget for experts that do not fit on a card (default: unlimited)\n"
               "  --share F,F                fixed expert share per non-primary card (default: let the cost model decide)\n"
               "  --mem-eff F                share of measured memory bandwidth the expert kernels reach (default 0.7)\n",
               stderr);
}

bool parse_double(const std::string& s, double& out) {
    char* e = nullptr;
    out = std::strtod(s.c_str(), &e);
    return e != s.c_str() && *e == '\0';
}

bool parse_u64_list(const std::string& s, std::vector<uint64_t>& out) {
    out.clear();
    size_t pos = 0;
    while (pos <= s.size()) {
        size_t c = s.find(',', pos);
        if (c == std::string::npos) c = s.size();
        if (c == pos) return false;
        char* e = nullptr;
        const std::string part = s.substr(pos, c - pos);
        const unsigned long long v = std::strtoull(part.c_str(), &e, 10);
        if (e == part.c_str() || *e != '\0') return false;
        out.push_back((uint64_t) v);
        pos = c + 1;
    }
    return true;
}

bool parse_double_list(const std::string& s, std::vector<double>& out) {
    out.clear();
    size_t pos = 0;
    while (pos <= s.size()) {
        size_t c = s.find(',', pos);
        if (c == std::string::npos) c = s.size();
        if (c == pos) return false;
        double v = 0.0;
        if (!parse_double(s.substr(pos, c - pos), v)) return false;
        out.push_back(v);
        pos = c + 1;
    }
    return true;
}

std::string jstr(const std::string& s) {
    std::string o = "\"";
    for (char c : s) {
        if (c == '"' || c == '\\') { o += '\\'; o += c; }
        else if (c == '\n') o += "\\n";
        else if (c == '\t') o += "\\t";
        else o += c;
    }
    o += '"';
    return o;
}

std::string read_file(const std::string& path) {
    if (path == "-") {
        std::ostringstream o;
        o << std::cin.rdbuf();
        return o.str();
    }
    std::ifstream f(path, std::ios::binary);
    if (!f) return {};
    std::ostringstream o;
    o << f.rdbuf();
    return o.str();
}

}  // namespace

int main(int argc, char** argv) {
    std::string topo_path;
    bool json_out = false;
    int layers = 0, experts = 0, top_k = 0;
    uint64_t expert_bytes = 0, dense_mib = 0, kv_per_layer_mib = 0, budget_mib = 0, host_ram_mib = 0;
    uint64_t window_rows = 8, hidden = 2560;
    bool have_budget = false, have_expert_budget = false, have_share = false, have_ram = false;
    std::vector<uint64_t> expert_budget_mib;
    std::vector<double> shares;
    double mem_eff = 0.7;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](const char* what) -> const char* {
            if (i + 1 >= argc) { std::fprintf(stderr, "strata-place: %s needs a value\n", what); std::exit(2); }
            return argv[++i];
        };
        if (a == "--help" || a == "-h") { usage(); return 0; }
        else if (a == "--json") json_out = true;
        else if (a == "--topology") topo_path = next("--topology");
        else if (a == "--layers") layers = std::atoi(next("--layers"));
        else if (a == "--experts") experts = std::atoi(next("--experts"));
        else if (a == "--top-k") top_k = std::atoi(next("--top-k"));
        else if (a == "--expert-mib") expert_bytes = std::strtoull(next("--expert-mib"), nullptr, 10) * kMiB;
        else if (a == "--dense-mib") dense_mib = std::strtoull(next("--dense-mib"), nullptr, 10);
        else if (a == "--kv-per-layer-mib") kv_per_layer_mib = std::strtoull(next("--kv-per-layer-mib"), nullptr, 10);
        else if (a == "--budget-mib") { budget_mib = std::strtoull(next("--budget-mib"), nullptr, 10); have_budget = true; }
        else if (a == "--expert-budget-mib") { if (!parse_u64_list(next("--expert-budget-mib"), expert_budget_mib)) { std::fprintf(stderr, "strata-place: bad --expert-budget-mib\n"); return 2; } have_expert_budget = true; }
        else if (a == "--window-rows") window_rows = std::strtoull(next("--window-rows"), nullptr, 10);
        else if (a == "--hidden") hidden = std::strtoull(next("--hidden"), nullptr, 10);
        else if (a == "--host-ram-mib") { host_ram_mib = std::strtoull(next("--host-ram-mib"), nullptr, 10); have_ram = true; }
        else if (a == "--share") { if (!parse_double_list(next("--share"), shares)) { std::fprintf(stderr, "strata-place: bad --share\n"); return 2; } have_share = true; }
        else if (a == "--mem-eff") { if (!parse_double(next("--mem-eff"), mem_eff)) { std::fprintf(stderr, "strata-place: bad --mem-eff\n"); return 2; } }
        else { std::fprintf(stderr, "strata-place: unknown argument %s\n", a.c_str()); usage(); return 2; }
    }
    if (topo_path.empty() || layers <= 0 || experts <= 0 || top_k <= 0 || expert_bytes == 0) {
        std::fprintf(stderr, "strata-place: --topology, --layers, --experts, --top-k and --expert-mib are required\n");
        usage();
        return 2;
    }
    const std::string text = read_file(topo_path);
    if (text.empty()) { std::fprintf(stderr, "strata-place: cannot read %s\n", topo_path.c_str()); return 4; }
    DeviceSet dset;
    std::string err;
    if (!DeviceSet::from_json(text, dset, err)) { std::fprintf(stderr, "strata-place: %s\n", err.c_str()); return 4; }
    if (dset.size() == 0) { std::fprintf(stderr, "strata-place: the topology lists no devices\n"); return 3; }

    ExpertGeom geom;
    geom.n_layers = layers;
    geom.n_experts = experts;
    geom.top_k = top_k;
    geom.layer_blob_bytes = {expert_bytes};
    if (!geom.valid(err)) { std::fprintf(stderr, "strata-place: %s\n", err.c_str()); return 2; }

    // usable VRAM per card: --budget-mib for all, else each card's vram_free at probe time
    std::vector<uint64_t> usable(dset.size());
    for (size_t d = 0; d < dset.size(); ++d) usable[d] = have_budget ? budget_mib * kMiB : dset.dev(d).vram_free;

    const uint64_t dense_total = dense_mib * kMiB;
    const uint64_t kv_layer = kv_per_layer_mib * kMiB;

    // ---- layer split: every card that has any usable VRAM takes a stage; budget is total room for weights + KV + expert cache
    LayerCosts lc;
    lc.geom = geom;
    lc.hot = synthetic_ranking(geom, 1);
    const uint64_t dense_layer = dense_total / (uint64_t) layers;
    lc.weight_bytes.assign(1, dense_layer);
    lc.budget_bytes = usable;
    const LayerSplit ls = plan_layers(lc, dset, kv_layer);

    // ---- expert placement: expert budget = usable - dense - all KV on the card, unless given
    PlanInput in;
    in.geom = geom;
    in.hot = synthetic_ranking(geom, 1);
    in.devices = dset;
    in.budget_bytes.assign(dset.size(), 0);
    for (size_t d = 0; d < dset.size(); ++d) {
        if (have_expert_budget && d < expert_budget_mib.size()) {
            in.budget_bytes[d] = expert_budget_mib[d] * kMiB;
        } else {
            const uint64_t taken = dense_total + kv_layer * (uint64_t) layers;
            in.budget_bytes[d] = usable[d] > taken ? usable[d] - taken : 0;
        }
    }
    in.host_ram_budget = have_ram ? host_ram_mib * kMiB : ~0ull;
    in.wl.window_rows = (int) window_rows;
    in.wl.hidden = hidden;
    in.wl.dense_bytes = dense_total;
    in.wl.mem_eff = mem_eff;
    if (have_share) in.opt.fixed_shares = shares;
    const Placement pl = plan_experts(in);

    if (json_out) {
        std::printf("{\n  \"schema_version\": 1,\n  \"estimate\": true,\n  \"devices\": %zu,\n  \"layer_split\": {\"ok\": %s, \"why\": %s, \"est_window_ms\": ",
                    dset.size(), ls.ok ? "true" : "false", jstr(ls.why).c_str());
        if (ls.ok) {
            std::printf("%.3f, \"stages\": [", ls.est_window_ms);
            for (size_t s = 0; s < ls.first_layer.size(); ++s) {
                const int end = s + 1 < ls.first_layer.size() ? ls.first_layer[s + 1] : layers;
                std::printf("%s{\"first_layer\": %d, \"last_layer\": %d, \"device\": %d, \"stage_ms\": %.3f, \"held_mass\": %.4f}",
                            s ? ", " : "", ls.first_layer[s], end - 1, ls.device[s], ls.stage_ms[s], ls.held_mass[s]);
            }
            std::printf("]");
        } else {
            std::printf("null");
        }
        std::printf("},\n  \"expert_placement\": {\"ok\": %s, \"why\": %s, \"est_window_ms\": %.3f, \"est_primary_only_ms\": %.3f, \"gpu_mass\": %.4f, "
                    "\"ram_bytes\": %llu, \"ssd_bytes\": %llu, \"notes\": [",
                    pl.ok ? "true" : "false", jstr(pl.why).c_str(), pl.est_window_ms, pl.est_window_ms_primary_only, pl.gpu_mass,
                    (unsigned long long) pl.ram_bytes, (unsigned long long) pl.ssd_bytes);
        for (size_t k = 0; k < pl.notes.size(); ++k) std::printf("%s%s", k ? ", " : "", jstr(pl.notes[k]).c_str());
        std::printf("], \"loads\": [");
        for (size_t k = 0; k < pl.loads.size(); ++k) {
            const DeviceLoad& d = pl.loads[k];
            std::printf("%s{\"device\": %d, \"bytes\": %llu, \"pairs\": %llu, \"mass\": %.4f, \"read_ms\": %.3f, \"xfer_ms\": %.3f, \"wait_ms\": %.3f}",
                        k ? ", " : "", d.device, (unsigned long long) d.bytes, (unsigned long long) d.pairs, d.mass, d.read_ms, d.xfer_ms, d.wait_ms);
        }
        std::printf("]}} \n");
        return 0;
    }

    std::printf("Topology: %zu device(s)\n", dset.size());
    for (size_t d = 0; d < dset.size(); ++d) {
        const DeviceInfo& x = dset.dev(d);
        std::printf("  [%zu] %s  %d SMs @ %.2f GHz  vram free %.2f GiB  mem %.0f GB/s  host H2D %.1f GB/s%s\n", d, x.name.c_str(), x.sms, x.clock_ghz,
                    (double) x.vram_free / (double) kGiB, x.mem_bw_gbps, x.h2d_gbps, (int) d == dset.primary() ? "  <- primary" : "");
    }
    std::printf("\nLayer split (estimate): %s\n", ls.why.c_str());
    if (ls.ok) {
        std::printf("  candidate --layer-split %s\n", [&]() {
            std::string ks;
            for (size_t s = 0; s + 1 < ls.first_layer.size(); ++s) ks += (s ? "," : "") + std::to_string(ls.first_layer[s + 1]);
            return ks.empty() ? std::string("(single stage)") : ks;
        }().c_str());
    }
    std::printf("\nExpert placement (estimate, synthetic Zipf ranking): %s\n", pl.why.c_str());
    if (pl.ok) {
        std::printf("  predicted %.2f ms per window; primary card alone %.2f ms (extra cards %s)\n", pl.est_window_ms, pl.est_window_ms_primary_only,
                    pl.est_window_ms < pl.est_window_ms_primary_only * 0.99 ? "pay" : "do not pay");
        for (const DeviceLoad& d : pl.loads)
            std::printf("  device %d: %.2f GiB of experts (%.0f%% of routed picks), read %.2f ms, transfer %.2f ms\n", d.device, (double) d.bytes / (double) kGiB,
                        100.0 * d.mass, d.read_ms, d.xfer_ms);
        for (const std::string& n : pl.notes) std::printf("  note: %s\n", n.c_str());
    }
    return 0;
}
