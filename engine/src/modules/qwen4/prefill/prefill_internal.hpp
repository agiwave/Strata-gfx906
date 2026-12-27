// src/prefill/prefill_internal.hpp - prefill.cpp 拆分出的共享宿主 helper / 类型声明（内部头）。
#pragma once
#include "strata/graph/graph.hpp"
#include "strata/model/model.hpp"
#include "strata/platform/runtime.hpp"
#include "strata/ace/kernel_refs.hpp"
#include "strata/quant/host_blocks.hpp"
#include "../prefill/terminal.hpp"
#include "strata/core/dispatch_stats.hpp"
#include <fstream>
// src/prefill/prefill.cpp - see include/strata/prefill/prefill.hpp.
#include "strata/kernels/fused_gr.hpp"
#include "prefill.hpp"
#include "pp_pool_tracker.hpp"
#include "residency.hpp"
#include "strata/execution/runtime_policy.hpp"
#include "strata/core/tap_plan.hpp"
#include "strata/core/env_flag.hpp"
#include "../shared_kv_pool.hpp"
#include "../rules/lm_stage_plan.hpp"
#include "lm_walk_rule.hpp"
#include "copy_events.hpp"
#include "timer_marks.hpp"
#include "strata/prefill/mmq_ids_margin.hpp"
#include "strata/core/run_manifest.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/prefill/pf_fused_override.hpp"
#include "staged_group_rule.hpp"
#include "staged_fo_rule.hpp"
#include "ple_batch_cap.hpp"
#include "plain_floor_rule.hpp"
#include "share_own_rule.hpp"
#include "fp16_rows_rule.hpp"
#include "dense_mmq_notice.hpp"
#include "own_only_line.hpp"
#include "own_only_switches.hpp"
#include "stream_floor_rule.hpp"
#include "switch_point_rule.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/core/r9700_q4_pf.hpp"
#include "strata/core/per_device_scratch.hpp"
#include "strata/core/kqp_amd.hpp"
#include "strata/core/kqp_switches.hpp"
#include "strata/kernels/tilecert_qsa_contract.hpp"
#include "strata/quant/types.hpp"
#include "fewrows.hpp"
#include "gp100_prompt_default.hpp"
#include "suffix_batch.hpp"
#include "strata/core/dispatch_stats.hpp"
#include "strata/kernels/dflash2.hpp"
#include "warm_policy.hpp"
#include "share_rules.hpp"
#include "strata/core/arch_defaults.hpp"
#include "strata/core/gfx11_extra.hpp"
#include "../rules/kfd_quiet.hpp"   // LOAD: the first prompt's buffers at init (integrated gfx11, Linux HIP)
#include "strata/core/rdna23_opt.hpp"
#include "../rules/pf_alias.hpp"
#include <atomic>
#if defined(__cpp_lib_atomic_wait)
#define STRATA_ATOMIC_WAIT 1   // #1488: std::atomic::wait / notify_all are a GCC 11 library feature; GCC 10 spins instead
#endif
#include "per_device_cache.hpp"
#include "mmq_resident_sort.hpp"
#include "wmma_gemm.h"
#include "strata/core/kv_host_dma.hpp"
#include "../mtp.hpp"
#include "../rules/pinned_ring.hpp"
#include "strata/core/progress.hpp"
#include "strata/core/on_device.hpp"
#include "../rules/stream_watch.hpp"
#include "strata/platform/aux_cpus.hpp"

#include "strata/core/layout.hpp"
#include "strata/host/expert.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/host/native_expert.hpp"
#include "strata/host/pool.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/ple.hpp"
#include "strata/kernels/native_ple_postops.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/host/expert_layout.hpp"
#include "strata/host/hadamard.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/cvec.hpp"
#include "strata/kernels/loop_adapter.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "../layer.hpp"
#include "strata/core/native_dense.hpp"
#include "strata/core/native_head.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_pattn.hpp"
#include "strata/kernels/qsa_prompt_attn.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "../rules/shared_idx_pool_contract.hpp"
#include "strata/kernels/e12_decode_contract.hpp"
#include "strata/kernels/qsa_two_pass.hpp"
#include "strata/kernels/qsa_two_pass_status.hpp"
#include "strata/prefill/gemm.hpp"
#include "strata/prefill/moe_fused.hpp"
#include "moe_ws.hpp"
#include "strata/prefill/moe_fused_iq.hpp"
#include "strata/prefill/moe_mmq.hpp"
#include "strata/kernels/i8_expert_rule.hpp"
#include "i8_group.hpp"
#include "strata/prefill/moe_fp4_tc.hpp"
#include "strata/prefill/moe_fp8_mxf_tc.hpp"
#include "routed_stream.hpp"
#include "../../mixture_of_experts/peer_expert_tier.hpp"
#include "strata/core/expert_nibble.hpp"
#include "strata/core/sm120_series.hpp"

namespace strata::kernels {   // the P100 class rule's entry point (iq_kernels.cu; Metal: stubs_i8.cpp); declared here so that no kernel object's header changes
bool native_expert_i8_floor_gated() noexcept;   // true: the unset int8 default gives way to the FP16 path from stream_all_min() tokens up (Tesla P100, build without MMQ)
}  // namespace strata::kernels
#include "strata/core/defaults_026.hpp"
#include "strata/prefill/kernels.hpp"
#include "../../gated_deltanet/block.hpp"
#include "strata/compute/op_binding.hpp"
#include "../../hyper_connection/block.hpp"
#include "../../mixture_of_experts/block.hpp"
#include "../../mixture_of_experts/experts.hpp"
using strata::mixture_of_experts::MoeCombineArgs;
using strata::mixture_of_experts::moe_combine_batch;
using strata::mixture_of_experts::MoeSharedInitArgs;
using strata::mixture_of_experts::moe_shared_init_batch;
#include "../../per_layer_embedding/block.hpp"
#include "../../shared_expert/block.hpp"
#include "../../sparse_attention/block.hpp"
#include "../../gemm/projection.hpp"
#include "kva.hpp"   // STRATA_KVA: the optional approximate-prefill plan (research, off by default)
#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <deque>
#include <map>
#include <string>
#include <atomic>
#include <condition_variable>
#include <cstring>
#include <future>
#include <memory>
#include <optional>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

// P4-SPLIT: built with Strata's own prompt kernels and without llama.cpp's MMQ (-DSTRATA_MMQ=OFF, or HIP without STRATA_PREFILL_MMQ)
#define STRATA_PF_OWN_ONLY 1

namespace strata::prefill {
namespace prefill_detail {
// STRATA_PLE_BATCH for the prompt path: the user's variable wins; unset, it is on except for an engine built with CUDA 12.8 on a compute capability 12.0 card
// (sm120_series.hpp ple_batch_default), which says so once.
inline bool ple_batch_enabled() {
    constexpr int kRt = 0;
    constexpr bool kHip = true;
    static const char* env = std::getenv("STRATA_PLE_BATCH");
    int dev = 0, major = 0, minor = 0;
    if (env == nullptr && !kHip) {
        if (strata::rt::get_device(&dev) == strata::rt::Ok) {
            strata::rt::device_get_attribute(&major, strata::rt::DeviceAttr::ComputeMajor, dev);
            strata::rt::device_get_attribute(&minor, strata::rt::DeviceAttr::ComputeMinor, dev);
        }
        (void) strata::rt::last_error();
    }
    const bool on = strata::ple_batch_resolve(env, kRt, kHip, major, minor);
    static std::atomic<bool> said{false};
    if (!on && env == nullptr && !said.exchange(true))
        std::fprintf(stderr, "strata prefill: the batched PLE post-ops are off by default here: this engine was built with CUDA 12.8, whose build faults in the prompt path on a "
                             "compute capability 12.0 card (issues #220, #224). Use an engine built with CUDA 13.0 or newer; STRATA_PLE_BATCH=1 turns it on anyway.\n");
    return on;
}
// Such an engine takes Strata's fused kernels wherever they exist for the card and the layer's formats, so the opt-in switches of those
// kernels are on by default here (a switch the user set, either value, is kept); every other layer takes the FP16 path.  Set before main(),
// so the first reader of each (the engine's start-up rules, the kernels' own static reads) sees it.  Listed once in the prompt path's line.
// (the list lives in own_only_switches.hpp: the start-up rules of generate.cpp ask it which names the build set and which the user did)
inline std::vector<std::string>& own_only_switches() { return strata::prefill::own_only_recorded(); }
inline const bool g_own_only_defaults = [] {
    strata::prefill::own_only_build_flag() = true;      // (the engine's start-up rules ask own_only_build(): a build without MMQ has no MMQ kernels to go back to)
    strata::kernels::native_expert_i8_set_mmq_free();   // the int8 expert kernels are the default prompt-expert kernels here (i8_expert_rule.hpp, i8_switch_effective)
    // (gfx12 only: every one of these is read behind the device's own gfx12 check, moe_fused_iq.cu q8d_hip_requested .. q6k_hip_requested, so a gfx11
    // card keeps the rules it has: its layers of those formats take the FP16 path here as before)
    constexpr bool kHipList = true;   // (include/strata/prefill/own_only_switches.hpp)
    // a name that is already in the environment is the user's and is not recorded (the engine's rules read the record: own_only_user_named)
    strata::prefill::own_only_apply_defaults(
        kHipList, [](const char* k) { return std::getenv(k); },
        [](const char* k) {
            setenv(k, "1", 0);
        },
        own_only_switches());
    return true;
}();
// own_only_line.hpp peer_keeps_mmq: this engine has no MMQ, so --peer-device's prompt share is always declined (set_peer) and the walk keeps its own kernels.
// Here and not in the header: STRATA_PF_OWN_ONLY is defined above, after the header was included.
constexpr bool kPfOwnOnlyBuild = true;
// STRATA_PLE_COMPACT=1 (opt-in): the prompt chunk's PLE rows go up raw and are dequantized on the device (IQ4_NL tables
// held in memory); the same floats as the host dequant, 7x fewer bytes over PCIe
inline bool ple_compact_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_PLE_COMPACT");
        if (v != nullptr && v[0] != '\0') return v[0] == '1';
        return strata::core::r9700_pf_active() && strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_PLE_COMPACT", true);
    }();
    return on;
}
// STRATA_PLE_COPY_STREAM=1 (opt-in, with PLE_COMPACT): the raw rows go up on a stream of their own instead of the compute
// stream, which otherwise idles for the DMA (4.7 MB a 3K chunk = 2.9 ms on a Gen2 x4 link); the same bytes and kernels
inline bool ple_copy_stream_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_PLE_COPY_STREAM");
        if (v != nullptr && v[0] != '\0') return v[0] == '1';
        return strata::core::r9700_pf_active() && strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_PLE_COMPACT", true);
    }();
    return on;
}
}  // namespace prefill_detail
using namespace prefill_detail;
namespace ws {
inline int mode() { return 0; }
inline bool supported(int, int) { return false; }
inline bool faster(int, double) { return false; }
inline size_t chunks(const int32_t*, size_t, const int32_t*, const int32_t*, Chunk*) { return 0; }
inline bool gate_up(const Layer&, void*) { return false; }
inline void down(const Layer&, void*) {}
}  // namespace strata::prefill::ws

using strata::gemm::bf16_proj;
using strata::gated_deltanet::GdnMixerArgs;
using strata::gated_deltanet::gdn_prefill_mixer;
using strata::hyper_connection::HcReadArgs;
using strata::hyper_connection::hc_prefill_read;
using strata::mixture_of_experts::MoeRouterArgs;
using strata::mixture_of_experts::moe_router_prefill;
using strata::gemm::native_proj;
using strata::shared_expert_module::SharedExpertArgs;
using strata::shared_expert_module::shared_expert_prefill;
using strata::shared_expert_module::SharedExpertGateArgs;
using strata::shared_expert_module::shared_expert_gate_prefill;
using strata::sparse_attention::pools_of;
using strata::sparse_attention::QsaMixerArgs;
using strata::sparse_attention::qsa_prefill_mixer;
using strata::sparse_attention::qsa_fuse_gate;
using strata::sparse_attention::qsa_fuse_nr;
namespace prefill_detail {

inline bool tilecert_qsa_on() {
    return false;
}

// Only CUDA builds can select the Blackwell MXFP8 expert path.
inline bool fp8_mxf_prefill_wanted(int gu, int down) {
    return fp8_mxf_tc::wanted(gu, down);
}

using Clock = std::chrono::steady_clock;
constexpr float EPS = 1e-6f;
// the shape the engine is compiled for (include/strata/core/geometry.hpp; -DSTRATA_GEOMETRY picks it)
constexpr int64_t N = strata::core::kCompiledGeometry.n_embd, HC = strata::core::kCompiledGeometry.hc, D = N * HC, LR = strata::core::kCompiledGeometry.hc_lr, K = strata::core::kCompiledGeometry.n_expert_used, NE = strata::core::kCompiledGeometry.n_expert;
constexpr int64_t C = strata::core::kCompiledGeometry.ssm_conv_channels, ZV = strata::core::kCompiledGeometry.ssm_value_dim, HV = strata::core::kCompiledGeometry.ssm_v_heads;
// widths the buffers and kernel arguments below are written in (int, as the literals they replace were)
constexpr int kEmbd = (int) strata::core::kCompiledGeometry.n_embd, kFF = (int) strata::core::kCompiledGeometry.n_ff, kFF2 = 2 * kFF;
constexpr int kNHead = (int) strata::core::kCompiledGeometry.n_head, kNKv = (int) strata::core::kCompiledGeometry.n_head_kv, kHeadDim = (int) strata::core::kCompiledGeometry.head_dim;
constexpr int kQW = kNHead * kHeadDim, kQFull = 2 * kQW, kKvW = kNKv * kHeadDim;
static_assert(kQW == strata::core::kCompiledGeometry.ssm_value_dim, "prefill: the attention width (heads x head_dim) and the GDN value width share the m.q / m.attn / m.attn_h buffers, so they must be equal");
constexpr int kIdxQHeads = (int) strata::core::kCompiledGeometry.idx_q_heads, kIdxK = (int) strata::core::kCompiledGeometry.idx_key_dim, kIdxQW = kIdxQHeads * kIdxK;
// plan v0.3 P6: staging holds the largest blob of the pack (a native pack's blobs differ per layer)
inline int64_t MAXBLOB() { return (int64_t) strata::kernels::cpu::expert_layout().max_blob; }
constexpr int STAGE = 8;           // host->device expert staging ring (chunks below stream_all_min())
// The staged walk's ring when its MMQ groups take the staged experts too: two groups, so a slot is refilled only after
// the group that read it was gathered (the walk stages at most STAGE_GRP - MMQ_GROUP - 1 entries ahead)
constexpr int STAGE_GRP = 32;
// STRATA_PREFILL_STAGE_GRP=N (opt-in, 32..480): the staged walk's grouped ring in slots (unset: STAGE_GRP).  Its look-ahead
// and its pending cap follow it (N - MMQ_GROUP - 1 and N - MMQ_GROUP, the formulas used with STAGE_GRP).  With 32 slots a
// new copy into a slot waits for the release of the group two groups back, so copies and compute barely overlap.  The
// extra slots are borrowed from the expert cache for the prompt like the rest of the ring (one MAXBLOB each).  At most
// 480: the slot arrays (`copied`, `used`) exist for i < ring_cap(), which is 512 or more.
inline int stage_grp() {
    static const int v = [] {
        const char* e = std::getenv("STRATA_PREFILL_STAGE_GRP");
        return e ? std::clamp(std::atoi(e), STAGE_GRP, 480) : STAGE_GRP;
    }();
    return v;
}
constexpr int kSplitHelpRing = 48;  // layer split help: the helper stage's ring slots it streams through (at most)
// The staged walk's batched group entry (fz_staged below): on by default in a CUDA build, opt-in (STRATA_PF_FUSED=1) in a HIP build (owner 2026-11-12, "8 yes for
// nvidia"; staged_group_rule.hpp).  The card's own fused rule (fused::native_supported) still has to take the layer's formats.
inline bool staged_group_entry_on() {
    static const bool on = [] {
        constexpr bool hip = true;
        return strata::prefill::staged_group_entry_default(hip, std::getenv("STRATA_PF_FUSED"));
    }();
    return on;
}
// STRATA_PREFILL_GROUP_GATHER (unset or not 0): the staged walk's resident groups (read again here for P4-SMALL's fused groups, which
// need that staging: the same variable, the same answer)
inline bool staged_group_gather() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_PREFILL_GROUP_GATHER");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
}
// STRATA_PREFILL_STREAM_AHEAD=0 keeps the previous routed-only upload schedule (A/B).
inline bool stream_ahead_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_PREFILL_STREAM_AHEAD");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
}
// Step 3: from this chunk size on, every non-resident expert of every layer streams in a fixed order through a
// ring_slots()-slot ring (nearly all 512 are routed at such a chunk), so the copy engine keeps working through the
// attention halves instead of waiting for each layer's routing.
// #828: STRATA_TEST_PAGEABLE=1 makes every pinned host allocation with a pageable fallback in Prefill::init fail, so the
// fallbacks (what an LXC container's memlock limit forces) run on a PC that can pin - for ASan / MALLOC_CHECK_=3 runs.
inline bool force_pageable() {
    static const bool v = [] { const char* e = std::getenv("STRATA_TEST_PAGEABLE"); return e != nullptr && e[0] == '1'; }();
    return v;
}
inline bool cpu_governor_on() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_CPU_GOVERNOR");
        return e != nullptr && e[0] != '\0' && std::strcmp(e, "0") != 0;
    }();
    return on;
}
// #1057: the Stager threads wait by sleeping (atomic wait, blocking-sync events) instead of a yield spin.  On Linux the
// spinners starved a pinned host thread (DGX Spark IQ3_S 8K prompt 91 -> 1,222 tok/s with sleeping waits); on Windows
// the 5070 read an 8K Q2_0 prompt 1.2% slower with them (1,469.5 -> 1,452 tok/s, 10 pairs), so they stay spinning
// there unless STRATA_CPU_GOVERNOR=1 is set.  Same output either way.  STRATA_STAGER_SLEEP=1/0 forces either.
inline bool stager_sleep() {
    static const bool v = [] {
        const char* e = std::getenv("STRATA_STAGER_SLEEP");
        if (e != nullptr && e[0] != '\0') return e[0] != '0';
        if (cpu_governor_on()) return true;
        return true;
    }();
    return v;
}
constexpr int RING_MAX = 1024;          // the arrays; the ring itself is ring_slots(), at most ring_cap()
// The chunk size from which every expert streams: 1024 since 0.1.30 (was 2048).  Measured on the 5070, Q2_0 / IQ2_XS,
// fixed cache: 1,500-token prompts 621 -> 785 / 612 -> 735 tok/s, 2,000 727 -> 934 / 712 -> 892, 4,000 (its last
// chunk) 779 -> 912 / 766 -> 844, the same output.  Below ~1,000 tokens the output changed on Q2_0 (a smaller chunk
// takes other kernels), so 1024 is the floor.  STRATA_PREFILL_STREAM_MIN overrides (A/B).  With the CPU share armed
// (Prefill::arm_cpu_share) it is the share's own limit instead: the share applies to staged chunks only.
constexpr int64_t kStreamAllMinDefault = 1024;   // the default above (and the CPU share's default limit)
inline int64_t g_stream_min_share = 0;
// A layer set in which EVERY layer has no MMQ tile for its formats and the fused kernels take it (UD-Q4_K_XL's Q4_K / Q5_K gate/up with a Q5_1 / Q8_0 down: STRATA_MMQ_KQ is
// opt-in, so mmq::fits is false; the same test mmq_plan() makes, p.fo).  Its chunks below the floor take the staged walk, which has no fused entry for such a layer
// (fz_staged needs use_mmq, or the staged entry for fused-only layers: STRATA_PF_STAGED_FO, on by default on the class below) and without it runs every routed expert on the dequantize-to-FP16 path: about 1.6 s a prompt whatever its length (stream_floor_rule.hpp).
inline bool layers_all_fused_only() {
    const auto& lay = strata::kernels::cpu::expert_layout();
    if (!lay.native || lay.fmt.empty()) return false;
    if (const char* e = std::getenv("STRATA_PREFILL_MMQ"); e != nullptr && std::atoi(e) == 0) return false;   // mmq_plan(): no plan, no fused-only layers
    if (!fused::built()) return false;
    for (const auto& f : lay.fmt) {
        if (mmq::fits(f.gu_type, kFF2) && mmq::fits(f.d_type, N)) return false;   // a layer on MMQ
        if (!fused::native_supported(f.gu_type, f.d_type)) return false;           // a layer on the FP16 path at every size
    }
    return true;
}
// The device class the lower floor was measured on: Windows, one visible card, gfx1151 (Strix Halo).  Not cached before a card answers.
inline bool stream_floor_class_measured() {
    return false;
}
// The staged walk's group entry (fz_staged) also takes a layer with no MMQ tile that the fused kernels cover (mmq_plan().fo), routed experts only, so a prompt chunk below the long-prompt
// floor does not run each routed expert on the dequantize + FP16 GEMM path (staged_fo_rule.hpp).  STRATA_PF_STAGED_FO=1 asks for it on any card (research), 0 turns it off; unset: in a build without MMQ on every class for the layers the fused kernels cover; in a build with MMQ on where it was
// measured (Windows gfx1151 with a layer set that is fused-only on every layer, and the entry's own prerequisites: the staged walk's resident-group gather and its group entry).  Decided once when
// the expert layout is known (a call before that answers from the variable alone and is not cached).
inline bool staged_fo_on() {
    static std::atomic<int> cached{-1};
    const int c = cached.load(std::memory_order_acquire);
    if (c >= 0) return c == 1;
    const char* env = std::getenv("STRATA_PF_STAGED_FO");
    const auto& lay = strata::kernels::cpu::expert_layout();
    if (!lay.native || lay.fmt.empty()) return strata::prefill::staged_fo_switch(env);
    const bool cls = stream_floor_class_measured();
    constexpr bool own_only = true;    // a build without MMQ: the fused staged entry on every class, for every layer the fused kernels cover (staged_fo_rule.hpp)
    const bool v = strata::prefill::staged_fo_decide(env, strata::prefill::staged_fo_class_default(own_only, cls && layers_all_fused_only(), staged_group_gather() && staged_group_entry_on()));
    cached.store(v ? 1 : 0, std::memory_order_release);
    return v;
}
// A layer on which the CPU share took experts (rows_cpu > 0) in a build without MMQ keeps the staged fused entry and the int8 kernels for the GPU's own experts: their rows, bounds and scratch come
// from `order` / `off`, the CPU's rows are the last block of Dm and the GPU never writes them (share_own_rule.hpp).  A build with MMQ keeps the old rule (MMQ's groups take the layer).
// STRATA_PF_SHARE_OWN=0 is the old rule everywhere, =1 the new one in a build with MMQ too (research).
inline bool share_keeps_own_kernels(int64_t rows_cpu) {
    static const char* const env = std::getenv("STRATA_PF_SHARE_OWN");
    constexpr bool own_only = true;
    return strata::prefill::share_layer_keeps_own_kernels(own_only, env, rows_cpu);
}
// STRATA_SWITCH_POINT (CUDA builds only): the floor of a card that streams part of the experts comes from switch_point_rule.hpp's cost estimate.  ON BY DEFAULT for the class
// in_default_class() names (NVIDIA discrete card on PCIe, one GPU, link probe ran, compute capability 8.6); STRATA_SWITCH_POINT=0 is the way back, =1 asks for it on any other CUDA card.
// The card's counts arrive from Prefill::set_card_expert_share (the cache's slots and layers x experts, known before the first lend); until then the default answers.
inline std::atomic<int64_t> g_sp_resident{-1}, g_sp_total{0};
inline double g_sp_blob_mb = 0.0, g_sp_link_gbps = 0.0;   // the cache's mean blob (MB) and the start-up probe (GB/s), from Prefill::set_card_expert_share
inline int g_sp_sm = 0;                                   // the card's multiprocessor count
inline int g_sp_pool_workers = 0;                         // the CPU pool's workers (BW-H: the link-aware share rule reads it)
inline int g_sp_cc_major = 0, g_sp_cc_minor = 0;          // the card's compute capability
inline bool g_sp_integrated = true;                       // not known as discrete until the card answered
// STRATA_SWITCH_POINT as set: -1 unset, 1 for "1", 0 for any other value (the way back)
inline int switch_point_env() {
    static const int e = [] {
        const char* v = std::getenv("STRATA_SWITCH_POINT");
        return v != nullptr && v[0] != '\0' ? strata::prefill::switch_point::env_state(v) : -1;
    }();
    return e;
}
// the card's counts have arrived (set_card_expert_share ran: a single card, no batch slots)
inline bool switch_point_known() { return g_sp_resident.load(std::memory_order_acquire) >= 0; }
inline bool switch_point_on() {
    return false;   // measured on CUDA only
}
// the card as the rule scales it; a field not set gives card_known() == false and the default floor
inline strata::prefill::switch_point::Card sp_card() {
    strata::prefill::switch_point::Card c;
    c.blob_mb = g_sp_blob_mb; c.link_gbps = g_sp_link_gbps; c.sm = g_sp_sm;
    return c;
}
// STRATA_PREFILL_CPU_SHARE_AUTO (BW-H): the link-aware limit and expert width of the default-armed share (share_rules.hpp link_rule).  Unset: on for the class measured (CUDA, discrete, one card,
// start-up link probe ran, compute capability 12.0); 1: on for any CUDA card; any other value (0): off, the share keeps its limit 3,072 and its 8-token experts.
inline int link_rule_env() {
    static const int env = [] { const char* v = std::getenv("STRATA_PREFILL_CPU_SHARE_AUTO"); return strata::prefill::share_rules::env_state(v); }();
    return env;
}
inline bool link_rule_on() {
    return false;
}
// A build without MMQ (STRATA_PF_OWN_ONLY) loading a pack that is not a native one (the AVX-512 Q2_0 pack) whose layers the plan marks fused (mmq_plan(): `!lay.native && fused::enabled()`).
// The staged fused entry (fz_staged) and the int8 kernels (i8_l) read the native layout only, so below the floor each routed expert of such a layer runs on the dequantize + FP16 path.
// False without a loaded layout (the caller does not cache then) and in a build with MMQ.
inline bool plain_pack_all_fused() {
    const auto& lay = strata::kernels::cpu::expert_layout();
    if (lay.native || lay.n_layers <= 0) return false;
    if (const char* e = std::getenv("STRATA_PREFILL_MMQ"); e != nullptr && std::atoi(e) == 0) return false;   // mmq_plan(): no plan, no fused layers
    return fused::built() && fused::enabled();
}
// A build without MMQ (STRATA_PF_OWN_ONLY) on a gfx12 card (R9700, RX 9070 / 9060) loading a native pack whose every layer is a trellis pair (Gyro-S TQK6 / TQK7 and the other trellis types) that the fused kernels
// take (layers_all_fused_only(): no layer on MMQ or on the FP16 path).  Below the floor the staged fused entry reads these layers about twice as slowly as MMQ did (R9700, Gyro-S, 128 to 1,000 tokens: 542 to 1,241 ms
// against 252 to 659 ms), the streamed walk is faster than MMQ at every size (167 to 415 ms).  False in a build with MMQ, on every other card, and without a loaded layout.
inline bool trellis_gfx12_all_fused() {
    return false;
}
// The same layer set on a CUDA card (a build without MMQ, STRATA_PF_OWN_ONLY, not HIP): a native pack whose every layer is a trellis pair (Gyro-S TQK6 / TQK7) that the fused kernels take (layers_all_fused_only()).
// No card query here: on CUDA fused::native_supported takes the trellis pair only where the kernels are set up (the sm_86 class, compute capability 8.0 / 8.6 / 8.9, with 80 or more SMs by default; any
// sm_80+ card with STRATA_PF_FUSED_TQ=1; none with STRATA_PF_FUSED=0 or _TQ=0), so the floor is lowered exactly where those kernels run.  False in a build with MMQ, on HIP, and without a loaded layout.
inline bool trellis_cuda_all_fused() {
    const auto& lay = strata::kernels::cpu::expert_layout();
    if (!lay.native || lay.fmt.empty()) return false;
    for (const auto& f : lay.fmt)
        if (f.gu_type < (int) strata::quant::Type::TQ2_T || f.gu_type > (int) strata::quant::Type::TQP7) return false;   // not a trellis gate/up
    return layers_all_fused_only();
}
// The gfx12 set on Windows gfx1151 (one card, stream_floor_class_measured()): a build without MMQ (STRATA_PF_OWN_ONLY) loading a native pack whose every layer is a trellis pair that the fused kernels
// take (layers_all_fused_only()).  On gfx1151 the fused kernels take the trellis pair only where fused_tq_hip.hpp device_on says so (STRATA_PF_TQ_G1151), so with the switch off this is false.  Below the
// 1,024 floor the staged fused entry does not take Gyro-S's Hadamard-folded layers and every chunk ran on the FP16 path (256 tokens 1,914 ms against 726 ms in 0.2.13): the floor goes to 64
// (stream_floor_rule.hpp) and --short-read keeps 64 (staged_fo_rule.hpp).  False in a build with MMQ, on Linux, on every other card, and without a loaded layout.
inline bool trellis_g1151_all_fused() {
    return false;
}
// a layer of the loaded native pack is Hadamard-folded (its gate/up or its down): the staged fused entry (fz_staged) does not take such a layer
inline bool layers_any_folded() {
    const auto& lay = strata::kernels::cpu::expert_layout();
    if (!lay.native) return false;
    for (const auto& f : lay.fmt)
        if (f.had_gu || f.had_d) return true;
    return false;
}
// The two start-up lines of a build without MMQ that name the long-prompt floor ("prompt pieces of N tokens or more read on the fused kernels ..." when the pack's own floor is
// cached, and "prompt kernels: chunks of N tokens or more ..." when the plan is made) are printed once arm_cpu_share has run (own_only_line.hpp OwnOnlyLineDeferred), with
// the floor stream_all_min() returns then: both moments come before the CPU share is armed and before the card has answered, and printed there they named 64 while the engine
// ran at the share's 3,072 or the plain pack's 1,536.  own_only_line_flush() is defined after stream_all_min().
inline std::mutex g_own_line_mu;
inline strata::prefill::OwnOnlyLineDeferred g_own_line;
inline void own_only_line_flush();
// The floor without STRATA_PREFILL_STREAM_MIN and the CPU share: stream_floor_rule.hpp's answer, decided once when the expert layout is known (a call before that gets the default and is not cached).
inline int64_t default_stream_floor() {
    static std::atomic<int64_t> cached{-1};
    const int64_t c = cached.load(std::memory_order_acquire);
    if (c >= 0) return c;
    const auto& lay = strata::kernels::cpu::expert_layout();
    const bool plain = plain_pack_all_fused();   // a build without MMQ and a non-native pack on the fused kernels: no staged entry or int8 path exists for its layout (stream_floor_rule.hpp)
    if ((!lay.native || lay.fmt.empty()) && !plain) return strata::prefill::kStreamFloorDefault;
    const bool cls = !plain && stream_floor_class_measured();
    int64_t v = strata::prefill::stream_floor_default(cls, cls && layers_all_fused_only(), staged_fo_on(), plain, trellis_gfx12_all_fused(), trellis_cuda_all_fused(), !plain && trellis_g1151_all_fused());
    if (v == strata::prefill::kStreamFloorDefault && switch_point_on()) {
        const int64_t res = g_sp_resident.load(std::memory_order_acquire), tot = g_sp_total.load(std::memory_order_acquire);
        const auto card = sp_card();
        if (!strata::prefill::switch_point::card_known(card)) return v;   // the link or the card is not known: the default, not cached
        v = strata::prefill::switch_point::floor_for_card(res, tot, card);
        if (v != strata::prefill::kStreamFloorDefault)
            std::fprintf(stderr, "prefill: prompt chunks of %lld tokens or more stream every expert the card does not hold (%lld of %lld experts resident; %.2f MB experts, %.1f GB/s link, %d SMs); a shorter chunk stages only the routed ones. STRATA_SWITCH_POINT=0 keeps the fixed 1,024.\n",
                         (long long) v, (long long) res, (long long) tot, card.blob_mb, card.link_gbps, card.sm);
        cached.store(v, std::memory_order_release);
        return v;
    }
    cached.store(v, std::memory_order_release);
    if (v != strata::prefill::kStreamFloorDefault) {   // printed with the floor in force once the share is armed (own_only_line_flush)
        {
            std::lock_guard<std::mutex> lk(g_own_line_mu);
            g_own_line.want_pieces(plain);
        }
        own_only_line_flush();
    }
    return v;
}
// The plain pack in a build without MMQ on a DISCRETE CUDA card takes strata::prefill::kPlainDiscreteFloor, with or without the CPU share (plain_floor_rule.hpp: the share's limit would replace the
// floor although it takes nothing of that pack, and the plain pack's own 64 was measured on an integrated GPU).  The card must have answered (set_card_expert_share ran: one card, no batch slots) and
// the expert layout be loaded; before that the old rule answers and nothing is cached.  Integrated cards, HIP builds and a build with MMQ never take it.  STRATA_PF_PLAIN_FLOOR=0 is the way back.
inline bool plain_discrete_floor_now() {
    return false;
}
inline double cpu_share_explicit();
inline bool fused_ring();
inline int64_t stream_all_min() {
    static const int64_t env = [] { const char* e = std::getenv("STRATA_PREFILL_STREAM_MIN"); return e ? (int64_t) std::atoll(e) : (int64_t) -1; }();
    if (env >= 0) return env;
    if (strata::core::rdna23_active() && cpu_share_explicit() == -2.0 && fused_ring())
        return default_stream_floor();
    const bool discrete = plain_discrete_floor_now();
    // (default_stream_floor() prints its line once and caches: only asked when its answer can be the result, as before)
    // C1-21 (#7642, #8429, #8546): preserve #10198 default g_stream_min_share unless explicitly opted in
    // (STRATA_PREFILL_STREAM_MIN=N overrides unconditionally above; no unregistered env var added here).
    constexpr bool trellis_floor_opt_in = false;
    if (!discrete && g_stream_min_share > 0 && trellis_cuda_all_fused() && trellis_floor_opt_in) {
        const int64_t floor_tokens = strata::prefill::stream_floor_with_share(true, default_stream_floor(), g_stream_min_share, trellis_floor_opt_in);
        static std::atomic<int> said{0};
        if (said.exchange(1, std::memory_order_acq_rel) == 0)
            std::fprintf(stderr, "prefill: the CPU share's limit (%lld tokens) is not the stream floor on this layer set: below it the staged walk runs the dequantize + FP16 path, 2-3x slower. Every prompt from %lld tokens up takes the streamed walk (#7642, #8429).\n",
                         (long long) g_stream_min_share, (long long) floor_tokens);
        return floor_tokens;
    }
    return strata::prefill::floor_with_share(discrete, g_stream_min_share, discrete || g_stream_min_share <= 0 ? default_stream_floor() : 0);
}
inline void own_only_line_flush() {
    {
        std::lock_guard<std::mutex> lk(g_own_line_mu);
        if (!g_own_line.due() && !g_own_line.pieces_due()) return;
    }
    const int64_t floor_tokens = stream_all_min();   // outside the lock: a first call caches default_stream_floor(), which flushes itself (nothing is printed twice)
    std::lock_guard<std::mutex> lk(g_own_line_mu);
    if (g_own_line.pieces_due()) std::fprintf(stderr, "%s\n", g_own_line.take_pieces(floor_tokens).c_str());
    if (g_own_line.due()) std::fprintf(stderr, "%s\n", g_own_line.take(floor_tokens).c_str());
}
// STRATA_PREFILL_CPU_SHARE (opt-in; set_cpu_pool): a chunk below stream_all_min() hands the decode CPU pool - idle
// while a prompt is read - the non-resident experts few of its tokens route to, instead of streaming them over PCIe.
// `auto`: the share measured, each layer's CPU time per expert and the GPU's per streamed expert (CUDA events around
// its expert work, read after the next layer's routing sync - the host reaches the combine long before the GPU does)
// as running means, and the next layers hand the CPU g / (c + g) of them, where both sides end together - so a small
// CPU takes a small share - and only while the layers that share are measured cheaper than the ones that do not (the
// gate at cpu_maybe).  x: a fixed x.  Unset or 0: every expert on the GPU (the default).  RTX 5090 + 9950X3D,
// 600-token prompts: UD-Q4_K_XL 1,528-1,548 -> 1,296-1,369 ms (share 0.65), Q2_0 472-491 -> 445-448, IQ2_XS 507 -> 490
// (250 tokens 402 -> 368); IQ2_XS on 2 AVX2 workers 512 -> 487 (share 0.49).
// 0.1.41: ON BY DEFAULT where it was measured (CUDA builds, one GPU, no batch slots): STRATA_PREFILL_CPU_SHARE unset
// behaves as `auto` with STRATA_PREFILL_CPU_SHARE_MAX=1024 (chunks below 1024 tokens: -20..-35% at 512 and 1000 tokens
// on an RTX 3060, a Tesla P100 and an RTX 5070, 8/8 pairs each; mean KL against the share off about 0.004).
// STRATA_PREFILL_CPU_SHARE=0 turns it off: the output is then the 0.1.40.3 bytes.  g_share_default is set by
// Prefill::arm_cpu_share(.., true) from the paths that qualify; the layer split and batch slots stay off, and HIP except a single gfx12 card (AMD-Q, arm_cpu_share).
inline bool g_share_default = false;
// Prefill::fix_cpu_share (--draft-costs, repeatable output): a share learned once on this machine, used like a fixed
// STRATA_PREFILL_CPU_SHARE while the variable is unset and the default share is armed: no measured time then changes
// which experts the CPU takes (the balance's EMA and the per-layer gate are both skipped, as with the variable).
inline double g_share_fixed = -1.0;
inline double cpu_share_explicit() {   // -2: the variable is not set; -1: measured
    static const double v = [] {
        const char* e = std::getenv("STRATA_PREFILL_CPU_SHARE");
        if (e == nullptr) return -2.0;
        if (std::strcmp(e, "auto") == 0) return -1.0;
        return std::clamp(std::atof(e), 0.0, 1.0);
    }();
    return v;
}
inline double cpu_share_env() {   // -1: measured
    const double v = cpu_share_explicit();
    return v == -2.0 ? (g_share_default ? (g_share_fixed >= 0.0 ? g_share_fixed : -1.0) : 0.0) : v;
}
inline bool cpu_share_on() { return cpu_share_env() != 0.0; }
// STRATA_PF_PEER_CPU=1 (opt-in): the share also runs beside a peer GPU (--peer-device), which it otherwise leaves off.  It
// takes only experts that neither card computes, and its rows go before the peer's block, so the peer's stays the tail
// its combine reads from (back_at); the staged chunks then go up to cpu_share_max()'s 3072 tokens, not the default
// share's 1024.  Measured on an RTX 5060 Ti (PCIe 3.0 x8) + RTX 3060, IQ3_XXS, a 161-173K-token conversation, tool results
// read one after another: 117-132 tokens 1.80-1.92 -> 1.16 s, 325-335 2.12-2.89 -> 1.36-1.63 s, 524 3.33 -> 1.99 s,
// 1067 3.74 -> 2.64 s, 2012 4.33 -> 4.22 s, 3.2-3.5K unchanged (the whole chain 36.0 -> 29.7 s).
inline bool pf_peer_cpu() {
    static const bool on = [] { const char* e = std::getenv("STRATA_PF_PEER_CPU"); return e != nullptr && std::atoi(e) != 0; }();
    return on;
}
// STRATA_PREFILL_CPU_SHARE_NT (BW-3 / BW-4, opt-in): the most tokens of a chunk one expert may route and still be the CPU share's to take.  Default 0 = the pool's MAXT (8): only
// the experts a few tokens route to, as since 0.1.41.  N > 8: the CPU also takes experts of up to N tokens (cheapest first, as before); the pool runs such an expert as jobs of MAXT
// tokens that share its blob (the rows of each token are the same bits whatever the group: kq512 / kq256 / the per-token dot), and the rows come back to the GPU as before.  An expert's
// rows cost 10 KB each over the link, so an expert of ~300 tokens costs more to bring back than to stream (3 MB): N is clamped to 256.  The rows of one layer are capped (kShareRowsMax).
inline int g_share_nt_arch = 0;   // BW-H: the link rule's expert width (share_rules::link_rule), set by arm_cpu_share for the default-armed share
inline int cpu_share_nt() {
    static const bool explicit_nt = std::getenv("STRATA_PREFILL_CPU_SHARE_NT") != nullptr;
    static const int env_n = [] {
        const char* e = std::getenv("STRATA_PREFILL_CPU_SHARE_NT");
        return e ? std::atoi(e) : 0;
    }();
    const bool rdna23 = strata::core::rdna23_active();
    const int max_nt = rdna23 ? 384 : 256;
    int n = (!explicit_nt && g_share_nt_arch > 0 && g_share_default && cpu_share_explicit() == -2.0) ? g_share_nt_arch : env_n;
    if (!explicit_nt && rdna23 && n <= strata::kernels::cpu::MAXT) n = 384;
    return n <= strata::kernels::cpu::MAXT ? (int) strata::kernels::cpu::MAXT : std::min(n, max_nt);
}
constexpr int64_t kShareRowsMax = 16384;   // the CPU share's rows a layer may take (wide groups): 16384 x 2560 floats = 160 MiB of pinned rows
inline int64_t share_rows_max() {
    return strata::core::rdna23_active() ? int64_t(49152) : kShareRowsMax;
}
// STRATA_PREFILL_CPU_SHARE_MAX (default 3072, at least 1024): with the share on, chunks below it are staged after their
// routing - so they can hand the CPU its share - instead of streaming every expert the cards do not hold.  The share pays
// on chunks up to ~3K tokens, where few tokens route to many of the streamed experts; 1024 keeps the old limit.
inline int64_t g_share_limit_arch = 0;   // AMD-Q: the default limit of a gfx12 card (share_rules::gfx12_share_limit), set by arm_cpu_share
inline int64_t cpu_share_max() {
    static const int64_t v = [] {
        const char* e = std::getenv("STRATA_PREFILL_CPU_SHARE_MAX");
        return e ? std::max<int64_t>(kStreamAllMinDefault, (int64_t) std::atoll(e)) : (int64_t) 3072;
    }();
    static const bool explicit_max = std::getenv("STRATA_PREFILL_CPU_SHARE_MAX") != nullptr;
    // its measured range; STRATA_PF_PEER_CPU's is 3072 (see pf_peer_cpu)
    if (g_share_default && cpu_share_explicit() == -2.0 && !explicit_max && !pf_peer_cpu())   // the default-armed share: share_rules::default_share_limit (STRATA_PREFILL_CPU_SHARE_MAX=1024 restores the old 1,024)
        return g_share_limit_arch > 0 ? g_share_limit_arch : strata::prefill::share_rules::default_share_limit();
    return v;
}
// On a layer split every stage may have the pool (set_cpu_pool), and the stages read different chunks at the same time:
// one stage at a time takes it for a chunk, the other reads its chunk with the GPU alone.
inline std::atomic<bool> g_cpu_pool_busy{false};
// STRATA_PREFILL_CPU_SHARE_BATCH: a slot is decoding beside this read (Prefill::set_share_blocked): the pool is its windows'
inline std::atomic<bool> g_share_blocked{false};
inline double g_pinned_share = 1.0;
// The streamed ring: 384 slots when (nearly) every streamed expert is DMA'd from pinned RAM - measured on Q2_0,
// 8192-token chunks: 96 slots 1153 tok/s, 384 1294 (the next layer's experts arrive during its attention half) -
// and 96 when a large share goes through host copies (IQ3_S on 64 GB, a third unpinned: 96 slots 1216, 256 1070 -
// the host copies are the limit and the bigger ring only takes cache slots).  STRATA_PREFILL_RING overrides.
//
// Those are slots on the pack they were measured on, and a slot is one WHOLE expert blob - a Q2_0 blob is
// 1,382,400 B, so 384 slots is 506 MiB.  On a pack with bigger blobs the same slot count is a different amount of
// memory: 1,912 MiB on Q8_0 (5,222,400 B), which is more than half of an 8 GB card's expert cache and what held
// that card at a 1,024-token chunk when its own buffers would have fitted 6,144.  Measured on the 4-way rig, one
// env var and nothing else: chunk 1,024 -> 6,144, prefill 87 -> 402 tok/s.  So the budget is kept in BYTES and the
// slot count is derived from the pack (`ring_budget_slots`); Q2_0 still resolves to exactly 1024 (fused) and 384,
// so the pack all of this was tuned on does not move.
inline int g_ring_override = 0;   // #340: set by a layer split (Prefill::set_ring_override); 0 = the rule below
// #583 (0.1.39b): the auto chunk scan's byte-budget ring (Prefill::set_ring_budget), for requests whose chunk is above
// g_ring_small_max - the chunk 0.1.39's rule would have picked.  A prompt that fits that chunk keeps 0.1.39's ring:
// on one chunk the smaller ring only slowed it (RTX 5070, 4K prompts: Coder -15%, IQ3_S -5%, IQ3_XXS -2%).
inline int g_ring_budget = 0;
inline int64_t g_ring_small_max = 0;
// #136: the fused experts (STRATA_PF_FUSED=1) launch on a batch of a layer's streamed experts at once, so the ring
// should hold a whole layer's (~460 of 512 on Q2_0): with 384 slots a layer's last batch waits for slots its own
// first batch frees.  Measured on the 5070, Q2_0, the 4K / 32K code-agent prompts (one run each): fused at 384 slots
// +5% / +3% over MMQ, at 512 +19-22% / +11-12% (MMQ itself at 512: -2% / -1%).  P3: with the fused path's smaller
// buffers (moe_bufs) 1024 slots - two layers' experts - fit too; 2 pairs each, prompt tok/s at 512 / 1024 slots: 4K
// 1,512 / 1,605, 32K 2,485 / 2,660 (both chunk 8192), 128K with KV streaming 2,346 / 2,392 (the chunk falls from
// 8192 to 6144, but more experts stay resident).  A native pack likewise when the native kernels (moe_fused_iq.hpp)
// take any of its layers: IQ2_XS, 4K / 32K, their first version at 384 slots -3% / -6% against MMQ, at 512 +8% / 0%.
inline bool fused_ring_impl(bool allow_mxf) {
    if (const int ov = strata::prefill::pf_fused_override().load(std::memory_order_relaxed); ov == 0 || ov == strata::prefill::kPfFusedKernelsOnly)
        return false;   // the small-card prompt path decided on MMQ's layout
    if (strata::mixture_of_experts::peer_portable()) return false;   // multi-GPU: --peer-device keeps the MMQ path and its buffer sizes
    const strata::kernels::cpu::ExpertLayout& lay = strata::kernels::cpu::expert_layout();
    // the Q2_0 pack: fused::enabled().  A native pack: native_supported() alone - it implies enabled() wherever the Q2_0
    // kernels exist, and on gfx12 (the native kernels only) enabled() is false while the native layers do run fused.
    if (!lay.native) return fused::enabled();
    // EVERY layer: fused_layout() shrinks the MoE buffers to the fused path's needs, so a layer the native kernels do
    // not cover (Unsloth UD-IQ4_XS's Q8_0 down projections) would run MMQ in them at the full chunk and overflow them
    // (garbage, an illegal memory access or a hung prompt on gfx1151).  A pack with such a layer keeps MMQ's buffers;
    // its covered layers still take the fused kernels.
    // PER DEVICE: native_supported() asks the CURRENT device (the SM count and compute capability of moe_fused_iq.cu's
    // dev_info()), so on a layer split over unlike cards the answer differs by stage: an 84-SM 5080 takes the fused
    // kernels at 12.0, a 70-SM 5070 Ti beside it does not.  Cached as one global bool, the answer came from whichever
    // card happened to be current at the first call: on a split whose first stage was the 5080 the MoE buffers were
    // shrunk for every stage, and each 5070 Ti stage then failed every chunk >= stream_all_min() with "Prefill: the
    // fused layout's MoE buffers are too small for layer 25's expert path at a chunk of 8192 tokens" (measured
    // 2026-10-26, 2x 5080 + 2x 5070 Ti, --layer-split 12,25,37 - layer 25 opens the first 5070 Ti stage).  Atomic
    // because the batch-slot threads read this too; a lost race recomputes the same per-device answer.
    static std::atomic<int8_t> per_dev[2][32];   // indexed by MXFP8 eligibility and device
    int dev = 0;
    if (strata::rt::get_device(&dev) != strata::rt::Ok || dev < 0 || dev >= 32) { (void) strata::rt::last_error(); dev = 0; }
    const int8_t known = per_dev[allow_mxf][dev].load(std::memory_order_relaxed);
    if (known != 0) return known == 1;
    bool all = !lay.fmt.empty();
    for (const auto& f : lay.fmt)
        if (!fused::native_supported(f.gu_type, f.d_type) &&
            (!allow_mxf || f.had_gu || f.had_d || f.tail_off || !fp8_mxf_prefill_wanted(f.gu_type, f.d_type))) { all = false; break; }
    per_dev[allow_mxf][dev].store(all ? 1 : 2, std::memory_order_relaxed);
    return all;
}
// MXFP8 uses the fused buffer layout but does not require the deeper expert ring.
inline bool fused_ring() { return fused_ring_impl(true); }
inline bool fused_ring_deep() { return fused_ring_impl(false); }
// the largest ring: 512 slots; 1024 with the Q2_0 pack's fused experts (P3's smaller buffers, measured there) - the
// native packs' fused layers were measured at 512
inline int ring_cap() { return fused_ring_deep() && !strata::kernels::cpu::expert_layout().native ? RING_MAX : 512; }
// The ring's budget in bytes: the measured slot counts above, at the blob size they were measured with.  It is
// bytes and not slots because a slot is one whole blob and the blob is the pack's - see the note above.
inline constexpr uint64_t Q2_0_BLOB = 1382400ull;   // the blob of the pack the ring was tuned on
inline uint64_t ring_bytes() {
    const uint64_t slots = fused_ring_deep() ? 1024ull : 384ull;   // #136: a fused ring holds two layers' experts
    return (g_pinned_share >= 0.9 ? slots : slots / 4) * Q2_0_BLOB;
}
// ...and what that buys on THIS pack, never past ring_cap(): the slot count `init` lays out, and what the auto
// chunk scan treats as a full ring.  A pack whose blobs are larger than Q2_0's gets fewer slots for the same
// bytes, which is the point - the ring competes with the expert cache for the same VRAM.
// 0.1.39b: on by default (#583); STRATA_RING_BYTES=0 restores 0.1.39's ring, loan and auto chunk list.  It moves the
// prompt path's loan on a native pack (fewer ring slots, the rest kept as cache slots, a larger auto chunk), so a long
// prompt's experts are read through a different mix of resident and streamed groups and its bits differ from 0.1.39's
// (RTX 5070, IQ3_XXS, 32K prompt: +14% to +26%; teacher-forced against the FP16 prompt path in the same band).
// #1454: `bo` shares `emb`'s storage (carve), which frees T * N floats per chunk.  The planner keeps counting them by
// default, so the auto chunk and the borrowed cache slots (and with them the prompt path's bits) are exactly 0.1.40.3's;
// STRATA_EMB_REUSE_ACCOUNT=1 lets it use the saved bytes: a larger chunk or more borrowed slots where VRAM is the limit
// (RTX 3060, IQ3_XXS: chunk 6400 -> 6656, prompt +3.9%), with other rounding in the prompt path.
inline bool emb_reuse_account() {
    static const bool on = strata::core::pf_alias_emb_reuse_account(
        strata::core::pf_alias_enabled(), std::getenv("STRATA_EMB_REUSE_ACCOUNT"));
    return on;
}
inline bool ring_bytes_on() {
    static const bool on = [] { const char* v = std::getenv("STRATA_RING_BYTES"); return v == nullptr || v[0] != '0'; }();
    return on;
}
inline int ring_budget_slots() {
    const int64_t per = MAXBLOB();
    const int64_t n = per > 0 ? (int64_t) (ring_bytes() / (uint64_t) per) : 0;
    const int cap = ring_cap();
    return (int) (n <= 0 ? 0 : (n > cap ? cap : n));
}
inline int ring_slots(size_t T) {
    const char* v = std::getenv("STRATA_PREFILL_RING");
    // the byte budget as this pack's slots: 1024 fused / 384 not on Q2_0, fewer on a pack with bigger blobs.  The
    // unpinned arm stays a slot count (96): it was measured where the host copies are the limit, and there the ring
    // is not what is competing for VRAM.
    // 0.1.39's ring (1024 fused / 384 pinned, 96 when a large share goes through host copies), and the #583 byte
    // budget the auto scan chose for chunks past the size 0.1.39's rule would have picked (set_ring_budget)
    const int pinned_ring = g_pinned_share >= 0.9 ? (fused_ring_deep() ? 1024 : 384) : 96;
    const bool budget = ring_bytes_on() && g_ring_budget > 0 && (int64_t) T > g_ring_small_max;
    const int r = v ? std::atoi(v) : g_ring_override > 0 ? g_ring_override : budget ? g_ring_budget : pinned_ring;
    if (v && r == STAGE) return STAGE; // Explicit opt-in to routed-only staging, including large chunks.
    const int big = r < 16 ? 16 : r > ring_cap() ? ring_cap() : r;
    return (int64_t) T >= stream_all_min() ? big : STAGE;
}
// The staging buffers a layout holds: the ring, and at least stage_grp() for the staged walk's grouped gather.  Counted
// and taken through this one place, so the bytes the prompt path borrows cover every buffer it writes.
inline int stage_slots(size_t T) { return std::max(ring_slots(T), stage_grp()); }
constexpr int DQ = 2;              // dequantized-expert ring (FP16 gate/up + down)
// The BF16-weight projections (hyper-connection, SSM alpha/beta, indexer, router, shared gate, PLE key/value) take
// BF16 activations here and FP32 ones in decode. STRATA_PREFILL_BF16X2=1 adds each activation's BF16 remainder as a
// second GEMM (Y = W.hi + W.lo, ~16 mantissa bits): a router that picks its top 10 from the same x decode would.
// 2 = all but the hyper-connection's; 1 = the hyper-connection's too (its activations are 10240 wide and its up
// projection writes as much: slower); 0 (the default: opt-in, it changes the prompt path's numbers) = off.
// `f16_io`: the stage's FP16 prompt path (Prefill::init decides it once per stage, on the stage's own device): FP16
// activations carry 11 mantissa bits, so the BF16 low part does not apply there.
inline int bf16x2_mode(bool f16_io) {
    static const int v = [] {
        const char* e = std::getenv("STRATA_PREFILL_BF16X2");
        return e != nullptr ? std::atoi(e) : 0;
    }();
    return f16_io ? 0 : v;
}
inline bool bf16x2(bool f16_io) { return bf16x2_mode(f16_io) != 0; }
// STRATA_HANDOFF_PIPE=P (opt-in, 2..16; unset/0/1 = the one copy): a layer split hands a chunk's rows on in P row pieces.
// The stage records an event when its chunk's work is done and one after each piece's copy into the pinned hand-off
// buffer, waits on the host only for the first (what on_stage_chunk's checkpoint parts and the error check need), and
// starts the next stage at once: that stage's upload of piece i waits on piece i's event on the GPU, so its uploads
// overlap the remaining downloads (separate PCIe links; the 3090s here have no P2P) and the thread start is hidden
// behind them.  The same bytes land in the same rows before the next stage's first kernel: exact.  No device memory;
// the events and the existing two pinned buffers per stage only.
inline constexpr int kHandPiecesMax = 16;
inline int handoff_pipe_pieces() {
    static const int v = [] {
        const char* e = std::getenv("STRATA_HANDOFF_PIPE");
        const int p = e ? std::atoi(e) : 0;
        return p >= 2 ? std::min(p, kHandPiecesMax) : 0;
    }();
    return v;
}
// rows [r0, r0 + nr) of piece i of a T-row chunk in P pieces (the same split on both sides of a hand-off)
inline void handoff_piece(int64_t T, int P, int i, int64_t& r0, int64_t& nr) {
    const int64_t per = (T + P - 1) / P;
    r0 = std::min<int64_t>(T, (int64_t) i * per);
    nr = std::min<int64_t>(T, r0 + per) - r0;
}
// STRATA_HANDOFF_PIPE: the next stage's chunks run on one thread of the stage's own, started once and pinned once
// (std::async started a thread per chunk: ~1 ms from the hand-off to the next stage's first call, measured with nsys).
// The futures are the same (run_impl's result, or what it threw), so the chain's waits do not change.
// (STRATA_HANDOFF_PIPE_WORKER=0: a thread per chunk again, for an A/B of the two halves.)
inline bool handoff_pipe_worker() {
    static const bool v = [] { const char* e = std::getenv("STRATA_HANDOFF_PIPE_WORKER"); return !e || std::atoi(e) != 0; }();
    return handoff_pipe_pieces() > 0 && v;
}
struct HandWorker {
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::packaged_task<bool()>> jobs;
    bool stop = false;
    std::thread th;
    HandWorker() {
        th = std::thread([this] {
            strata::platform::name_this_thread("strata-hand");
            strata::aux_cpus::pin_current_thread();
            for (;;) {
                std::packaged_task<bool()> job;
                {
                    std::unique_lock<std::mutex> lk(mu);
                    cv.wait(lk, [this] { return stop || !jobs.empty(); });
                    if (jobs.empty()) return;   // stopped, and every job taken has run (no broken promise)
                    job = std::move(jobs.front());
                    jobs.pop_front();
                }
                job();
            }
        });
    }
    std::future<bool> submit(std::packaged_task<bool()> job) {
        std::future<bool> f = job.get_future();
        {
            std::lock_guard<std::mutex> lk(mu);
            jobs.push_back(std::move(job));
        }
        cv.notify_one();
        return f;
    }
    ~HandWorker() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv.notify_one();
        if (th.joinable()) th.join();
    }
};

// S23 (opt-in STRATA_HC_UPMIX=1): the hyper-connection read's up projection and gr_mix_r as one kernel (gr_upmix: gfx11,
// and CUDA sm_80+ on chunks of 33+ tokens - there, with CUDA 13.3 on an RTX 5090, cuBLAS's up GEMM sums K in the fused
// kernel's order and the read is the default pair's bits: gr_upmix_parity, STRATA_HC_UPMIX_CHECK);
// STRATA_HC_UPMIX_CHECK=N also runs the default pair on the first N reads and reports the difference of `mixed`
inline int64_t pf_switch_min_t() {   // S23: STRATA_PF_SWITCH_MIN_T=N - the rounding-level prompt switches only on chunks of
    // N or more tokens (shorter prompts keep the default numerics, and their outputs; the switches pay on long ones)
    static const int64_t v = [] { const char* e = std::getenv("STRATA_PF_SWITCH_MIN_T"); return e ? (int64_t) std::atoll(e) : (int64_t) 0; }();
    return v;
}
// STRATA_PF_DM16 (gfx11 + CUDA sm_80+): the down rows go to the combine as FP16 instead of FP32 (half the bytes written and read)
inline bool pf_dm16() {
    static const int env = [] { const char* e = std::getenv("STRATA_PF_DM16"); return e == nullptr || e[0] == '\0' ? -1 : (e[0] == '1' ? 1 : 0); }();
    if (env >= 0) return env == 1;
    return strata::core::r9700_pf_fast() && strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_DM16", true);
}
// STRATA_PF_R16 (CUDA opt-in =1, default 0): keep the 4-stream hyper-connection residual R in scaled FP16 (R * 0.25f)
// across layers 1..L-1, halving all 78 HC read+write DRAM hops (clean-room MIT).
[[maybe_unused]] inline bool pf_r16() {
    return false;
}
// STRATA_PF_SG_DOT (CUDA opt-in =1, default 0): vectorized BF16 dot-product kernel for shared-expert scalar gate m.sg.
[[maybe_unused]] inline bool pf_sg_dot() {
    return false;
}
// STRATA_PF_FUSE_INJECT (CUDA opt-in =1, =2 live parity check vs bf16_proj, default 0): fuse next half's HC inject
// dot product (xn16 @ wi^T) into gr_write_norm_rs_tok_kernel, skipping the separate bf16_proj GEMM over xn16.
[[maybe_unused]] inline int pf_fuse_inject_mode() {
    return 0;
}
// STRATA_PF_MXFP8_HCDOWN=1 (requires STRATA_PF_MXFP8=1 + STRATA_PF_R16=1 + STRATA_PF_FUSE_INJECT=1, CUDA sm_120):
// Fuse xn -> MXFP8 (E4M3 + swizzled UE8M0) directly into gr_write_norm_rs_r16_inject (zero-VRAM aliased onto m.xn16),
// halving xn write DRAM bandwidth in hc write and eliminating quant_16_to_mxfp8 before hc_down.
[[maybe_unused]] inline bool pf_mxfp8_hcdown() {
    return false;
}
inline bool hc_upmix() {
    static const int env = [] { const char* e = std::getenv("STRATA_HC_UPMIX"); return e && e[0] ? (e[0] == '1' ? 1 : 0) : -1; }();
    if (env >= 0) return env == 1;
    return (strata::core::r9700_pf_fast() && strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_UPMIX", true)) || (strata::core::r9700_pf_exact() && strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_EXACT_UPMIX", false));
}
// CUDA: the fused read only on chunks of 33+ tokens - below that cuBLAS's up GEMM takes another kernel, rounding-level
// apart, so short chunks keep the default pair
inline int64_t hc_upmix_min_t() {
    return 0;
}
inline bool bf16x2_hc(bool f16_io) { return bf16x2_mode(f16_io) == 1; }
// S23 (opt-in STRATA_CVEC_FUSE=1): a steered layer's FFN write + control vector + the next half's norm in one pass
// over R (gr_write_cvec_norm_rs; bitwise the gr_write + cvec_apply + gr_norm_rs it replaces)
// S23 (opt-in STRATA_PF_HCDOWN=1, on chunks of STRATA_PF_SWITCH_MIN_T+ tokens): the hyper-connection read's down and
// inject projections as one WMMA GEMM over xn16 (strata_pf_hcdown_bf16), xn16 written with token stride
// 10240 + 64.  Rounding-level (another k order than hipBLASLt): quality-gated.
inline bool pf_hcdown() {
    static const bool v = [] { const char* e = std::getenv("STRATA_PF_HCDOWN"); return e && e[0] == '1'; }();
    return v;
}
constexpr int64_t XN_PAD = 64;
// S (opt-in STRATA_HCD_EXACT=1, on chunks of STRATA_PF_SWITCH_MIN_T+ tokens): the HC down projection by a WMMA kernel with
// hipBLASLt's own k order (bitwise: strata_pf_hcdown_exact_bf16), xn16 written with token stride 10240 + 64 (the inject
// projection stays on hipBLASLt, reading that stride)
inline bool hcd_exact() {
    static const bool v = [] { const char* e = std::getenv("STRATA_HCD_EXACT"); return e && e[0] == '1'; }();
    return v;
}
inline bool hc_pad() { return pf_hcdown() || hcd_exact(); }
// STRATA_QSA_FUSE_NR (default on, =0 runs rms_rows + rope [+ split_q] as separate kernels): the QSA layer's K, query and
// indexer-query norm + rotary in one pass each (strata::prefill::rms_rope_rows; the same bits as the chain it replaces).
// STRATA_QSA_FUSE_GATE (default on, =0 keeps the separate gate_attn pass): the attention output gate sigmoid(gate) * O in the
// epilogue of the matrix-core prompt attention (qsa_prompt_attn_batch_gated; the same bits as gate_attn).  Only where that
// kernel runs and the output is not rotated back (kv_rot / hybrid K8V4 rotate it before the gate).
inline bool cvec_fuse() {
    static const bool v = [] { const char* e = std::getenv("STRATA_CVEC_FUSE"); return e && e[0] == '1'; }();
    return v;
}
// S23 (opt-in STRATA_PF_PAD=1 with STRATA_PF_GEMM=1): the FP16 activations of the two K 6144 projections (ssm_out's
// y_h, attn_output's attn_h) with row stride 6144 + 64, so the GEMM's rows do not camp on the memory channels (the
// 4 KB-multiple stride; Gemm::native pads the weight the same way).  Same bits.
inline bool pf_pad() {
    static const bool v = [] {
        const char* p = std::getenv("STRATA_PF_PAD"); const char* g = std::getenv("STRATA_PF_GEMM");
        if (!(p && p[0] == '1' && g && g[0] == '1')) return false;
        // The padded stride pays only for strata_pf_gemm_f16_ld, which is built for the gfx11 matrix cores.  On another
        // card nothing takes a padded X (it used to end the engine: "a padded X ... needs STRATA_PF_PAD's path", #1237):
        // do not pad, and say so once.
        if (!strata_pf_padded_gemm_available()) {
            std::fprintf(stderr, "prefill gemm: STRATA_PF_PAD needs the padded gfx11 product, which this card does not run; "
                                 "not padding\n");
            return false;
        }
        return true;
    }();
    return v;
}
constexpr int64_t ZV_PAD = 64;

// F-1: STRATA_GR_UNFUSED=1 keeps the FP32 copy of the normalized rows (gr_norm + gr_mix), the A/B arm
inline bool gr_unfused() {
    static const bool v = [] { const char* e = std::getenv("STRATA_GR_UNFUSED"); return e && e[0] == '1'; }();
    return v;
}

inline double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

// STRATA_PF_ALLOC_TRACE=1 (diagnostic, no behaviour change; round 0216): the free-memory figure (cudaMemGetInfo) around the prompt path's
// allocations, against what the code asked for, to see what `bytes_needed` does not count (RESULTS-STRIX2.md).
inline bool pf_alloc_trace() {
    static const bool on = [] { const char* e = std::getenv("STRATA_PF_ALLOC_TRACE"); return e != nullptr && e[0] == '1'; }();
    return on;
}
inline int64_t pf_free_mib() {
    size_t f = 0, t = 0;
    strata::rt::memory_info(&f, &t);
    return (int64_t) (f >> 20);
}
// one line: the free figure now, its drop since the last mark, and what the code itself asked for in between (MiB)
inline void pf_mark(const char* what, int64_t& last, uint64_t asked_bytes = 0) {
    if (!pf_alloc_trace()) return;
    const int64_t now = pf_free_mib();
    std::fprintf(stderr, "prefill alloc trace: %-44s free %7lld MiB, dropped %7lld MiB, asked %7lld MiB\n", what, (long long) now,
                 (long long) (last - now), (long long) (asked_bytes >> 20));
    last = now;
}

// Either cudaMalloc (owned, freed with the object) or a bump allocation from a borrowed region; with no base and
// no region it only counts, which is how `bytes_needed` sizes the region.
struct Alloc {
    uint64_t tr_asked = 0, tr_n = 0;   ///< STRATA_PF_ALLOC_TRACE: the cudaMalloc takes' sizes, and how far the free figure fell over them
    int64_t tr_drop = 0;
    uint8_t* base = nullptr;
    uint64_t cap = 0, used = 0;
    uint64_t failed_bytes = 0;          ///< the take that could not be allocated; the failure message names it
    uint64_t granule = 0;               ///< count_only: each take rounds up to this (cudaMalloc's 2 MiB pages: owned buffers)
    bool count_only = false;
    bool spill = false, spilled = false;
    std::vector<void*>* owned = nullptr;
    template <typename T> T* take(size_t n, bool& ok) {
        uint64_t bytes = residency::charge((uint64_t) n * sizeof(T));
        if (count_only) {
            if (granule > 0) bytes = (bytes + granule - 1) / granule * granule;
            used += bytes;
            return nullptr;
        }
        if (base != nullptr && !spilled && used + bytes <= cap) {
            T* p = (T*) (base + used);
            used += bytes;
            return p;
        }
        if (base != nullptr && !spill) { ok = false; failed_bytes = bytes; return nullptr; }
        void* p = nullptr;
        const int64_t tr0 = pf_alloc_trace() ? pf_free_mib() : 0;
        if (strata::rt::malloc(&p, bytes) != strata::rt::Ok) { ok = false; failed_bytes = bytes; return nullptr; }
        if (pf_alloc_trace()) { tr_drop += tr0 - pf_free_mib(); tr_asked += bytes; ++tr_n; }
        spilled = true;
        owned->push_back(p);
        used += bytes;
        return (T*) p;
    }
};

}  // namespace prefill_detail
using namespace prefill_detail;

// A cyclic layer split (Prefill::set_cyclic): the itinerary, every stage's path, and a run's progress - per visit, the
// chunks it has finished.  Visit g of chunk c waits for visit g - 1 of chunk c (its rows), and a visit that hands rows
// on waits until the readers of what its stage handed on two chunks ago (the same buffer) have finished.
struct Prefill::Cyc {
    std::vector<strata::kernels::LoopVisit> visits;
    std::vector<Prefill*> paths;
    std::mutex mu;
    std::condition_variable cv;
    std::vector<int64_t> done;
    int64_t limit = 0;     ///< the chunks this run reads (stop_at_chunk lowers it)
    bool failed = false;
    std::string err;
};

// Step 4 of the prompt-speed plan: the experts the arena could not pin (a third of the streamed ones on IQ3_S) are
// copied into pinned buffers by these threads, ahead of the launches.  Copied in line by the launching thread they
// left the GPU without queued work while each ~2 MB memcpy ran (~15 s of a 32K prompt on IQ3_S).  Job j - a layer's
// j-th unpinned expert, in launch order - lands in host buffer j % kRing, which is free again once the DMA of job
// j - kRing (recorded by the launching thread, `issued`) is done.
struct Stager {
    // D-5: the pinned ring's depth (STRATA_STAGER_RING, default 16) - how far the host copies can run ahead of the
    // DMAs of the unpinned experts' blobs
    int kRing = 16;
    // pp-opt: the jobs a thread claims at once (STRATA_STAGER_BATCH; set by init's caller, at most kMaxBatch and kRing)
    static constexpr int kMaxBatch = 32;
    int batch = 1;
    // `from` set: the blob is copied by the source itself (CS-T: a GGUF read in place assembles it from its three
    // role slices; a pointer to it would not live as long as the queue)
    struct Job { const uint8_t* src; size_t bytes; core::ExpertSource* from = nullptr; int32_t l = 0, e = 0; };
    std::vector<uint8_t*> buf;
    std::vector<char> pinned;
    std::vector<std::vector<uint8_t>> pageable;   // the fallback when no more RAM can be pinned
    std::vector<strata::rt::Event> dma_done;
    std::vector<Job> jobs;
    std::unique_ptr<std::atomic<int>[]> ready;
    // layer-major prefill: a job the routing turned out not to need (`skip`) is not read once nobody has claimed it
    std::unique_ptr<std::atomic<char>[]> skipped;
    size_t ready_cap = 0;
    // gen << 32 | n << 16 | next index: a claim is a CAS on the generation it woke for (a thread late from the
    // previous layer can never take a job of this one - the expert pool's issue #29 lesson)
    std::atomic<uint64_t> head{0};
    std::atomic<int> issued{0}, active{0};
    uint32_t gen = 0;
    bool quit = false;
    std::mutex mu;
    std::condition_variable cv;
    std::vector<std::thread> threads;
    int device = 0;

    bool init(size_t blob_bytes, int nthreads) {
        if (const char* v = std::getenv("STRATA_STAGER_RING")) kRing = std::clamp(std::atoi(v), 2, 256);
        buf.assign((size_t) kRing, nullptr);
        pinned.assign((size_t) kRing, 0);
        dma_done.assign((size_t) kRing, nullptr);
        pageable.resize(kRing);
        for (int i = 0; i < kRing; ++i) {
            pinned[i] = !force_pageable() && strata::rt::host_alloc((void**) &buf[i], blob_bytes, strata::rt::HostAllocDefault) == strata::rt::Ok;
            if (!pinned[i]) {
                strata::rt::last_error();
                pageable[(size_t) i].resize(blob_bytes);
                buf[i] = pageable[(size_t) i].data();
            }
            if (strata::rt::event_create_with_flags(&dma_done[i], stager_sleep() ? (strata::rt::EventDisableTiming | 0)
                                                                      : strata::rt::EventDisableTiming) != strata::rt::Ok) return false;
        }
        strata::rt::get_device(&device);
        const bool gov = cpu_governor_on();
        if (gov) {
            std::fprintf(stderr, "strata prefill: CPU governor enabled on stager (%d threads, BelowNormal, %s)\n",
                         nthreads, stager_sleep() ? "sleeping waits" : "spin waits");
        }
        for (int t = 0; t < nthreads; ++t)
            threads.emplace_back([this, gov] {
                // --aux-cpus: the copy threads go to the spare CPUs with the other helpers; STRATA_AUX_STAGER=0 leaves them where
                // they were created (a small spare set would then hold all of them: it limits the copy rate of a long read)
                strata::platform::name_this_thread("strata-stage");
                static const bool keep = [] { const char* v = std::getenv("STRATA_AUX_STAGER"); return v != nullptr && std::atoi(v) == 0; }();
                if (keep) strata::aux_cpus::note_owned_thread();
                else strata::aux_cpus::pin_current_thread();
                work();
            });
        return true;
    }
    ~Stager() {
        finish();
        { std::lock_guard<std::mutex> lk(mu); quit = true; }
        cv.notify_all();
        for (auto& t : threads) t.join();
        for (int i = 0; i < kRing; ++i) {
            if (dma_done[i]) strata::rt::event_destroy(dma_done[i]);
            if (buf[i] && pinned[i]) strata::rt::free_host(buf[i]);
        }
    }
    void work() {
        strata::rt::set_device(device);
        uint32_t seen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] { return quit || gen != seen; });
                if (quit) return;
                seen = gen;
            }
            for (;;) {
                active.fetch_add(1, std::memory_order_acq_rel);
                // pp-opt: a run of up to `batch` consecutive jobs (batch <= kRing, so the earliest unfinished run
                // never waits for a buffer of its own)
                int k = 1;
                const int j = claim(seen, batch, k);
                if (j < 0) {
                    if (active.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                        if (stager_sleep()) active.notify_all();
                    }
                    break;
                }
                for (int i = j; i < j + k; ++i) {
                    // The copies run ahead of the DMAs, so most of these threads spend most of a prompt waiting here: sleep
                    // (atomic wait, and a blocking-sync event below), not a yield spin - 32 spinners took every core
                    // (Linux; see stager_sleep for Windows).
                    if (i >= kRing) {   // job i - kRing's DMA from this buffer is queued
                        if (stager_sleep())
                            for (int x; (x = issued.load(std::memory_order_acquire)) <= i - kRing;) issued.wait(x);
                        else
                            while (issued.load(std::memory_order_acquire) <= i - kRing) std::this_thread::yield();
                        // ...and its own copy into the buffer is done: `issued` is a watermark, so a job nobody waits for
                        // (the layer-major prefetch reads experts the routing may skip) can be passed while its thread still
                        // writes the buffer this job is about to fill
                        if (stager_sleep())
                            while (!ready[(size_t) (i - kRing)].load(std::memory_order_acquire))
                                ready[(size_t) (i - kRing)].wait(0);
                        else
                            while (!ready[(size_t) (i - kRing)].load(std::memory_order_acquire)) std::this_thread::yield();
                    }
                    // and done - for a generation's first kRing jobs that is the previous generation's last DMA from
                    // the buffer, which nothing else waits for when a chunk ends without a sync (no MTP) or the DMA
                    // was a ring entry the routing skipped (an event never recorded returns at once)
                    strata::rt::event_sync(dma_done[i % kRing]);
                }
                int32_t rl[kMaxBatch], re[kMaxBatch];
                uint8_t* rd[kMaxBatch];
                size_t nr = 0;
                core::ExpertSource* from = nullptr;
                for (int i = j; i < j + k; ++i) {
                    if (skipped[(size_t) i].load(std::memory_order_acquire)) continue;   // nothing will read it: no copy
                    const Job& jb = jobs[(size_t) i];
                    if (jb.from == nullptr) { std::memcpy(buf[i % kRing], jb.src, jb.bytes); continue; }
                    from = jb.from;
                    rl[nr] = jb.l; re[nr] = jb.e; rd[nr] = buf[i % kRing]; ++nr;
                }
                if (nr > 0 && !from->copy_blobs(rl, re, rd, nr)) {
                    std::fprintf(stderr, "prefill: the expert source could not copy experts %d.. of layer %d\n", re[0], rl[0]);
                    std::abort();
                }
                for (int i = j; i < j + k; ++i) {
                    ready[(size_t) i].store(1, std::memory_order_release);
                    if (stager_sleep()) ready[(size_t) i].notify_all();
                }
                if (active.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                    if (stager_sleep()) active.notify_all();
                }
            }
        }
    }
    int claim(uint32_t g, int want, int& k) {
        uint64_t cur = head.load(std::memory_order_acquire);
        for (;;) {
            if ((uint32_t) (cur >> 32) != g) return -1;
            const int n = (int) ((cur >> 16) & 0xffff), j = (int) (cur & 0xffff);
            if (j >= n) return -1;
            k = std::min(want, n - j);
            if (head.compare_exchange_weak(cur, cur + (uint64_t) k, std::memory_order_acq_rel, std::memory_order_acquire))
                return j;
        }
    }
    /// A layer's jobs; the previous layer's are finished (finish()).
    void start(std::vector<Job>&& js) {
        if (js.empty()) return;
        std::lock_guard<std::mutex> lk(mu);
        jobs = std::move(js);
        if (ready_cap < jobs.size()) {
            ready_cap = jobs.size() * 2;
            ready.reset(new std::atomic<int>[ready_cap]);
            skipped.reset(new std::atomic<char>[ready_cap]);
        }
        for (size_t i = 0; i < jobs.size(); ++i) {
            ready[i].store(0, std::memory_order_relaxed);
            skipped[i].store(0, std::memory_order_relaxed);
        }
        issued.store(0);
        ++gen;
        head.store((uint64_t) gen << 32 | (uint64_t) jobs.size() << 16, std::memory_order_release);
        cv.notify_all();
    }
    /// Layer-major prefill: job j's bytes are not needed after all (the routing skipped the expert) - a thread that has not
    /// started it yet marks it ready without reading.  Never waited for, so its buffer's content does not matter.
    void skip(int j) { skipped[(size_t) j].store(1, std::memory_order_release); }
    /// Layer-major prefill, before wait(j): the launching thread stages its jobs in increasing order, so a job below j
    /// it has not issued was skipped and never gets a DMA - the watermark moves to j.  A skipped job is never issued,
    /// so without this a routed job after about a ring's depth of skipped ones waits for `issued` forever.
    void pass(int j) {
        if (j < 0 || (size_t) j >= jobs.size()) return;
        if (issued.load(std::memory_order_relaxed) < j) {
            issued.store(j, std::memory_order_release);
            issued.notify_all();
        }
    }
    /// Job j's bytes, in a pinned buffer (waits for the copy).
    const uint8_t* wait(int j) {
        if (j < 0 || (size_t) j >= jobs.size()) return nullptr;
        if (stager_sleep())
            while (!ready[(size_t) j].load(std::memory_order_acquire)) ready[(size_t) j].wait(0);
        else
            while (!ready[(size_t) j].load(std::memory_order_acquire)) std::this_thread::yield();
        return buf[j % kRing];
    }
    /// The launching thread queued job j's DMA on `copy`: its buffer is free once that is done.
    void issued_one(int j, strata::rt::Stream copy) {
        strata::rt::event_record(dma_done[j % kRing], copy);
        issued.store(j + 1, std::memory_order_release);
        issued.notify_all();
    }
    /// No job is running after this (the end of a layer, or an early return in the middle of one).
    void finish() {
        head.store((uint64_t) gen << 32, std::memory_order_release);   // n = 0: nothing more to claim
        issued.store(1 << 30, std::memory_order_release);
        issued.notify_all();
        if (stager_sleep())
            for (int a; (a = active.load(std::memory_order_acquire)) != 0;) active.wait(a);
        else
            while (active.load(std::memory_order_acquire) != 0) std::this_thread::yield();
    }
};

// multi-GPU: the peer GPU's share of a prompt chunk's experts.  Per MoE layer the primary copies its normed
// activations over P2P, the peer quantizes the rows routed to the experts it holds, runs the same MMQ products the
// primary would (gathered from its own slots), and copies the result rows back into the primary's Dm rows - the rows
// are laid out local-first, so the peer's are one contiguous block at the end.
struct PeerPrefill {
    strata::mixture_of_experts::PeerExpertTier* peer = nullptr;
    int dev = -1;
    int64_t cap_rows = 0, T_max = 0;
    strata::rt::Stream s = nullptr;
    strata::rt::Event ev_in = nullptr;    // on the primary: the activations and the row tables are ready
    strata::rt::Event ev_done = nullptr;  // on the peer: its rows have landed in the primary's Dm
    // multi-GPU: the result rows go back group by group on a second stream while the next group computes
    strata::rt::Stream s_out = nullptr;
    static constexpr int kGrpEv = NE / 16 + 2;
    strata::rt::Event ev_grp[kGrpEv] = {};
    bool out_pending = false;       // s_out may still read Dm (the next layer's products wait for it)
    bool out_pipe = true;
    // multi-GPU COMPACT: the peer's per-row buffers hold one GROUP's rows instead of the layer's (a group
    // = up to 16 experts and at most G rows), the result rows double-buffered: ~0.9 GB -> ~0.26 GB on the helper
    // card at 8192-token chunks, and no row cap (every peer-held expert's rows go to the peer).
    // STRATA_PF_PEER_COMPACT=0: the layer-sized buffers (the A/B).
    bool compact = true;
    int64_t G = 0;
    void *Xq_g = nullptr, *Hq_g = nullptr;
    void* fr_xq = nullptr;                // OWN-I8: peer's per-token q8_1 activations (T_max * (N/32) * 36)
    uint8_t* i8_rec = nullptr;            // OWN-I8: device launch record (i8grp::kRecBytes)
    float *GU_g = nullptr, *H_g = nullptr, *Dm_b[2] = {};
    strata::rt::Event ev_dm[2] = {};
    bool dm_live[2] = {};
    std::vector<std::pair<size_t, size_t>> groups;
    // multi-GPU PEER STREAMING: a share of the experts the primary would stream over ITS PCIe link in a
    // big chunk is streamed by the peer over its own link instead (into its own ring) and computed there - it halves
    // the primary's copy load and moves expert work to the card that idles through most of the MoE half.
    // STRATA_PF_PEER_STREAM = the share (0 = off), STRATA_PF_PEER_RING = its ring slots.
    double ps_frac = 0.0;
    int RP = 0;
    std::vector<uint8_t*> pstage;
    std::vector<strata::rt::Event> pcopied, pused;
    std::vector<char> plive;
    strata::rt::Stream s_cp = nullptr;
    struct PsEntry { int32_t l, e; const uint8_t* blob; };
    std::vector<PsEntry> pseq;            // this chunk's peer-streamed experts, layer by layer in id order
    std::vector<size_t> pseq_start;
    std::vector<char> ps_flag;            // [layer * NE + e]: streamed by the peer in this chunk
    size_t p_issued = 0, pk = 0;
    int64_t ps_experts = 0;
    float *mixed = nullptr, *GU = nullptr, *H = nullptr, *Dm = nullptr;
    void *Xq = nullptr, *Hq = nullptr;
    int32_t *src = nullptr, *bounds = nullptr, *ident = nullptr;
    uint8_t *grp_gu = nullptr, *grp_d = nullptr;
    std::unique_ptr<mmq::Context> ctx;
    mmq::Context* run_ctx = nullptr;      // the context its products run in: ctx, or a layer split helper stage's
    // Without P2P (a layer split's helper) the activations and the result rows go through MAPPED pinned host buffers: the device that needs them reads them with a copy kernel.  A copy-engine
    // upload would queue behind the expert blobs that device's streams already hold (up to a ring of them, ~70 us
    // each - the grouping tables' reason for mapped memory too), and cudaMemcpyPeerAsync would be staged by the
    // driver.  `back_at` / `back_rows`: the rows this layer sends back.
    bool p2p = true;
    // 主设备与 peer 属不同 ACE 后端（如 HIP+CUDA）：event handle 不能跨后端互等，且两家的宿主映射
    // 内存不能被对方 GPU 解引用；跨设备同步与数据交换改走宿主中转（本端映射缓冲 *_p）。
    bool cross_backend = false;
    uint16_t* host_x16_p = nullptr;
    float* host_x_p = nullptr, *host_w_p = nullptr, *host_sum_p = nullptr, *host_rows_p = nullptr;
    uint16_t* host_sum16_p = nullptr;
    size_t host_x16_p_cap = 0, host_x_p_cap = 0, host_w_p_cap = 0;
    size_t host_sum16_p_cap = 0, host_sum_p_cap = 0, host_rows_p_cap = 0;
    // The row table and the group bounds go the same way: the primary's are pinned for its own device only (or
    // pageable), and a copy from them on the peer's stream would hold up the host until that stream is idle.
    float* host_x = nullptr;              // T x N activations (mapped, portable)
    float* host_rows = nullptr;           // the peer's result rows (mapped, portable)
    int32_t* host_src = nullptr;          // the peer's rows' tokens (mapped, portable)
    int32_t* host_bounds = nullptr;       // its group bounds (mapped, portable)
    size_t host_x_cap = 0, host_rows_cap = 0, host_src_cap = 0;   // elements
    static constexpr size_t kHostBounds = 2 * (NE + NE / 16 + 2) + 64;
    int64_t back_at = 0, back_rows = 0;
    // SUMS (the host route's default, STRATA_PF_PEER_SUMS=0: rows): the peer adds its rows into one weighted sum per
    // token (`sum`, from the routing weights `wk` and each row's routed pair `pair`) and sends that back (`host_sum`,
    // T x N) instead of its rows (rows_peer x N, up to K times more over the primary's link); the primary's combine
    // adds it to its own experts' rows (eddoursul/Strata's second-GPU prompt path, f8de703).
    bool sums = false;
    strata::rt::Stream x_stream = nullptr;      // primary: the host route's copies beside its compute stream
    strata::rt::Event ev_x = nullptr;
    bool f16 = false;                     // the sums mode's transfers in FP16 (STRATA_PF_PEER_F16=0: FP32)
    // the sums in one launch per group (STRATA_PF_PEER_GATHER=0: per expert): per group [tokens | starts | rows] at
    // adds_at[g], built on the host from the rows' pairs, uploaded once per layer
    bool gather = false;
    int32_t *adds = nullptr, *host_adds = nullptr;
    size_t adds_cap = 0;
    std::vector<size_t> adds_at;
    std::vector<int32_t> ntok, tcur, touched;
    uint16_t *sum16 = nullptr, *host_x16 = nullptr, *host_sum16 = nullptr;
    float *sum = nullptr, *wk = nullptr;
    int32_t* pair = nullptr;
    float *host_w = nullptr, *host_sum = nullptr;
    int32_t* host_pair = nullptr;
    std::vector<int32_t> bounds_host;
    core::PinnedRing up_ring;             // #1996: this device's pageable uploads (bounds, routed rows) go up from pinned slots
    // APR (prism.hadamard): per layer, this device's copy of the down projection's sign vector (nullptr: identity or
    // not folded).  The gate/up input arrives already rotated (the primary sends its rotated copy, m.Xr).
    std::vector<const float*> had_sh;
    std::vector<void*> owned;
    int64_t layers = 0, experts = 0, rows = 0, over_cap = 0;   // stats
    ~PeerPrefill() {
        if (dev < 0) return;
        int prev = 0;
        strata::rt::get_device(&prev);
        strata::rt::set_device(dev);
        if (s) strata::rt::stream_sync(s);
        ctx.reset();
        up_ring.release();
        for (void* p : owned) strata::rt::free(p);
        if (ev_done) strata::rt::event_destroy(ev_done);
        if (s_out) strata::rt::stream_sync(s_out);
        for (strata::rt::Event e : ev_grp) if (e) strata::rt::event_destroy(e);
        for (strata::rt::Event e : ev_dm) if (e) strata::rt::event_destroy(e);
        if (s_cp) strata::rt::stream_sync(s_cp);
        for (strata::rt::Event e : pcopied) if (e) strata::rt::event_destroy(e);
        for (strata::rt::Event e : pused) if (e) strata::rt::event_destroy(e);
        if (s_cp) strata::rt::stream_destroy(s_cp);
        if (s_out) strata::rt::stream_destroy(s_out);
        if (s) strata::rt::stream_destroy(s);
        strata::rt::set_device(prev);
        if (ev_in) strata::rt::event_destroy(ev_in);
        if (x_stream) { strata::rt::stream_sync(x_stream); strata::rt::stream_destroy(x_stream); }
        if (ev_x) strata::rt::event_destroy(ev_x);
        if (host_x) strata::rt::free_host(host_x);
        if (host_rows) strata::rt::free_host(host_rows);
        if (host_src) strata::rt::free_host(host_src);
        if (host_bounds) strata::rt::free_host(host_bounds);
        if (host_w) strata::rt::free_host(host_w);
        if (host_sum) strata::rt::free_host(host_sum);
        if (host_pair) strata::rt::free_host(host_pair);
        if (host_x16) strata::rt::free_host(host_x16);
        if (host_sum16) strata::rt::free_host(host_sum16);
        if (host_adds) strata::rt::free_host(host_adds);
        if (host_x16_p) strata::rt::free_host(host_x16_p);
        if (host_x_p) strata::rt::free_host(host_x_p);
        if (host_w_p) strata::rt::free_host(host_w_p);
        if (host_sum_p) strata::rt::free_host(host_sum_p);
        if (host_sum16_p) strata::rt::free_host(host_sum16_p);
        if (host_rows_p) strata::rt::free_host(host_rows_p);
    }
};

// #1712: a chunk's small int32 tables (the QSA step records, the token ids) go up from a pinned buffer.  A cudaMemcpyAsync
// from pageable memory is staged by the runtime; on gfx1100 the first text prompt after a picture one was seen to read stale
// step records that way.  The event holds the next upload back until the last one has left the buffer.  No pinned RAM:
// the copy is made from the caller's memory, as before.
struct PinnedUpload {
    int32_t* p = nullptr;
    size_t n = 0;
    strata::rt::Event ev = nullptr;
    void init(size_t count) {
        if (p || force_pageable()) return;
        if (strata::rt::host_alloc((void**) &p, count * sizeof(int32_t), strata::rt::HostAllocDefault) != strata::rt::Ok) {
            strata::rt::last_error();
            p = nullptr;
            return;
        }
        n = count;
        if (strata::rt::event_create_with_flags(&ev, strata::rt::EventDisableTiming) != strata::rt::Ok) {
            strata::rt::last_error();
            strata::rt::free_host(p);
            p = nullptr;
            n = 0;
            ev = nullptr;
        }
    }
    bool upload(void* dst, const int32_t* src, size_t count, strata::rt::Stream s) {
        const size_t bytes = count * sizeof(int32_t);
        if (!p || count > n) return strata::rt::memcpy_async(dst, src, bytes, strata::rt::CopyHostToDevice, s) == strata::rt::Ok;
        if (strata::rt::event_sync(ev) != strata::rt::Ok) return false;   // the previous upload is out of the buffer
        std::memcpy(p, src, bytes);
        return strata::rt::memcpy_async(dst, p, bytes, strata::rt::CopyHostToDevice, s) == strata::rt::Ok && strata::rt::event_record(ev, s) == strata::rt::Ok;
    }
    void release() {
        if (ev) strata::rt::event_destroy(ev);
        if (p) strata::rt::free_host(p);
        p = nullptr;
        ev = nullptr;
        n = 0;
    }
};

// STRATA_PREFILL_WARM=1: chunks below stream_all_min() take the per-layer walk, where each layer's file-tier
// experts are page faults of the stager's few threads (128 KiB of read-ahead each).  This thread hands the source a
// layer's whole list at once (madvise(WILLNEED) - the drive sees one deep queue), and the next layer's list from
// the previous chunk while this layer computes.  Only warms pages: what the stager copies is unchanged.
struct PrefillWarmer {
    core::ExpertSource* src = nullptr;
    struct Job { int64_t layer; std::vector<int64_t> experts; };
    std::vector<Job> queue;
    bool quit = false;
    std::mutex mu;
    std::condition_variable cv;
    std::thread thread;
    std::atomic<int64_t> warmed{0}, dropped{0};

    explicit PrefillWarmer(core::ExpertSource* s) : src(s) {
        thread = std::thread([this] {
            strata::aux_cpus::pin_current_thread();
            for (;;) {
                Job j;
                {
                    std::unique_lock<std::mutex> lk(mu);
                    cv.wait(lk, [&] { return quit || !queue.empty(); });
                    if (quit) return;
                    j = std::move(queue.front());
                    queue.erase(queue.begin());
                }
                src->warm(j.layer, j.experts.data(), (int64_t) j.experts.size());
                warmed.fetch_add((int64_t) j.experts.size(), std::memory_order_relaxed);
            }
        });
    }
    ~PrefillWarmer() {
        {
            std::lock_guard<std::mutex> lk(mu);
            quit = true;
        }
        cv.notify_all();
        if (thread.joinable()) thread.join();
    }
    void submit(int64_t layer, std::vector<int64_t> experts) {
        if (experts.empty()) return;
        {
            std::lock_guard<std::mutex> lk(mu);
            while (queue.size() >= 4) {   // behind: the oldest layer is done or nearly so
                dropped.fetch_add((int64_t) queue.front().experts.size(), std::memory_order_relaxed);
                queue.erase(queue.begin());
            }
            queue.push_back({layer, std::move(experts)});
        }
        cv.notify_one();
    }
};

struct Prefill::Impl {
    scheduler::SelectorOp selector_op{};
    bool routed_upload=false;
    int upload_depth=0;
    const core::WeightTable* wt = nullptr;
    const core::ModelGeometry* g = nullptr;
    model::ModelDesc model_desc{};
    model::ModelTopology topology{};
    graph::CompiledGraph model_graph{};
    core::SessionState* ss = nullptr;
    core::ExpertSource* src = nullptr;
    const core::ExpertCache* cache = nullptr;
    const int32_t* host_res = nullptr;
    int64_t T = 0, T_max = 0;
    bool borrowed = false, borrow_spill = false;
    uint8_t* borrow_base = nullptr;
    uint64_t borrow_cap = 0, borrow_used = 0;
    PpPoolTracker pp_tracker;
    uint8_t* slab = nullptr;
    uint64_t slab_size = 0;
    strata::rt::Stream cs = nullptr, copy = nullptr;
    Gemm gemm;
    std::vector<void*> owned;
    uint8_t* persistent = nullptr;
    int64_t persistent_rows = 0;
    residency::Layout resident_layout{};
    // chunk buffers
    uint16_t *Rb16 = nullptr;   // R9700 (HIP, STRATA_R9700_Q4=1 fast form): BF16 hyper-connection residual
    float *emb = nullptr, *R = nullptr, *xn = nullptr, *lo = nullptr, *gated = nullptr, *inj = nullptr, *inj_next = nullptr;
    uint16_t* R16 = nullptr;
    float *R_anchor = nullptr, *R_mprev = nullptr, *R_m0 = nullptr;   // Looped adapter residual checkpoints
    float *cd_omega = nullptr;                                         // Looped adapter per-token LoopCD omega [T]
    float* grs = nullptr;                    // F-1: the hyper-connection read's row scales (T x 4)
    uint16_t *xn16 = nullptr, *lo16 = nullptr;
    float* mixed = nullptr;
    uint16_t *mixed_bf = nullptr, *mixed_h = nullptr;
    bool f16_io = false;   // HIP, STRATA_HIP_PROMPT_F16=1: this stage's 16-bit GEMMs run FP16 in and out (set in init)
    bool xn_f16 = false;   // Turing, BF16 on FP16 tensor cores: xn16 written as the FP16 values the GEMM would convert
    uint16_t *xn16_lo = nullptr, *lo16_lo = nullptr, *mixed_bf_lo = nullptr;   // bf16x2(): the BF16 GEMMs' low parts
    float* bo = nullptr;
    // GDN
    float *qkv = nullptr, *z = nullptr, *ab = nullptr, *gate = nullptr, *beta = nullptr, *hbuf = nullptr, *y = nullptr;
    uint16_t* y_h = nullptr;
    // QSA
    float *Kc = nullptr, *Vc = nullptr, *Qf = nullptr, *q = nullptr, *idx_raw = nullptr, *q_idx = nullptr, *attn = nullptr;
    uint16_t* attn_h = nullptr;
    int32_t* steps_dev = nullptr;
    std::vector<int32_t> steps_host;
    PinnedUpload steps_up;
    int32_t* sel_ids = nullptr;
    float* sel_scores = nullptr;          // [sel_batch, max_blocks]
    float* tp_ref_sc = nullptr;           // STRATA_SELECT_TWO_PASS_CHECK=1 when m.attn is too small: today's row and ids
    int32_t* tp_ref_ids = nullptr;
    size_t tp_ref_sc_n = 0, tp_ref_ids_n = 0;
    int64_t sel_batch = 256, max_blocks = 0;
    float* attn_scratch = nullptr;
    int64_t attn_batch = 32, cap = 0;
    // MoE
    float *logits = nullptr, *w = nullptr, *GU = nullptr, *Dm = nullptr, *sgate = nullptr, *sup = nullptr,
          *shared = nullptr, *sg = nullptr;
    int32_t *ids = nullptr, *slot_dev = nullptr, *src_dev = nullptr;
    uint16_t *Xs = nullptr, *Hh = nullptr, *sh_h = nullptr;
    float* Xr = nullptr;   // APR: Hadamard-rotated copy of `mixed` for the MMQ path
    // step 2b (MMQ): the activations quantized per layer, H in FP32 and its group's quantized rows, the identity
    // row map, the group bounds, the group buffers of gathered experts
    void *Xq = nullptr, *Hq = nullptr;
    float* H = nullptr;
    size_t H_bytes = 0;   // H's size (STRATA_PF_P1A: FP16 H rows must fit)
    int32_t *ids_identity = nullptr, *bounds_dev = nullptr;
    uint8_t *grp_gu = nullptr, *grp_d = nullptr;
    float *Xscale = nullptr, *Hscale = nullptr, *grp_tail = nullptr;   // NVFP4: activation scales, expert tails
    float* row_sd = nullptr;          // NVFP4 in MMQ: each Dm row's s_down, applied by the combine as it reads the row
    std::vector<int32_t> bounds_host;
    // STRATA_MMQ_WS=1 (moe_ws.hpp): a layer whose experts are all resident - their byte offsets from the expert cache's
    // base in MMQ order and the CTAs' chunks, built on the host per layer and uploaded with the bounds (the device
    // buffers exist only where ws::mode() != 0; the host copies are the unmapped path's)
    int64_t* xoff_dev = nullptr;
    std::vector<int64_t> xoff_host;
    ws::Chunk* ws_chunks = nullptr;
    std::vector<ws::Chunk> ws_chunks_host;
    // STRATA_PF_GROUP_SCRATCH: per group, its first entry in sub (-1: the group fits the scratch); a sub-range is
    // experts [a, b) of `order` and the offset of its relative bounds in bounds_host / bounds_dev
    struct SubRange { int32_t a, b, rel; };
    std::vector<int32_t> sub_first;
    std::vector<SubRange> sub;
    int64_t group_cap = 0;
    std::unique_ptr<mmq::Context> mmq_ctx;
    std::vector<int32_t> ids_host, slot_host, src_host, cnt, off;
    // set_cpu_pool: a small chunk's CPU experts. The layer's MoE input (T x N, from `mixed`), the rows the pool writes
    // (Dm's tail, in Dm's row order), ones for row_sd (the CPU's rows carry s_down already), all pinned; and the
    // pool's per-token activations and jobs.
    float *cpu_x = nullptr, *cpu_rows = nullptr, *cpu_ones = nullptr;
    size_t cpu_x_n = 0, cpu_rows_n = 0, cpu_ones_n = 0;
    strata::rt::Stream cpu_x_stream = nullptr;
    strata::rt::Event cpu_x_ready = nullptr, cpu_x_done = nullptr;
    bool cpu_dead = false;   // a pinned buffer of the share could not be had (host memory is short): the GPU does it all
    std::vector<uint8_t> cpu_nact;
    std::vector<kernels::cpu::ActQ> cpu_actq;   // a Q2_0 layer's activations (the pool's Q2_0 kernels read ActQ)
    std::vector<kernels::cpu::ExpertJobMulti> cpu_jobs;
    // the measured share: running means of the CPU's ms per expert and the GPU's per streamed expert, and the share
    // they balance at (cpu_share_env)
    double cpu_c_ms = 0, cpu_g_ms = 0, cpu_share_now = 0.5;
    strata::rt::Event cpu_ev[2] = {};   // the GPU's expert work of the last CPU-sharing layer, read once the stream is done
    bool cpu_pend = false;
    double pend_cpu_ms = 0;
    int64_t pend_n_cpu = 0, pend_n_gpu = 0;
    // ... and whether sharing pays at all (auto): an eligible layer's wall time per non-resident expert, from before
    // its routing sync to its combine (CUDA events, two sets: a layer's start is recorded before the last one's is
    // read); two adjacent layers of the two arms give a ratio (with / without), and the median of the last
    // CPU_RATIOS decides.  Layers differ up to 8x in that cost, the same in every run, which is why adjacent layers
    // are compared rather than a running mean per arm.
    static constexpr int CPU_RATIOS = 5;
    int64_t cpu_layers = 0;   // the eligible layers so far (the arms' schedule)
    int64_t cpu_first_l = -1;   // the model's first eligible layer: 2x the others' cost in both arms, never read
    strata::rt::Event cpu_wall[4] = {};
    int pend_wall = 0, pend_set = 0, pend_l = 0;   // pend_wall 1: the last eligible layer ran without the share, 2: with
    int64_t pend_wall_n = 0;
    int last_arm = 0, last_l = 0;
    double last_w = 0;
    double cpu_ratio[CPU_RATIOS] = {};
    int cpu_nratio = 0;
    bool cpu_gate = false;   // the median ratio is below 1: the layers that share are the cheaper ones
    // The grouping tables in mapped pinned memory, [ids | slot | src] of T_max * K each, then the MMQ bounds: kernels
    // read and write them in place.  A cudaMemcpyAsync of them queues behind the expert blobs the copy stream already
    // holds (up to `ring` of them, ~70 us each), and the GPU idles meanwhile - measured 4.2 s of a 128K prompt's
    // 70 s at the default ring, 0.7 s with a 16-slot one.  STRATA_GROUP_COPY=1: the copies (the A/B arm).
    int32_t* grp_host = nullptr;
    int32_t* grp_dev = nullptr;          // its device alias
    size_t grp_n = 0, grp_tk = 0;        // int32s allocated; T_max * K (the offset of slot, and of src past it)
    uint16_t* dq_gu[DQ] = {};
    uint16_t* dq_d[DQ] = {};
    // Few-row experts on the FP16 path (fewrows.hpp, STRATA_PF_FEWROWS): fr_xq: the layer's T rows as q8_1 (the grouped
    // kernels' activations); fr_rec: one plan record per expert position of the layer; fr_scr: the grouped kernels' scratch.
    void* fr_xq = nullptr;
    uint8_t* fr_rec = nullptr;
    void* fr_scr = nullptr;
    int64_t fr_xq_rows = 0;
    // OWN-I8 (STRATA_EXPERT_I8=1, native_expert_i8): kI8RecBytes of device memory - the group tables of one launch (blob pointers, row bounds, the
    // group count); the layer's tokens as q8_1 rows live in fr_xq (the same rows the few-row path quantizes), its scratch is the group's GU rows
    uint8_t* i8_rec = nullptr;
    uint8_t* stage_dev[RING_MAX] = {};
    int ring = STAGE;                        // the slots of this layout's ring (ring_slots)
    // THE PROMPT ROOM's resolved counts for this layout (carve): the rule's ring, the room's first slot (past the
    // staging buffers this layout holds), and the lender's slots on top of them.  `ring` is `room_at` + `room` while
    // a roomed prompt runs and `rule` alone otherwise (set_ring_room_active).
    int ring_rule = 0, ring_room = 0, ring_room_at = 0;
    // this layout's GU, H and Xq are the fused path's (moe_bufs' `fused`), so a layer that runs MMQ or the FP16 path may
    // only write stream_all_min() - 1 of its rows into them; fused_layout() keeps the two in step (#583, #954)
    bool fused_bufs = false;
    int64_t tail_req = -1;   // the MMQ tail (tokens) the fused layout was carved for: -1 = stream_all_min() - 1 (start-up, the way back); relayout's `tail`
    std::unique_ptr<Stager> stager;         // the unpinned experts' host copies (step 4)
    std::unique_ptr<PrefillWarmer> warmer;   // STRATA_PREFILL_WARM=1: the per-layer walk's page warming
    std::vector<std::vector<int64_t>> warm_prev;   // per layer: the file-tier experts of the previous chunk
    strata::rt::Event copied[RING_MAX] = {}, used[RING_MAX] = {};
    bool stage_live[RING_MAX] = {};
    // the event that releases each ring slot: its own `used`, or - when an MMQ group is gathered in one launch - the
    // `used` of the last slot gathered with it, recorded once for all of them (a later record only waits longer)
    int used_of[RING_MAX] = {};
    // PLE
    float* ple_emb = nullptr;
    std::vector<float> ple_pageable[2];      // the fallback when no more RAM can be pinned
    float* ple_emb_host[2] = {};             // pinned, double-buffered: the next chunk's rows are read while this
    strata::rt::Event ple_copied[2] = {};          // one runs; the event marks that buffer's upload done
    std::vector<uint32_t> ple_rows[2];
    int ple_compact[2] = {0, 0};             // STRATA_PLE_COMPACT: 0=off, 1=IQ4_NL, 2=Q8_0, 3=BF16 raw rows in pinned buffer
    uint8_t* ple_raw_dev = nullptr;          // their device copy (cudaMalloc'd, the chunk's 16 rows a token)
    size_t ple_raw_row_cap = 0;              // the bytes per row ple_raw_dev was sized for (PLE_ROW_BYTES_BF16 when the table is BF16)
    strata::rt::Stream ple_copy = nullptr;         // STRATA_PLE_COPY_STREAM: the raw rows' upload stream (null: on cs)
    strata::rt::Event ple_raw_free = nullptr;      // cs has dequantized ple_raw_dev: the next chunk's upload may overwrite it
    float* ple_norm = nullptr;
    uint8_t* region = nullptr;               // the attention/MoE scratch region (idle while the PLE block runs)
    uint64_t region_bytes = 0;
    PrefillStats* stats = nullptr;
    // KV streaming: one layer's whole K/V, staged from the host copy per layer and chunk (identity layout)
    strata::kernels::KvHostPools stage;
    int32_t* ident_table = nullptr;
    strata::rt::Stream kv_copy = nullptr;
    strata::rt::Event kv_released = nullptr, kv_ready = nullptr;
    // R9700 EXACT=1: 4-stream bit-exact concurrent resident expert dequant + hipBLASEx execution
    static constexpr int EX_STREAMS = 8;
    strata::rt::Stream ex_stream[EX_STREAMS] = {};
    void* ex_blas[EX_STREAMS] = {};
    strata::rt::Event ex_start = nullptr;
    strata::rt::Event ex_done[EX_STREAMS] = {};
    uint16_t* ex_dq_gu[EX_STREAMS] = {};
    uint16_t* ex_dq_d[EX_STREAMS] = {};
    size_t ex_dq_gu_elems = 0;
    size_t ex_dq_d_elems = 0;
    bool ex_init_tried = false;
    bool ex_ready = false;
    // layer split: the device, and the hand-off to the next stage (two pinned chunk buffers, used in turn)
    int device = -1;
    float* hand[2] = {};
    float* hand_mp[2] = {};               // a cyclic split: the m_prev rows relayed beside them (set_cyclic)
    int64_t hand_rows = 0;                // the rows each hand-off buffer holds
    // STRATA_HANDOFF_PIPE: per hand-off buffer, "the chunk's work is done" and one "landed" event per piece
    int hand_pieces = 0;
    strata::rt::Event hand_done[2] = {};
    strata::rt::Event hand_ev[2][kHandPiecesMax] = {};
    strata::rt::Event p2p_ev = nullptr;         // layer split: async NVLink P2P hand-off completion event
    std::unique_ptr<HandWorker> hand_worker;   // STRATA_HANDOFF_PIPE: the next stage's chunks' thread (lazily)
    // C-4: the chunk's token ids on the device, for one batched embedding gather
    int32_t* tok_dev = nullptr;
    std::vector<int32_t> tok_host;
    PinnedUpload tok_up;
    core::PinnedRing up_ring;                // #1996: every other upload of the prompt path whose host side is pageable
    // APR (prism.hadamard): per layer, this device's copies of the gate/up (n_embd) and down (n_ff) sign vectors
    // (nullptr: identity signs or not folded), resolved once in init so a prompt chunk reads a pointer
    std::vector<const float*> had_sx, had_sh;
    std::unique_ptr<PeerPrefill> pp;         // multi-GPU: the peer GPU's expert share (set_peer)
    // layer split: the next stage's GPU as a stream-only peer (set_stage_helper); its buffers are that stage's own
    // prompt buffers, bound per prompt, and it takes the place of `pp` for a run it helps
    std::unique_ptr<PeerPrefill> help_pp;
    // layer-major prefill (STRATA_PREFILL_LAYER_MAJOR=1): a super-chunk's state between a layer's attention halves
    // and its experts - device buffers per prompt (lm_prepare / lm_release), pinned host buffers kept
    struct LmBufs {
        int64_t S = 0;                       // tokens of a super-chunk (0: not allocated)
        bool r_dev = false;                  // its residual rows in VRAM (else R_host, copied per sub-chunk)
        bool dev_borrowed = false;           // true when `dev` is carved from the lent expert-cache tail (do not cudaFree)
        void* dev = nullptr;                 // the one device allocation the pointers below are carved from
        float *mixed = nullptr, *acc = nullptr, *inj = nullptr, *R = nullptr, *w = nullptr;
        uint16_t* mixed_h = nullptr;         // the FFN half's FP16 rows (the FP16 path's inputs, port 2026-10-24)
        uint8_t* xa = nullptr;               // the FFN half's int8 rows per token (fused::quantize_act_native), when a layer's groups run fused
        float* xr = nullptr;                 // Q4S (.strata): FWHT-128 rotated FFN input rows [S, N]
        int32_t *ids = nullptr, *tab = nullptr;
        size_t tab_n = 0;
        float* R_host = nullptr;
        size_t R_host_n = 0;
        int32_t* tab_host = nullptr;
        size_t tab_host_n = 0;
        int32_t* idsw_host = nullptr;
        size_t idsw_host_n = 0;
        int64_t free_mib = 0;                // VRAM free when the buffers were sized (the log line)
        // host mode: the residual rows of two sub-chunks on the device in turn (the chunk's R and R2), so the copy
        // stream uploads the next one and downloads the last one while the compute stream works on this one
        float* R2 = nullptr;
        strata::rt::Event ev_in[2] = {}, ev_done[2] = {}, ev_out[2] = {};
    } lm;
};
namespace prefill_detail {

// the staging pool of a streamed session: every page of one layer (same sequence in init and bytes_needed)
// STRATA_KV_STAGE_OWN (A/B only): the staging pool gets its own allocation instead of borrowed expert slots, so a
// streamed run lends the prompt path exactly the slots a resident one does (a lent expert runs on the CPU, which
// rounds differently: without this an A/B compares two expert placements as well as two KV placements)
inline bool stage_own() { static const bool v = std::getenv("STRATA_KV_STAGE_OWN") != nullptr; return v; }
inline void take_stage(Alloc& o_borrowed, const core::SessionState& ss, const strata::kernels::QsaShapes& s,
                strata::kernels::KvHostPools& st, bool& ok) {
    const core::QsaState& q0 = ss.qsa_states[ss.qsa_primary()];
    if (q0.kv_mode != 1) return;
    if (stage_own() && o_borrowed.count_only) return;
    Alloc own;
    own.owned = o_borrowed.owned;
    Alloc& o = stage_own() ? own : o_borrowed;
    const size_t rows = (size_t) q0.n_pages * s.n_head_kv * s.page_size;
    if (q0.kv_hybrid) {   // K8V4: the three runs of kKvHybrid; pools_of() then reads as the hybrid pools (mode 3)
        st.k_q = o.take<int8_t>(rows * s.head_dim, ok);
        st.k_scale = o.take<uint16_t>(rows * (s.head_dim / 64), ok);
        st.v_q4 = o.take<uint8_t>(rows * strata::kernels::kv_q4_bytes_per_head((int) s.head_dim), ok);
    } else if (q0.kv_q4) {
        st.k_q4 = o.take<uint8_t>(rows * strata::kernels::kv_q4_bytes_per_head((int) s.head_dim), ok);
        st.v_q4 = o.take<uint8_t>(rows * strata::kernels::kv_q4_bytes_per_head((int) s.head_dim), ok);
    } else if (q0.kv_int8) {
        st.k_q = o.take<int8_t>(rows * s.head_dim, ok);
        st.v_q = o.take<int8_t>(rows * s.head_dim, ok);
        st.k_scale = o.take<uint16_t>(rows * (s.head_dim / 64), ok);
        st.v_scale = o.take<uint16_t>(rows * (s.head_dim / 64), ok);
    } else {
        st.k_pool = o.take<uint16_t>(rows * s.head_dim, ok);
        st.v_pool = o.take<uint16_t>(rows * s.head_dim, ok);
    }
}

constexpr int64_t GEMM_SCRATCH = 32ll << 20;        // FP16 elements for the largest dequantized dense weight
constexpr size_t GEMM_WS = 32u << 20;               // cuBLAS workspace

inline int64_t pf_gemm_scratch_elems() {
    return strata::core::pf_alias_gemm_scratch_elems(strata::core::pf_alias_enabled(), N, C, kQFull, GEMM_SCRATCH);
}
inline bool pf_gdn_alias_on() {
    return strata::core::pf_alias_gdn_enabled(strata::core::pf_alias_enabled(), false);
}
inline bool pf_qsa_alias_on() {
    static const bool f16chk = std::getenv("STRATA_IDX_FP16_CHECK") != nullptr;
    return strata::core::pf_alias_qsa_enabled(strata::core::pf_alias_enabled(), f16chk);
}

// THE ATTENTION HALF AND THE MoE HALF SHARE THEIR BUFFERS.  A layer runs its attention (GDN or QSA), writes it back
// into the residual, and only then its MoE, so the three sets of scratch are never live at once: one region the size
// of the largest holds them all.  That is ~260 KB of the ~680 KB a prompt token cost - which is what lets a chunk
// grow (every expert is streamed once per chunk, so a bigger chunk streams fewer bytes per token).  The sizes are
// counted with the same `take` sequence `init` uses; a mismatch makes `init` fail with "do not fit", never overlap.
inline uint64_t gdn_set_bytes(size_t T) {
    Alloc a; a.count_only = true; bool ok = true;
    if (pf_gdn_alias_on()) {
        a.take<float>(T * ZV, ok); a.take<float>(T * 2 * HV, ok); a.take<float>(T * HV, ok);
        a.take<float>(T * HV, ok); a.take<float>(T * C, ok);
        const auto ul = strata::core::pf_alias_gdn_union(T, C, ZV, ZV + (pf_pad() ? ZV_PAD : 0));
        a.take<uint8_t>((size_t) ul.union_bytes, ok);
        return a.used;
    }
    a.take<float>(T * C, ok); a.take<float>(T * ZV, ok); a.take<float>(T * 2 * HV, ok); a.take<float>(T * HV, ok);
    a.take<float>(T * HV, ok); a.take<float>(T * C, ok); a.take<float>(T * ZV, ok);
    a.take<uint16_t>(T * (ZV + (pf_pad() ? ZV_PAD : 0)), ok);
    return a.used;
}
inline uint64_t qsa_set_bytes(size_t T, int64_t cap, int64_t max_blocks, int64_t sel_batch, int64_t attn_batch,
                       const strata::kernels::QsaShapes& s) {
    Alloc a; a.count_only = true; bool ok = true;
    if (pf_qsa_alias_on()) {
        a.take<float>(T * kQFull, ok); a.take<float>(T * kQW, ok); a.take<float>(T * kQW, ok);
        a.take<int32_t>(T * (size_t) cap, ok);
        const auto ul = strata::core::pf_alias_qsa_union(
            T, kKvW, kIdxK, kIdxQW, ZV + (pf_pad() ? ZV_PAD : 0),
            (uint64_t) sel_batch, (uint64_t) max_blocks, (uint64_t) attn_batch,
            strata::kernels::qsa_decode_attn_scratch_floats(cap, s));
        a.take<uint8_t>((size_t) ul.union_bytes, ok);
        return a.used;
    }
    a.take<float>(T * kKvW, ok); a.take<float>(T * kKvW, ok); a.take<float>(T * kQFull, ok); a.take<float>(T * kQW, ok);
    a.take<float>(T * kIdxK, ok); a.take<float>(T * kIdxQW, ok); a.take<float>(T * kQW, ok);
    a.take<uint16_t>(T * (ZV + (pf_pad() ? ZV_PAD : 0)), ok);
    a.take<int32_t>(T * (size_t) cap, ok);
    a.take<float>((size_t) sel_batch * (size_t) max_blocks, ok);
    a.take<float>((size_t) attn_batch * strata::kernels::qsa_decode_attn_scratch_floats(cap, s), ok);
    return a.used;
}
// Step 2b: which layers' experts go through MMQ (both weight types covered; the Strata Q2_0 pack always - its blob
// is converted to GGUF Q2_0 blocks on the gather), whether any layer keeps the FP16 path (IQ1_M), and the largest
// gate/up and down matrices a group buffer slot holds.  STRATA_PREFILL_MMQ=0: the FP16 path everywhere (the A/B).
constexpr int MMQ_GROUP = 16;                  // experts per MMQ launch (the gather is per expert, as blobs arrive)
// MMQ reads up to one 256-value tile past a matrix's last row when the row length is not a multiple of it (the down
// product: 640 values).  Those bytes meet zero activations, which is harmless only if they decode to finite numbers -
// llama.cpp zero-pads after every tensor, and so does a group buffer: this many zeroed bytes follow its last expert.
constexpr size_t MMQ_TAIL = 4096;
// OWN-I8: the int8 kernels' groups are collected by i8_group.hpp (its own group size, no MMQ); both sizes are the same number here
static_assert(MMQ_GROUP == strata::prefill::i8grp::kGroupMax, "the int8 expert group and the MMQ group have the same size");
// STRATA_I8_COUNT=1 (diagnostic, off by default, no effect on any result): one stderr line per prompt chunk saying how many of the routed (token, expert)
// entries of the layers that reached the MMQ group walk ran on native_expert_i8 and how many stayed on the walk's own kernels (MMQ, or the FP16 path).
inline bool i8_count_on() {
    static const bool on = [] { const char* v = std::getenv("STRATA_I8_COUNT"); return v != nullptr && std::atoi(v) != 0; }();
    return on;
}
struct I8Count {
    int64_t layers = 0, layers_i8 = 0, ent = 0, ent_i8 = 0, groups_i8 = 0, min_avg = INT64_MAX, layers_few = 0, ent_few = 0;
};
inline I8Count& i8_count() {
    static I8Count c;
    return c;
}
// The MMQ row table (`ids_identity`, T*K rows) is read past its end by llama.cpp's stream-k fixup, which loads a whole
// J-column tile of ids before it compares the tile with the expert's rows (see mmq_ids_margin.hpp: the margin follows the
// backend's tile bound).  An expert takes at most one row per token, so max_rows <= T.  Without the slack the table is an
// exact-sized cudaMalloc that can end a 2 MiB page, and the over-read faults at the next one (Xid 31 FAULT_PDE, "prefill
// copy_i32: an illegal memory access" on a long prompt).  The one size used by carve, bytes_needed_impl and the three
// places that write the identity (bind_stage_helper, run_impl, lm_run).  0: the size overflows (carve fails).
inline size_t mmq_ids_rows(size_t T) {
    if (T > (size_t) INT64_MAX / (size_t) K) return 0;
    return (size_t) mmq::mmq_ids_table_rows((uint64_t) (T * (size_t) K), (uint64_t) T);
}
struct MmqPlan {
    bool any = false, fallback = true;
    std::vector<char> layer;                   // per layer: MMQ
    std::vector<char> wmma_only;               // per layer: in the MMQ grouping for the WMMA tiles only (pf_wmma: IQ1_M)
    std::vector<char> fo;                      // per layer: no MMQ here but the native fused kernels cover its formats
                                               // (gfx11: UD-Q4_K_XL's Q4_K / Q5_K and Q5_1 / Q8_0 experts, STRATA_PF_FUSED=1)
    size_t gu_max = 0, d_max = 0;
    // STRATA_MMQ_DIRECT=1: per layer, whether resident experts are read in their cache slots (pointer-table MMQ),
    // and the bytes the down product reads past its matrix there (zeroed in the slot's guard before each group)
    std::vector<char> direct;
    std::vector<uint32_t> d_over;
    // STRATA_MMQ_GROUP_SORT=1 (without STRATA_MMQ_RESIDENT_SORT_NE): per MMQ layer, whether both products' 16-expert
    // launches run whole tiles on every visible GPU (mmq::whole_tiles), so its full groups may be taken in row-count order
    std::vector<char> group_sort;
};
// Volta (sm_70): MMQ runs on dp4a there (no int8 tensor cores).  pf_wmma(): the layers MMQ would take, and the IQ1_M
// ones the FP16 path would, run as one launch per expert group on FP16 tensor-core tiles instead
// (strata::kernels::gemm_iq_f16_grouped: each weight superblock dequantized once into shared memory by the FP16 path's
// own formulas, FP16 activations, FP32 sums).  OPT-IN: STRATA_PF_WMMA=1 (the activations are FP16 rather than MMQ's
// q8_1, so the answers differ from the default).  Only when EVERY visible CUDA card is compute capability 7.0 or
// newer: the tiles need tensor cores, and a Volta + Pascal rig (one process, one decision) keeps MMQ.
inline bool pf_wmma() {
    return false;
}
// The down formats gemm_iq_f16_grouped's tiles read: Q2_0 (42) and IQ4_NL (20) at K % 128 == 0,
// plus Q4_K (12), Q5_K (13), Q6_K (14, when STRATA_Q6K_EXPERTS is built), IQ3_S (21), and IQ4_XS (23)
// when K % 256 == 0 (e.g. Qwen4 q4_lite kFF = 512).
inline bool wmma_down_type(int dt, int64_t k_ff) {
    if (dt == 42 || dt == 20) return true;
    if (k_ff % 256 != 0) return false;
    if (dt == 14) return true;
    return dt == 12 || dt == 13 || dt == 21 || dt == 23;
}
// Tesla P100 (GP100, compute capability 6.0; the STRATA_EXPERIMENTAL_SM60 build): the prompt experts take the FP16 path
// by default instead of MMQ, with the few-row experts (fewrows.hpp) on the quantized grouped kernels.  GP100 has no
// __dp4a (MMQ runs on the bit-exact emulation in dp4a.hpp), and with the few-row route the FP16 path is at 0.95 / 0.91 /
// 0.93 / 1.00 of MMQ's prompt speed at 300 / 1,000 / 2K / 4K and above it from 8K (lane P4-FALLBACK, 11-11:
// phaseA-tests/par/RESULTS-P4-FALLBACK.md).  Only when EVERY visible CUDA card is cc 6.0 (one process, one decision),
// and not with what needs MMQ: STRATA_MMQ_WS=1 (its weight-stationary kernels are MMQ's products), STRATA_EXPERT_NIBBLE=1
// (the FP16 path reads GGUF blocks) and --peer-device (the prompt peer computes on MMQ only).  An explicit
// STRATA_PREFILL_MMQ keeps its old meaning.  The rule: gp100_prompt_default.hpp (gp100_prompt_default_test);
// kGp100Default there is the one line that turns it on.
inline bool gp100_fp16_default(const char* env) {
    (void) env;
    return false;
}
inline const MmqPlan& mmq_plan() {
    // Fused coverage depends on the current device; one process-wide plan can otherwise let the first stage
    // choose both the dispatch and buffer layout for a different GPU in a heterogeneous layer split.
    static strata::prefill::PerDeviceCache<MmqPlan> plans;
    int dev = -1;
    if (strata::rt::get_device(&dev) != strata::rt::Ok) { (void) strata::rt::last_error(); dev = -1; }
    static thread_local int last_dev = -2;
    static thread_local const MmqPlan* last_plan = nullptr;
    if (dev == last_dev && last_plan) return *last_plan;
    const MmqPlan& plan = plans.get(dev, [] {
        MmqPlan p;
        const auto& lay = strata::kernels::cpu::expert_layout();
        const char* env = std::getenv("STRATA_PREFILL_MMQ");
        const bool gp100 = false;   // no MMQ in this build: the FP16 path is not a default of the P100 rule here
        const bool on = fused::built() && (env == nullptr || std::atoi(env) != 0);   // P4-SPLIT: no MMQ tile anywhere, the fused-only layers below
        const int64_t layers = lay.native ? (int64_t) lay.fmt.size() : lay.n_layers;
        p.layer.assign((size_t) std::max<int64_t>(layers, 0), 0);
        p.fo.assign(p.layer.size(), 0);
        p.wmma_only.assign(p.layer.size(), 0);
        p.fallback = !on || layers <= 0;
        std::map<std::string, int64_t> mf_layers;   // STRATA_MANIFEST: "path|reason|formats" -> layers (filled only when it is on)
        const bool mf = strata::core::manifest::enabled();
        auto mf_note = [&](const char* path, const std::string& why, int gt, int dt) {
            if (mf) ++mf_layers[std::string(path) + "|" + why + "|gate_up " + strata::gguf_type_name((uint32_t) gt) + ", down " + strata::gguf_type_name((uint32_t) dt)];
        };
        for (int64_t l = 0; on && l < layers; ++l) {
            const int gt = lay.native ? lay.fmt[(size_t) l].gu_type : 42, dt = lay.native ? lay.fmt[(size_t) l].d_type : 42;
            // #420: a tile on every GPU for these shapes (gate+up: 1280 rows, down: N rows), else the FP16 path
            if (!mmq::fits(gt, kFF2) || !mmq::fits(dt, N)) {
                // pf_wmma: a format dq_dispatch takes (IQ1_M, Q4_K/Q5_K/Q6_K/IQ3_S/IQ4_XS/IQ4_NL down) rides the MMQ grouping, computed by the WMMA tiles only
                if (pf_wmma() && lay.native && wmma_down_type(dt, kFF) && strata::kernels::iq_row_bytes(gt, N) > 0) {
                    p.layer[(size_t) l] = 1;
                    p.wmma_only[(size_t) l] = 1;
                    p.any = true;
                    p.gu_max = std::max(p.gu_max, mmq::matrix_bytes(gt, kFF2, N));
                    p.d_max = std::max(p.d_max, mmq::matrix_bytes(dt, N, kFF));
                    mf_note("mmq-grouping, FP16 WMMA tiles", "MMQ has no tile for these formats; STRATA_PF_WMMA=1 computes them on FP16 tensor cores", gt, dt);
                    continue;
                }
                p.fallback = true;
                // the fused path's buffers (Xq, H) exist for it; a chunk it does not take (a small one) keeps the FP16 path
                if (on && lay.native && (fused::native_supported(gt, dt) ||
                    (!lay.fmt[(size_t) l].had_gu && !lay.fmt[(size_t) l].had_d && !lay.fmt[(size_t) l].tail_off && fp8_mxf_prefill_wanted(gt, dt)))) {
                    p.fo[(size_t) l] = 1; p.any = true;
                }
                if (on && !lay.native && fused::enabled()) { p.fo[(size_t) l] = 1; p.any = true; }   // the Strata Q2_0 pack (moe_fused.cu)
                if (mf) {
                    const bool fo = p.fo[(size_t) l] != 0;
                    const std::string why = std::string(!mmq::fits(gt, kFF2) ? "no MMQ tile for the gate/up format on every visible GPU" : "no MMQ tile for the down format on every visible GPU") +
                                            (fo ? "; the native fused kernels take it" : "; the dequantize + FP16 GEMM path takes it");
                    mf_note(fo ? "fused-native" : "fp16-gemm", why, gt, dt);
                }
                continue;
            }
            p.layer[(size_t) l] = 1;
            p.any = true;
            p.gu_max = std::max(p.gu_max, mmq::matrix_bytes(gt, kFF2, N));
            p.d_max = std::max(p.d_max, mmq::matrix_bytes(dt, N, kFF));
            mf_note("mmq", "an MMQ tile exists for both products on every visible GPU", gt, dt);
        }
        if (mf) {
            if (!on) {
                strata::core::manifest::instance().path("prefill", "experts", false,
                    !mmq::built() ? "this build has no MMQ (ggml sources were not available)"
                    : gp100 ? "Tesla P100 (compute capability 6.0): the FP16 path is the default there"
                            : "STRATA_PREFILL_MMQ=0",
                    "the expert products take the FP16 path");
            } else if (layers <= 0) {
                strata::core::manifest::instance().path("prefill", "experts", false, "no expert layout loaded", "");
            }
            for (const auto& [k, n] : mf_layers) {
                const size_t a = k.find('|'), b = k.find('|', a + 1);
                const std::string kind = k.substr(0, a);
                strata::core::manifest::instance().path("prefill", "experts: " + k.substr(b + 1), kind == "mmq" || kind[0] == 'm',
                                                        k.substr(a + 1, b - a - 1), kind + ", " + std::to_string(n) + " layers");
            }
        }
        if (layers > 0) {   // The owner approved this wording (11-13).  One line per process (the plan is made once): the layer counts per path, from the rule functions that pick the path.
            const bool peer_off = strata::prefill::peer_keeps_mmq(strata::mixture_of_experts::peer_portable(), kPfOwnOnlyBuild);   // the walk's own condition (no_peer): false in this build
            const bool entry_on = staged_fo_on();                           // the staged group entry for a fused-only layer below the floor (staged_fo_rule.hpp)
            strata::prefill::OwnOnlySplit big, small;                       // at or above the long-prompt floor, below it
            const bool i8_gated = strata::kernels::native_expert_i8_floor_gated();   // P100 class: the int8 default is for chunks under stream_all_min() only, the FP16 path from it up
            for (int64_t l = 0; l < layers; ++l) {
                const bool fo = p.fo[(size_t) l] != 0 && !peer_off;
                bool i8 = false;                                            // the int8 expert kernels take this layer's formats (the class rule or STRATA_EXPERT_I8, i8_wants_identity's test)
                bool unfolded = true;                                       // no Hadamard fold and no tail: the int8 kernels read neither (i8_l: !had_gu && !had_d && !tail_off)
                bool staged_ok = true;                                      // the staged entry: no fold; a tail only where the fused kernels take the pair (fz_staged: they apply the tail's scales inside)
                if (lay.native) {
                    const auto& f = lay.fmt[(size_t) l];
                    unfolded = !f.tail_off && !f.had_gu && !f.had_d;
                    const bool fp8_ok = !f.had_gu && !f.had_d && !f.tail_off && fp8_mxf_prefill_wanted(f.gu_type, f.d_type);
                    staged_ok = !f.had_gu && !f.had_d && (((!f.tail_off || fo) && fused::native_supported(f.gu_type, f.d_type)) || fp8_ok);
                    if (unfolded)
                        i8 = strata::kernels::native_expert_i8_prompt(strata::kernels::native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff), (int64_t) 1 << 20);
                }
                strata::prefill::own_only_count_layer(big, small, fo, i8, i8_gated, entry_on, staged_ok);
            }
            {   // printed once the share is armed, with the floor in force then (own_only_line_flush)
                std::lock_guard<std::mutex> lk(g_own_line_mu);
                g_own_line.plan(layers, big, small, peer_off);
            }
            own_only_line_flush();
            {   // #6269: a STRATA_DENSE_MMQ left on in a config does nothing here (no MMQ kernels): said once, not left to be tuned
                static const bool dense_mmq_said = [] {
                    const std::string t = strata::prefill::dense_mmq_notice(std::getenv("STRATA_DENSE_MMQ"));
                    if (!t.empty()) std::fprintf(stderr, "%s\n", t.c_str());
                    return true;
                }();
                (void) dense_mmq_said;
            }
            std::string sw;
            for (const std::string& k : own_only_switches()) sw += (sw.empty() ? "" : " ") + k;
            if (mf) strata::core::manifest::instance().path("prefill", "own-only-build", true,
                "this engine was built without llama.cpp's MMQ prompt kernels",
                "switches on by default here (a switch you set is kept): " + (sw.empty() ? std::string("none") : sw));
        }
        // STRATA_MMQ_DIRECT=1: a native layer's resident experts are read in place when the pointer-table MMQ covers
        // both products, gate/up reads nothing past its matrix, the down over-read fits the slot guard, and the blob
        // is exactly [gate | up | down] in MMQ's matrix sizes (the bytes a gather would copy)
        p.direct.assign(p.layer.size(), 0);
        p.d_over.assign(p.layer.size(), 0);
        if (on && lay.native && mmq::direct_mode() == 1) {
            int64_t nd = 0;
            for (int64_t l = 0; l < layers; ++l) {
                if (!p.layer[(size_t) l]) continue;
                const auto& f = lay.fmt[(size_t) l];
                const int gt = f.gu_type, dt = f.d_type;
                if (!mmq::tab_fits(gt, kFF2) || !mmq::tab_fits(dt, N)) continue;
                if (mmq::overread_bytes(gt, N) != 0 || mmq::overread_bytes(dt, kFF) > mmq::kSlotGuard) continue;
                if (f.up_off != mmq::matrix_bytes(gt, kFF2, N) / 2 || f.down_off != 2 * f.up_off) continue;
                if (mmq::matrix_bytes(dt, N, kFF) != f.bytes - f.down_off) continue;
                p.direct[(size_t) l] = 1;
                p.d_over[(size_t) l] = (uint32_t) mmq::overread_bytes(dt, kFF);
                ++nd;
            }
            std::fprintf(stderr, "strata: prompt MMQ reads resident experts in place (STRATA_MMQ_DIRECT=1): %lld of %lld "
                                 "layers\n", (long long) nd, (long long) layers);
            strata::core::manifest::instance().path("prefill", "mmq-direct", nd > 0, nd > 0 ? "STRATA_MMQ_DIRECT=1" : "STRATA_MMQ_DIRECT=1, but no layer is eligible",
                                                    std::to_string(nd) + " of " + std::to_string(layers) + " layers read resident experts in place");
        }
        // the verdict depends only on the layer's formats and the visible GPUs: taken once here, not per chunk
        p.group_sort.assign(p.layer.size(), 0);
        if (on && detail::mmq_group_sort_requested() && !detail::mmq_resident_sort_requested() &&
            !detail::mmq_tier_sort_requested()) {
            int64_t ns = 0;
            for (int64_t l = 0; l < layers; ++l) {
                if (!p.layer[(size_t) l]) continue;
                const int gt = lay.native ? lay.fmt[(size_t) l].gu_type : 42, dt = lay.native ? lay.fmt[(size_t) l].d_type : 42;
                p.group_sort[(size_t) l] = mmq::whole_tiles(gt, kFF2, MMQ_GROUP) && mmq::whole_tiles(dt, N, MMQ_GROUP);
                ns += p.group_sort[(size_t) l];
            }
            std::fprintf(stderr, "strata: prompt MMQ sorts the full expert groups (STRATA_MMQ_GROUP_SORT=1): %lld of %lld "
                                 "layers\n", (long long) ns, (long long) layers);
            strata::core::manifest::instance().path("prefill", "mmq-group-sort", ns > 0, ns > 0 ? "STRATA_MMQ_GROUP_SORT=1" : "STRATA_MMQ_GROUP_SORT=1, but whole tiles are not guaranteed on every GPU",
                                                    std::to_string(ns) + " of " + std::to_string(layers) + " layers");
        }
        if (on && detail::mmq_tier_sort_requested()) {
            int64_t nt = 0;
            for (int64_t l = 0; l < layers; ++l) nt += p.layer[(size_t) l] ? 1 : 0;
            std::fprintf(stderr, "strata: prompt MMQ sorts experts by readiness tier and row count (STRATA_MMQ_TIER_SORT=1): "
                                 "%lld of %lld layers\n", (long long) nt, (long long) layers);
            strata::core::manifest::instance().path("prefill", "mmq-tier-sort", nt > 0, "STRATA_MMQ_TIER_SORT=1",
                                                    std::to_string(nt) + " of " + std::to_string(layers) + " layers");
        }
        return p;
    });
    last_dev = dev;
    last_plan = &plan;
    return *last_plan;
}
// the FP16 buffers (Xs, Hh): the FP16 path's, or pf_wmma's activations and down input
inline bool fp16_bufs(const MmqPlan& mp) { return mp.fallback || pf_wmma(); }
// OWN-I8: does a layer of this layout take the int8 expert groups on this device (the class rule or STRATA_EXPERT_I8=1, and the formats)?  A build without MMQ
// has no MMQ buffers when no layer takes the fused kernels (mmq_plan().any is false); the int8 groups need one row table of theirs (the identity ids_identity),
// which carve and bytes_needed then take on their own.
inline bool i8_wants_identity() {
    const bool on = [] {
        const auto& lay = strata::kernels::cpu::expert_layout();
        if (!lay.native) return false;
        for (const auto& f : lay.fmt) {
            if (f.tail_off || f.had_gu || f.had_d) continue;
            const strata::kernels::NativeExpertLayout L = strata::kernels::native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff);
            if (strata::kernels::native_expert_i8_prompt(L, (int64_t) 1 << 20)) return true;
        }
        return false;
    }();
    return on;
}
// STRATA_PF_GROUP_SCRATCH=1 (opt-in): on a layout whose every layer takes MMQ (no fused experts, no FP16 fallback or pf_wmma), the
// gate/up output, its SwiGLU and its q8_1 copy (GU, H, Hq) hold one expert group's rows instead of the whole chunk's:
// a group's products read them and are done with them before the next group starts, so the products and the bits are
// the ones of the chunk-sized buffers.  ~84 KB a token less, which lets a bigger chunk fit in the slots the prompt
// path borrows (fewer chunks: every streamed expert crosses PCIe fewer times per token).  A group whose rows pass the
// cap runs as sub-ranges of its experts (one expert holds at most T rows: a token routes to an expert once).
inline bool pf_group_scratch() {
    static const bool on = strata::core::pf_alias_group_scratch_opt(
        strata::core::pf_alias_enabled(), std::getenv("STRATA_PF_GROUP_SCRATCH"));
    if (!on) return false;
    // The plan is per device; do not freeze this decision on the first stage of a layer split.
    const bool ok = [] {
        const MmqPlan& mp = mmq_plan();
        const char* why = nullptr;
        if (!mp.any || fp16_bufs(mp)) why = "the prompt path runs the FP16 path or pf_wmma here, not MMQ";   // the FP16 path's or pf_wmma's buffers
        else for (char c : mp.layer) if (!c) { why = "a layer does not take MMQ"; break; }
        if (why == nullptr) for (char c : mp.direct) if (c) { why = "STRATA_MMQ_DIRECT is on for a layer (its guard tables are per whole group)"; break; }   // per whole group
        static std::atomic_flag warned = ATOMIC_FLAG_INIT;
        if (why != nullptr && !warned.test_and_set(std::memory_order_relaxed))
            std::fprintf(stderr, "strata prefill: STRATA_PF_GROUP_SCRATCH=1 is ignored: %s%s", why, "\n");
        return why == nullptr;
    }();
    return ok;
}
// one MMQ product range: experts [a, b) of the layer's order, and its relative bounds' offset in the bounds table
struct MoeRange { int32_t a, b, rel; };
// the rows one group's scratch holds: T (a single expert's most) plus three times a group's average
inline int64_t group_cap_rows(size_t T, int64_t n_expert) {
    // STRATA_PF_GROUP_CAP=<rows> (a test knob, at least T): a smaller cap, so that most groups run as sub-ranges
    static const int64_t forced = [] { const char* v = std::getenv("STRATA_PF_GROUP_CAP"); return v ? (int64_t) std::atoll(v) : 0; }();
    if (forced > 0) return std::max<int64_t>(forced, (int64_t) T);
    const int64_t avg = (int64_t) T * K * MMQ_GROUP / std::max<int64_t>(n_expert, 1);
    return ((int64_t) T + 3 * avg + 63) / 64 * 64;
}
// the bounds table's int32s: the absolute bounds, one relative table per group and, with STRATA_PF_GROUP_SCRATCH, the
// relative tables of the sub-ranges of the groups that pass the cap (at most one per expert, each with an end entry)
inline size_t bounds_ints(int64_t n_expert) {
    return (size_t) (2 * (n_expert + n_expert / MMQ_GROUP + 2)) + (pf_group_scratch() ? (size_t) (3 * n_expert + 64) : 0);
}
// STRATA_PF_HC_REGION (unset: on for compute capability 8.0+ on a card of strata/core/nv8211.hpp; 0 off, 1 on): the hyper-connection read's scratch (xn16, lo, lo16, gated and the BF16x2 low halves) in the
// region the attention half and the MoE half share, as a fourth set: a half's read is done with it before that half's
// set is written, and the fused write at a half's end (gr_write_norm_rs: the next half's xn16) runs after the half's last
// region reader on the same stream.  The same kernels on the same values: the same bits.  ~63 KB a token outside the
// region less (the region already holds more than this set).
inline bool pf_hc_region() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_PF_HC_REGION");
        if (v != nullptr && v[0] != '\0') return std::atoi(v) != 0;
        return strata::core::pf_alias_hc_region_default(strata::core::pf_alias_enabled(), false);
    }();
    return on && !gr_unfused();
}
inline uint64_t hc_set_bytes(size_t T, bool f16_io) {
    Alloc a; a.count_only = true; bool ok = true;
    a.take<uint16_t>(T * (D + (hc_pad() ? XN_PAD : 0)), ok); a.take<float>(T * LR, ok); a.take<uint16_t>(T * LR, ok);
    a.take<float>(T * D, ok);
    if (bf16x2_hc(f16_io)) { a.take<uint16_t>(T * D, ok); a.take<uint16_t>(T * LR, ok); }
    return a.used;
}
// #136 P3: a layout whose chunks run the fused experts (STRATA_PF_FUSED=1, the Q2_0 pack, a streamed chunk of
// stream_all_min() tokens or more).  Its GU, H and Xq hold only the fused path's grouping tables, int8 H and per-token
// int8 activations, and Hq nothing: ~100 KB a token less than MMQ's FP32 GU / H and per-slot q8_1 rows, which is what
// lets a bigger chunk or ring fit in the slots the prompt path borrows.  A last chunk below stream_all_min() still runs
// MMQ in the same buffers, so each keeps MMQ's size for stream_all_min() - 1 tokens.  `src`: the layout streams experts
// (Prefill::init got an ExpertSource; without one no chunk takes the streamed walk, so no chunk is fused).
inline bool fused_layout(size_t T, bool src) {
    return src && fused_ring() && mmq_plan().any && ring_slots(T) > STAGE && (int64_t) T >= stream_all_min();
}
// The MoE buffers MMQ and the fused path share: GU and H in floats, Xq and Hq in bytes.  Without `fused` (the
// default): MMQ's, for T tokens.
// STRATA_PF_P1A=1: once, at the last layer of the first fused prompt chunk, which layers' experts took the P1A kernels (by type pair)
template <class F>
inline void p1a_report(const std::vector<F>& fmt, size_t l, bool took) {
    static std::vector<int> seen;   // per layer: -1 not on the fused path yet, 0 today's kernels, 1 P1A
    static bool said = false;
    if (said || fmt.empty()) return;
    if (seen.empty()) seen.assign(fmt.size(), -1);
    if (l < seen.size() && seen[l] < 0) seen[l] = took ? 1 : 0;
    if (l + 1 != fmt.size()) return;
    said = true;
    const auto name = [](int t) -> std::string {
        switch (t) {
            case 7: return "Q5_1";
            case 8: return "Q8_0";
            case 12: return "Q4_K";
            case 13: return "Q5_K";
            default: return "type " + std::to_string(t);
        }
    };
    std::map<std::string, int> on, off;
    int n_on = 0, n_off = 0, n_unseen = 0;
    for (size_t i = 0; i < fmt.size(); ++i) {
        const std::string pair = name(fmt[i].gu_type) + "/" + name(fmt[i].d_type);
        if (seen[i] == 1) { ++on[pair]; ++n_on; }
        else if (seen[i] == 0) { ++off[pair]; ++n_off; }
        else ++n_unseen;
    }
    const auto list = [](const std::map<std::string, int>& m) {
        std::string s;
        for (const auto& kv : m) s += (s.empty() ? "" : ", ") + kv.first + " " + std::to_string(kv.second);
        return s.empty() ? std::string("none") : s;
    };
    if (n_on == 0) return;   // a pack or chunk with no P1A layer: no line
    std::fprintf(stderr, "strata: prompt experts P1A (STRATA_PF_P1A=1): gate/up + down on the P1A kernels in %d of %zu layers (%s); "
                         "today's kernels in %d (%s); %d not on the fused path in this chunk\n",
                 n_on, fmt.size(), list(on).c_str(), n_off, list(off).c_str(), n_unseen);
}
// STRATA_PF_P1A (gfx1151): some layer of the loaded native pack takes the P1A kernels; only then does H grow to FP16 rows, so a
// pack with no such layer sizes exactly what it did before.  The expert layout is loaded before the first plan (generate.cpp's
// main: expert_layout_load ahead of every bytes_needed and Prefill::init); debug builds check that every sizing sees one answer.
// A smaller H than the P1A kernels need is never written past: experts_native takes them only when the FP16 rows fit in the
// H that Prefill::init carved (H_bytes), and runs today's kernels for that call otherwise.
inline bool p1a_pack() {
    bool any = false;
    if (fused::p1a_wanted() || fused::h11p_wanted()) {
        const strata::kernels::cpu::ExpertLayout& lay = strata::kernels::cpu::expert_layout();
        for (size_t l = 0; lay.native && l < lay.fmt.size() && !any; ++l)
            any = fused::p1a_takes_pair(lay.fmt[l].gu_type, lay.fmt[l].d_type) ||
                  fused::h11p_takes_pair(lay.fmt[l].gu_type, lay.fmt[l].d_type);
    }
#ifndef NDEBUG
    static std::atomic<int> first{-1};   // the first sizing's answer; a later different one = a plan made before the layout was loaded
    int want = -1;
    if (!first.compare_exchange_strong(want, (int) any)) assert(want == (int) any);
#endif
    return any;
}
struct MoeBufs { size_t gu, h, xq, hq; };
// `tail` (>= 0, fused only): the MMQ rows a chunk below the floor may bring, in tokens (a lent layout sized for its
// segment's own last chunk, loan_rules.hpp); -1: stream_all_min() - 1, as the start-up layout.
inline MoeBufs moe_bufs(size_t T, int64_t n_expert, bool fused, int64_t tail = -1) {
    if (!fused && pf_group_scratch()) {   // GU, H, Hq: one group's rows (Xq keeps every row: gate/up reads the layer's)
        const size_t gc = (size_t) group_cap_rows(T, n_expert);
        return {gc * kFF2, gc * kFF, mmq::q8_bytes((int64_t) (T * K), N), mmq::q8_bytes((int64_t) gc, kFF)};
    }
    if (!fused) return {T * K * kFF2, T * K * kFF, mmq::q8_bytes((int64_t) (T * K), N), mmq::q8_bytes((int64_t) (T * K), kFF)};
    const int64_t tail_tokens = tail >= 0 ? std::min<int64_t>(tail, std::max<int64_t>(stream_all_min() - 1, 0)) : stream_all_min() - 1;
    const size_t ts = (size_t) std::min<int64_t>((int64_t) T, tail_tokens);   // MMQ's last small chunk
    // STRATA_PF_P1A=1 (gfx1151 only; on by default on Windows gfx1151) and a pack with P1A layers: H holds FP16 rows (n_ff halves a routed row)
    const size_t h_p1a = p1a_pack() ? (T * K * kFF * 2 + 3) / 4 : 0;
    return {std::max<size_t>(ts * K * kFF2, (fused::group_bytes((int64_t) (T * K), (int) n_expert) + 3) / 4),
            std::max<size_t>(std::max<size_t>(ts * K * kFF, (fused::act_bytes((int64_t) (T * K), kFF) + 3) / 4), h_p1a),
            std::max(mmq::q8_bytes((int64_t) (ts * K), N), fused::act_bytes((int64_t) T, N)),
            mmq::q8_bytes((int64_t) (ts * K), kFF)};
}
inline uint64_t moe_set_bytes(size_t T, int64_t n_expert, bool fused, int64_t tail = -1) {
    const MmqPlan& mp = mmq_plan();
    const MoeBufs mb = moe_bufs(T, n_expert, fused, tail);
    Alloc a; a.count_only = true; bool ok = true;
    a.take<float>(T * n_expert, ok); a.take<float>(T * K, ok); a.take<int32_t>(T * K, ok); a.take<int32_t>(T * K, ok);
    a.take<int32_t>(T * K, ok);
    // the FP16 path's Xs / Hh: in a fused layout the tail below the stream floor only (fp16_rows_rule.hpp), like GU / H / Hq above
    const size_t Tf = (size_t) strata::prefill::fp16_buf_tokens((int64_t) T, fused, stream_all_min());
    if (fp16_bufs(mp)) a.take<uint16_t>(Tf * K * N, ok);
    a.take<float>(mb.gu, ok);
    if (fp16_bufs(mp)) a.take<uint16_t>(Tf * K * kFF, ok);
    a.take<float>(T * K * N, ok); a.take<float>(T * kFF, ok);
    a.take<float>(T * kFF, ok); a.take<uint16_t>(T * kFF, ok); a.take<float>(T * N, ok); a.take<float>(T, ok);
    if (mp.any) {
        a.take<uint8_t>(mb.xq, ok);
        a.take<float>(mb.h, ok);
        a.take<uint8_t>(mb.hq, ok);
        a.take<float>(T * K, ok); a.take<float>(T * K, ok); a.take<float>(MMQ_GROUP * 4, ok);
        a.take<float>(T * K, ok);
        // APR: the rotated copy of `mixed` for the MMQ path (carve's m.Xr) - it must be counted here too, or the MoE
        // set outgrows the region `carve` sizes from this, and `init` fails with "do not fit" at any chunk
        if (strata::kernels::cpu::hadamard_spec().any()) a.take<float>(T * N, ok);
    }
    return a.used;
}
// Layer split: STRATA_PREFILL_HELP=1 lends the idle stage's GPU (opt-in: the helped rows are computed in another MMQ
// grouping and round differently from the default, like STRATA_SPLIT_OWN). Unset or 0: every stage's prompt experts on
// its own GPU, as before.
inline bool split_help_env() {
    static const bool v = [] { const char* e = std::getenv("STRATA_PREFILL_HELP"); return e != nullptr && std::atoi(e) != 0; }();
    return v;
}
// The share of a stage's streamed experts the idle stage's GPU takes for a one-chunk prompt of T tokens (0: none).
// The streamed bytes are the same at any T; the hand-over (the activations there, the rows back) grows with T and is
// paid per layer whatever the share.  Measured on 2x RTX 3090 (UD-Q4_K_XL, PCIe 4.0 x16 each, no P2P), fixed shares
// 0.2 / 0.3 / 0.4 against none: 1.5K tokens 749 / 820 / 908 (none 675), 3K 1335 / 1437 / 1328 (1262), 4K 1622 / 1620 /
// 1440 (1609), 6K 1811 / 1660 / 1471 (2038), 8K 1895 / 1804 / 1663 (2230) - the best share falls with T and from ~4K
// none pays, which this rule follows (0.41 at 1.5K, 0.32 at 3K, off from ~3.3K).
// STRATA_PREFILL_HELP_FRAC sets the share for every T.
inline double split_help_frac(int64_t T) {
    static const double fixed = [] {
        const char* e = std::getenv("STRATA_PREFILL_HELP_FRAC");
        return e ? std::clamp(std::atof(e), 0.0, 1.0) : -1.0;
    }();
    if (fixed >= 0.0) return fixed;
    const double f = std::min(0.45, 0.5 - (double) T / 16384.0);
    return f >= 0.3 ? f : 0.0;
}

// APR: the down projections' sign vectors on the current device (the peer's or the helper's), one per layer,
// resolved once at setup (hadamard_device_signs: a mutex and, the first time on that device, a cudaMalloc) into
// P.had_sh, which a prompt chunk reads directly.  The gate/up signs are not needed there: the primary sends its
// already rotated input (m.Xr).
inline void peer_had_signs(PeerPrefill& P) {
    const auto& lay = strata::kernels::cpu::expert_layout();
    P.had_sh.assign(lay.native ? lay.fmt.size() : 0, nullptr);
    for (size_t l = 0; l < P.had_sh.size(); ++l)
        if (lay.fmt[l].had_d)
            P.had_sh[l] = strata::kernels::hadamard_device_signs(lay.fmt[l].d_signs, (int) lay.fmt[l].n_ff);
}

inline bool peer_layer_i8_ok(int64_t l) {
    const auto& lay = strata::kernels::cpu::expert_layout();
    if (!lay.native || l < 0 || (size_t) l >= lay.fmt.size()) return false;
    const auto& f = lay.fmt[(size_t) l];
    if (f.tail_off || f.had_gu || f.had_d || f.n_embd != N || f.n_ff != kFF) return false;
    const auto L = strata::kernels::native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff);
    return L.up_off == f.up_off && L.down_off == f.down_off && L.bytes == f.bytes &&
           strata::kernels::native_expert_i8_prompt(L, (int64_t) 1 << 20);
}

// --prefill-pipe (opt-in; STRATA_PREFILL_PIPE): a layer split reads a prompt as a pipeline - stage s reads chunk c while
// stage s+1 reads chunk c-1. A stage-chunk costs its layers x (b + a C): a fixed part per chunk (b: the pass over the
// layer's experts - dequantized, or streamed over PCIe where they are not in VRAM) and a part per token (a). The prompt
// then takes about sum_i (b + a C_i) + (S - 1) max_i (b + a C_i) for chunks C_i over S stages: few large or uneven
// chunks keep the later stages waiting (a 10.7K prompt in a 7680 and a 3011 chunk over four GP100 dies: the first
// stage carried 24 of 36 s), many small ones pay b again and again. In units of a that is k r + n + (S - 1)(r + C) for
// k chunks of C tokens (the last one the rest) and r = b/a, so the rule tries every chunk count from the fewest the
// buffers allow, each chunk evened out on the 256-token grid and at least 512, and keeps the cheapest - when it beats
// today's split (chunks of `cap`, the last the rest) by 3%. r differs by an order of magnitude between rigs: ~700 tokens
// on four GP100 dies (every expert in VRAM, slow arithmetic), ~5000 on two RTX 3090 Ti (fast arithmetic, part of the
// experts streamed per chunk), and a wrong r costs (1024 on two RTX 4090: 22-36% slower). The engine neither guesses r
// nor learns it from the prompts it serves - that made a prompt's chunks, and so its output bits, depend on how busy
// the PC happened to be: setup's --calibrate measures it once (tools/calibrate.py) and writes `--prefill-pipe <r>`.
// `--prefill-pipe 1` needs no r: STRATA_PREFILL_EQUAL's rule - today's chunk count evened out, only when today's last
// chunk has stream_all_min() tokens or more.  A chunk that size streams every expert its stage does not hold, a shorter
// one only the experts it routes to: a tail of a few tokens is nearly free, and evening it out would add a full pass
// (two RTX 4090, a prompt 25 tokens past 8192: 25% slower).  --calibrate tries it like the other values.
inline double g_pipe = -1.0;       // --prefill-pipe; < 0: not given (STRATA_PREFILL_PIPE, else 0)
inline double g_pipe_req = -1.0;   // the `pipe=` request key; < 0: none
inline double pipe_value() {
    if (g_pipe_req >= 0.0) return g_pipe_req;
    if (g_pipe >= 0.0) return g_pipe;
    static const double env = [] {
        const char* v = std::getenv("STRATA_PREFILL_PIPE");
        return v != nullptr && v[0] != '\0' ? std::max(0.0, std::atof(v)) : 0.0;
    }();
    return env;
}
// the smallest chunk the rule picks (STRATA_PREFILL_PIPE_FLOOR, on the 256-token grid, 256..4096; default 512)
inline int64_t pipe_floor() {
    static const int64_t f = [] {
        const char* v = std::getenv("STRATA_PREFILL_PIPE_FLOOR");
        const int64_t x = v != nullptr && v[0] != '\0' ? std::atoll(v) : 512;
        return std::clamp<int64_t>((x + 255) / 256 * 256, 256, 4096);
    }();
    return f;
}
// b/a in whole tokens: 0 for none (or NaN), at most 2^20 (llround of an infinity is undefined - `pipe=inf` parses)
inline int64_t ratio_tokens(double ratio) { return ratio > 0.0 ? (int64_t) std::llround(std::min(ratio, 1048576.0)) : 0; }


inline const core::WeightRef* need(const core::LayerView& v, const char* suffix, std::string& err) {
    const core::WeightRef* r = v.get(suffix);
    if (!r) err = v.name(suffix) + " is missing";
    return r;
}

// STRATA_PREFILL_TIMING=1: the prompt path's GPU time by phase.  Events are recorded on the compute stream in order;
// the time between two consecutive marks is charged to the phase of the first, so a gap where the GPU waits (for the
// host's expert grouping, or for an expert's copy) lands on the phase that was waiting.  Events are reused: the marks
// are folded at every MoE layer's host sync, after which all of them have completed.
enum PfPhase { kPfStart, kPfHc, kPfGdn, kPfQsa, kPfQsaIdx, kPfQsaSel, kPfQsaAttn, kPfRouter, kPfHostGroup, kPfGather,
               kPfWaitCopy, kPfDequant, kPfGemmGU, kPfGemmD, kPfCombine, kPfPle, kPfKvStage, kPfGdnConv, kPfGdnRec, kPfGdnOut, kPfHcWrite,
               kPfHcDown, kPfHcUp, kPfHcInj, kPfHcMix, kPfQsaIdxG, kPfQsaPrep,
               kPfCount };
inline const char* const kPfNames[kPfCount] = {"embed+steps", "hc read", "gdn", "qsa proj", "qsa indexer", "qsa select",
                                        "qsa attn", "router+shared", "host grouping", "gather", "wait copy", "dequant",
                                        "gemm gate/up", "gemm down", "combine", "ple", "kv stage", "gdn conv+gates",
                                        "gdn recurrence", "gdn out proj", "hc write", "hc read: down+silu", "hc read: up", "hc read: inject", "hc read: mix", "qsa: indexer gemms", "qsa: norm/rope/kv append/q prep"};
struct PfTimer {
    bool on = std::getenv("STRATA_PREFILL_TIMING") != nullptr;
    std::vector<strata::rt::Event> ev;
    std::vector<int> ph;
    size_t used = 0;
    double ms[kPfCount] = {};
    void mark(int phase, strata::rt::Stream s) {
        if (!on) return;
        // a mark in the phase already running adds nothing to the totals (the gaps are charged to the earlier mark's
        // phase either way), but every event record is a submission of its own under WDDM (~80 us on a 6900 XT,
        // Windows 11): compute() marks "dequant" once per expert, which put ~16 records per MMQ group on the stream
        // and charged the launch gaps they made to "dequant".  The same totals, a fraction of the records.
        if (strata::prefill::timer_mark_repeats(ph.data(), used, phase)) return;
        if (used == ev.size()) {
            strata::rt::Event e = nullptr;
            strata::rt::event_create(&e);
            ev.push_back(e);
            ph.push_back(0);
        }
        ph[used] = phase;
        strata::rt::event_record(ev[used], s);
        ++used;
    }
    // every recorded mark has completed (the stream was synchronized): charge the gaps, keep the last mark
    void fold() {
        if (!on || used < 2) return;
        for (size_t i = 0; i + 1 < used; ++i) {
            float t = 0.0f;
            if (strata::rt::event_elapsed_time(&t, ev[i], ev[i + 1]) == strata::rt::Ok) ms[ph[i]] += t;
        }
        std::swap(ev[0], ev[used - 1]);
        std::swap(ph[0], ph[used - 1]);
        used = 1;
    }
    ~PfTimer() {
        for (strata::rt::Event e : ev) strata::rt::event_destroy(e);
    }
};
struct GdnTimingCtx {
    PfTimer* pt;
    strata::rt::Stream cs;
};
inline void gdn_timing_mark(void* ctx, strata::compute::BlockStage stage) {
    auto* c = (GdnTimingCtx*) ctx;
    const int phase = stage == strata::compute::BlockStage::Conv       ? kPfGdnConv
                      : stage == strata::compute::BlockStage::Recurrence ? kPfGdnRec
                                                                        : kPfGdnOut;
    c->pt->mark(phase, c->cs);
}
struct QsaTimingCtx {
    PfTimer* pt;
    strata::rt::Stream cs;
};
inline void qsa_timing_mark(void* ctx, strata::compute::BlockStage stage) {
    auto* c = (QsaTimingCtx*) ctx;
    int phase = kPfQsa;
    switch (stage) {
    case strata::compute::BlockStage::KvStage: phase = kPfKvStage; break;
    case strata::compute::BlockStage::QsaIdx: phase = kPfQsaIdx; break;
    case strata::compute::BlockStage::QsaSel: phase = kPfQsaSel; break;
    case strata::compute::BlockStage::QsaAttn: phase = kPfQsaAttn; break;
    default: phase = kPfQsa; break;
    }
    c->pt->mark(phase, c->cs);
}
// multi-GPU: the peer's own timeline (STRATA_PREFILL_TIMING): marks on the peer stream, folded with the primary's
enum PePhase { kPeIdle, kPeMoeIn, kPeMoeGemm, kPeMoeOut, kPeCount };
inline const char* const kPeNames[kPeCount] = {"idle", "moe in", "moe gemm", "moe out"};
struct PeTimer {
    bool on = std::getenv("STRATA_PREFILL_TIMING") != nullptr;
    int dev = -1;
    std::vector<strata::rt::Event> ev;
    std::vector<int> ph;
    size_t used = 0;
    double ms[kPeCount] = {};
    void mark(int phase, strata::rt::Stream s) {   // the peer device is current
        if (!on) return;
        if (used == ev.size()) {
            strata::rt::Event e = nullptr;
            strata::rt::event_create(&e);
            ev.push_back(e);
            ph.push_back(0);
        }
        ph[used] = phase;
        strata::rt::event_record(ev[used], s);
        ++used;
    }
    void fold() {   // every mark has completed
        if (!on || used < 2) return;
        for (size_t i = 0; i + 1 < used; ++i) {
            float t = 0.0f;
            if (strata::rt::event_elapsed_time(&t, ev[i], ev[i + 1]) == strata::rt::Ok) ms[ph[i]] += t;
        }
        std::swap(ev[0], ev[used - 1]);
        std::swap(ph[0], ph[used - 1]);
        used = 1;
    }
    ~PeTimer() {
        if (dev < 0) return;
        int prev = 0;
        strata::rt::get_device(&prev);
        strata::rt::set_device(dev);
        for (strata::rt::Event e : ev) strata::rt::event_destroy(e);
        strata::rt::set_device(prev);
    }
};

// ---- KVA (STRATA_KVA, research): the capture and oracle taps of the late layers' block inputs ---------------
//
// A capture run writes, for every layer at or after the split and every chunk, the chunk's multi-stream residual
// R [T, hc*n_embd] as it ENTERS the layer - exactly the vector a projector would have to produce.  One file per
// layer (`L<layer>.bin`), rows in position order, bf16 (fp32 with STRATA_KVA_CAPTURE_FP32, for parity runs): a
// reader seeks straight to a position.  The oracle mode replays such a file in place of a projector, which is how
// the state-only path is checked against the full one before any weights are fitted.
struct KvaTap {
    std::string dir;
    bool fp32 = false;
    std::vector<std::FILE*> f;      // one per layer, opened on first use
    std::vector<int64_t> next_pos;  // where the next record must start (0: nothing written yet)
    std::vector<float> host;        // one chunk's rows, fp32
    std::vector<uint16_t> bf;       // their bf16 image
    std::string err;

    bool open(const std::string& d, bool is_fp32) {
        dir = d;
        fp32 = is_fp32;
        f.assign(128, nullptr);
        next_pos.assign(128, 0);
        return true;
    }
    void close() {
        for (std::FILE*& p : f) { if (p != nullptr) std::fclose(p); p = nullptr; }
    }
    /// A new cold read starts: a capture file holds one prompt's rows, so every layer starts over.
    void begin_prompt() {
        close();
        if (next_pos.empty()) next_pos.assign(f.size(), 0);
        for (int64_t& p : next_pos) p = 0;
    }
    std::string path(int64_t layer) const { return dir + "/L" + std::to_string((long long) layer) + ".bin"; }

    /// The chunk's rows of `layer` from the device residual `R` - a capture.
    bool write(int64_t layer, const float* R, int64_t T, int64_t p0, int64_t D, strata::rt::Stream cs) {
        if (layer < 0 || layer >= (int64_t) f.size()) { err = "kva capture: layer out of range"; return false; }
        if (next_pos[(size_t) layer] != p0) {
            err = "kva capture: layer " + std::to_string((long long) layer) + " expects position " +
                  std::to_string((long long) next_pos[(size_t) layer]) + ", got " + std::to_string((long long) p0) +
                  " (a capture needs one cold, in-order read)";
            return false;
        }
        host.resize((size_t) T * D);
        if (strata::rt::memcpy_async(host.data(), R, (size_t) T * D * 4, strata::rt::CopyDeviceToHost, cs) != strata::rt::Ok ||
            strata::rt::stream_sync(cs) != strata::rt::Ok) {
            err = "kva capture: the residual copy failed";
            return false;
        }
        std::FILE*& p = f[(size_t) layer];
        if (p == nullptr) {
            p = std::fopen(path(layer).c_str(), "wb");
            if (p == nullptr) { err = "kva capture: cannot write " + path(layer); return false; }
        }
        if (fp32) {
            std::fwrite(host.data(), 4, (size_t) T * D, p);
        } else {
            bf.resize((size_t) T * D);
            for (size_t i = 0; i < bf.size(); ++i) {   // round to nearest even, as STRATA_PREFILL_DUMP_R_ALL does
                uint32_t u;
                std::memcpy(&u, &host[i], 4);
                u += 0x7fffu + ((u >> 16) & 1u);
                bf[i] = (uint16_t) (u >> 16);
            }
            std::fwrite(bf.data(), 2, bf.size(), p);
        }
        std::fflush(p);
        next_pos[(size_t) layer] = p0 + T;
        return true;
    }

    /// The chunk's rows of `layer` into the device residual `R` - an oracle replay.
    bool read(int64_t layer, float* R, int64_t T, int64_t p0, int64_t D, strata::rt::Stream cs) {
        if (layer < 0 || layer >= (int64_t) f.size()) { err = "kva oracle: layer out of range"; return false; }
        std::FILE*& p = f[(size_t) layer];
        if (p == nullptr) {
            p = std::fopen(path(layer).c_str(), "rb");
            if (p == nullptr) { err = "kva oracle: cannot read " + path(layer); return false; }
        }
        const int64_t n = T * D;
        const int64_t esz = fp32 ? 4 : 2;
        const long long off = (long long) ((int64_t) p0 * D * esz);
        const bool seek_ok = fseeko(p, (off_t) off, SEEK_SET) == 0;
        if (!seek_ok) { err = "kva oracle: cannot seek " + path(layer); return false; }
        host.resize((size_t) n);
        if (fp32) {
            const size_t got = std::fread(host.data(), 4, (size_t) n, p);
            if (got != (size_t) n) {
                err = "kva oracle: short read of " + path(layer) + " at position " + std::to_string((long long) p0) +
                      ": wanted " + std::to_string((long long) n) + " values, got " + std::to_string((long long) got);
                return false;
            }
        } else {
            bf.resize((size_t) n);
            const size_t got = std::fread(bf.data(), 2, (size_t) n, p);
            if (got != (size_t) n) {
                err = "kva oracle: short read of " + path(layer) + " at position " + std::to_string((long long) p0) +
                      ": wanted " + std::to_string((long long) n) + " values, got " + std::to_string((long long) got);
                return false;
            }
            for (size_t i = 0; i < bf.size(); ++i) {   // bf16 -> fp32: the top half, exactly
                const uint32_t u = (uint32_t) bf[i] << 16;
                std::memcpy(&host[i], &u, 4);
            }
        }
        if (strata::rt::memcpy_async(R, host.data(), (size_t) n * 4, strata::rt::CopyHostToDevice, cs) != strata::rt::Ok) {
            err = "kva oracle: the upload failed";
            return false;
        }
        return true;
    }
};

}  // namespace prefill_detail
using namespace prefill_detail;

namespace prefill_detail {
inline const char* lm_env_text() {   // STRATA_PREFILL_LAYER_MAJOR as set (nullptr: unset); the rule for unset is strata::prefill_layer_major_default
    static const char* const e = std::getenv("STRATA_PREFILL_LAYER_MAJOR");
    return e;
}
inline bool lm_env_explicit() { const char* e = lm_env_text(); return e != nullptr && e[0] != '\0'; }

inline bool lm_force_env() {   // STRATA_PREFILL_LM_FORCE=1 (research): the layer-major walk even for a prompt under two chunks (the identity reference of a multi-prompt read)
    static const bool v = [] { const char* e = std::getenv("STRATA_PREFILL_LM_FORCE"); return e != nullptr && e[0] == '1'; }();
    return v;
}

inline bool lm_even_env() {   // even super-chunks (STRATA_PREFILL_LM_EVEN=0: the largest that fits, then the rest)
    static const bool v = [] { const char* e = std::getenv("STRATA_PREFILL_LM_EVEN"); return !(e && e[0] == '0'); }();
    return v;
}

inline int64_t lm_tokens_env() {   // the super-chunk's target size (0: the default)
    static const int64_t v = [] { const char* e = std::getenv("STRATA_PREFILL_LM_TOKENS"); return e ? (int64_t) std::atoll(e) : (int64_t) 0; }();
    return v;
}
inline int lm_r_env() {            // 0 auto, 1 vram, 2 host
    static const int v = [] {
        const char* e = std::getenv("STRATA_PREFILL_LM_R");
        if (!e) return 0;
        const std::string s(e);
        return s == "vram" ? 1 : s == "host" ? 2 : 0;
    }();
    return v;
}
// VRAM left free while a prompt runs (the verify windows, the driver): 96 MiB when STRATA_PREFILL_LAYER_MAJOR=1 asked for the walk, 192 MiB when
// it is on by default (super-chunk buffers are freed via lm_release() right after prefill, before verify graph capture)
inline int64_t lm_margin_bytes(bool by_default) {
    static const int64_t explicit_v = [] {
        const char* e = std::getenv("STRATA_PREFILL_LM_MARGIN_MIB");
        return e ? (int64_t) std::atoll(e) << 20 : (int64_t) -1;
    }();
    return explicit_v >= 0 ? explicit_v : (int64_t) (by_default ? 192 : 96) << 20;
}
constexpr int64_t kLmDefaultTokens = 8192;
// the super-chunk target when the walk is on by default and STRATA_PREFILL_LM_TOKENS is not set: the size measured (2x RTX A4000, 32K prompts)
constexpr int64_t kLmDefaultOnTokens = 32768;
// the device tables of one layer, in int32s: row_tok (rows) | bounds (2 E) | u_tok (rows) | u_off (rows + E) |
// u_rows (rows) | u_w (rows), E = the most entries a layer can split into
inline int64_t lm_entries_max(int64_t rows, int64_t G) { return NE + rows / std::max<int64_t>(G, 1) + 2; }
inline int64_t lm_table_ints(int64_t rows, int64_t G) { return 5 * rows + 3 * lm_entries_max(rows, G); }
inline uint64_t lm_dev_bytes_calc(int64_t s, int64_t T, int64_t G, bool r_dev, bool fz, bool q4s = false) {
    const uint64_t per = (uint64_t) (2 * N + HC + 2 * K) * 4 + (uint64_t) N * 2 + (r_dev ? (uint64_t) D * 4 : 0) +
                         (q4s ? (uint64_t) N * 4 : 0);
    return (uint64_t) s * per + (uint64_t) lm_table_ints(s * K, G) * 4 + 4096 +
           (r_dev ? 0 : (uint64_t) T * D * 4 + 256) + (fz ? (uint64_t) fused::act_bytes(s, N) + 256 : 0) +
           (q4s ? 256 : 0);
}
// The walk's groups of layer l on the fused int8 kernels (P4-SMALL): one launch pair per gathered group (fused::group_bounds from the group's
// bounds, experts_native on the experts where they are, the rows' tokens from row_tok) in place of MMQ's quantize, gate/up, SwiGLU,
// quantize and down.  A native layer MMQ takes in the walk, whose formats the kernels cover on this device (native_supported: the card
// rule and the formats), not a Hadamard-folded or NVFP4 one (lm_prepare declines those anyway).  The walk's MMQ buffers hold what it
// needs: the tables in GU, the int8 H in H, the down rows in Dm; the per-token int8 rows are the super-chunk's own (LmBufs::xa).  CUDA
// (the HIP walk is opt-in and not measured with it); not with STRATA_PF_GROUP_SCRATCH's one-group GU / H.
inline bool lm_fused_layer(int64_t l, bool group_scratch) {
    (void) l; (void) group_scratch;
    return false;
}

}  // namespace prefill_detail
using namespace prefill_detail;

}  // namespace strata::prefill
