// src/program/generate_internal.hpp - generate.cpp 拆分出的共享 helper / 类型 / 全局声明（内部头）。
#pragma once
#include "strata/platform/runtime.hpp"
#include "strata/ace/kernel_refs.hpp"
#include "strata/quant/host_blocks.hpp"
#include "../modules/qwen4/prefill/terminal.hpp"
#include "strata/artifact/pack_file.hpp"
#include "strata/model/model.hpp"
#include "strata/core/dispatch_stats.hpp"
#include "strata/core/logit_bias.hpp"
#include "strata/core/tap_plan.hpp"
#include "../comm/split_dflash2.hpp"
// src/program/generate.cpp - P2.S6: `strata generate`.
//
// THE DRIVER, and the first program in this project that answers a question.  Everything below it is a
// component; this is the thing that composes them into a token:
//
//     embed_row(token)  ->  48 captured layer graphs (the CPU expert pool behind the doorbell)  ->
//     lm_head(R)        ->  sample        ->  embed_row(next)  ->  ...
//
// WHAT IT IS NOT.  There is no tokenizer here.  `pack/full/tokenizer/` and `tools/strata_tokenizer.py` exist,
// and a C++ BPE is Phase 1's deliverable rather than this program's, so the prompt arrives as IDS via
// `--tokens`.  That is not a placeholder: it is exactly what Gate C1 needs, because C1 compares logits against
// llama.cpp on the SAME ids, and a tokenizer on only one side of that comparison is a second variable.
//
// AND IT IS PHASE 2, so hit rate is `h = 0` and the number it prints is slow on purpose
// (`phase-2-correct-engine.md:5-9`).  What it is FOR is the honest tok/s figure and the logit dump.

#include "strata/platform/memory.hpp"
#include "strata/platform/numa_balancing.hpp"
#include "strata/core/win_hip_risky.hpp"
#include "strata/platform/io_priority.hpp"
#include "strata/core/adapt_async_default.hpp"
#include "strata/core/async_promo.hpp"
#include "strata/core/arch_defaults.hpp"
#include "strata/core/r9700_q4_pf.hpp"
#include "strata/core/kqp_parallel.hpp"
#include "strata/core/prompt_checkpoint_grid.hpp"
#include "strata/core/reader_room.hpp"
#include "strata/core/residency_trim.hpp"
#include "strata/core/kfd_settle.hpp"
#include "strata/core/kfd_quiet.hpp"
#include "strata/core/kpack_path.hpp"
#include "strata/core/volta_forever.hpp"
#include "strata/core/device_error_exit.hpp"
#include "strata/kernels/fused_gr.hpp"   // fused_gr_check, called early on an integrated gfx11 (kfd_quiet.hpp, LOAD)
#include "strata/core/page_cache_drop.hpp"
#include "strata/core/gfx11_extra.hpp"
#include "strata/core/rdna23_opt.hpp"
#include "strata/core/gfx12_chunk.hpp"
#include "strata/core/nv_chunk.hpp"
#include "strata/core/device_hits_plan.hpp"
#include "strata/core/nv_defaults.hpp"
#include "strata/core/watchdog_limits.hpp"
#include "strata/core/adapt_coverage_rules.hpp"
#include "strata/core/low_vram_rules.hpp"
#include "strata/core/cpu_moe_pool.hpp"
#include "strata/core/kqp_switches.hpp"
#include "strata/core/slot_drafter_fit.hpp"
#include "strata/core/repeatable_mode.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/core/batch_telemetry.hpp"
#include "strata/core/batch_wide_groups.hpp"
#include "strata/core/dispatch_stats.hpp"
#include "strata/core/swarm_mtp.hpp"
#include "strata/core/dma_batch.hpp"
#include "strata/program/adaptive_range.hpp"
#include "strata/core/run_manifest.hpp"
#include "strata/core/device.hpp"
#include "strata/core/remote_expert_opt.hpp"
#include "strata/core/expert_cache.hpp"
#include "strata/core/expert_nibble.hpp"
#include "strata/core/conversation_snapshot.hpp"
#include "strata/core/lookup_default.hpp"
#include "strata/core/serve_stop_bound.hpp"
#include "strata/core/conversation_file.hpp"
#include "strata/core/session_save_reclaim.hpp"
#include "strata/core/conversation_memory.hpp"
#include "strata/core/conversation_spill.hpp"
#include "strata/core/park_pool_policy.hpp"
#include "strata/core/auto_cache.hpp"
#include "strata/core/ple_residency.hpp"
#include "strata/core/resident_ram_copy.hpp"
#include "strata/core/defaults_026.hpp"
#include "strata/core/coupled_draft.hpp"
#include "strata/core/mtp_slim.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/core/foresight_swap.hpp"
#include "strata/core/pinned.hpp"
#include "strata/core/pin_budget.hpp"
#include "strata/core/uma_cache.hpp"
#include "strata/core/remote_experts.hpp"
#include "strata/core/device_policy.hpp"
#include "strata/core/placement_table.hpp"
#include "strata/core/peer_helper.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/peer_autonomous_policy.hpp"
#include "strata/core/peer_experts.hpp"
#include "strata/core/layer.hpp"
#include "strata/core/qwen4_blocks.hpp"
#include "strata/core/q4_opt.hpp"
#include "strata/core/halo_q4.hpp"
#include "strata/core/kqp_amd.hpp"
#include "strata/core/kv_grow_rules.hpp"
#include "strata/core/slot_gdn_vmm.hpp"
#include "strata/core/slot_kv_vmm.hpp"
#include "strata/core/co_read.hpp"
#include "strata/program/slot_slim.hpp"
#include "strata/core/layout.hpp"
#include "strata/core/session.hpp"
#include "strata/core/weights.hpp"
#include "strata/memory/weight_store.hpp"
#include "strata/memory/workspace.hpp"
#include "strata/core/pf_alias.hpp"
#include "strata/prefill/moe_fp4_tc.hpp"
#include "strata/quant/nvfp4_recipe.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/host/expert.hpp"
#include "strata/host/pool.hpp"
#include "strata/host/card_node.hpp"
#include "strata/host/numa_pool.hpp"
#include "strata/platform/home_cpus.hpp"
#include "strata/platform/aux_cpus.hpp"
#include "strata/host/expert_layout.hpp"
#include "strata/host/hadamard.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/s2_expert_grouped.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/shared_expert.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/native_gdn.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/mrope.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_fp8.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/core/native_head.hpp"
#include "strata/core/spill_gate.hpp"
#include "strata/core/pcie_share_rule.hpp"
#include "strata/core/verify.hpp"
#include "strata/core/r9700_q4.hpp"
#include "strata/core/mtp.hpp"
#include "strata/core/mtp_indirect_contract.hpp"
#include "strata/core/gated_proposal.hpp"
#include "strata/core/dflash2.hpp"
#include "strata/core/r9700_q4_draft.hpp"
#include "strata/core/draft_cap.hpp"
#include "strata/kernels/r9700_suffix_sam.hpp"
#include "strata/prefill/gemm.hpp"
#include "strata/prefill/suffix_batch.hpp"
#include "strata/prefill/kva.hpp"
#include "strata/prefill/kva_floor.hpp"
#include "strata/prefill/prefill.hpp"
#include "strata/compute/plan.hpp"
#include "strata/prefill/pf_fused_override.hpp"
#include "strata/prefill/own_only_switches.hpp"
#include "strata/prefill/gp100_prompt_default.hpp"
#include "strata/core/sm120_series.hpp"
#include "strata/core/native_dense.hpp"
#include "strata/program/adapt_decay.hpp"
#include "strata/program/batch_direct_slot.hpp"
#include "strata/core/reference_placement.hpp"
#include "strata/program/batch_read.hpp"
#include "prefill_yield.hpp"   // STRATA_PREFILL_YIELD_TOKENS (header-only rules)
#include "strata/core/green_ctx.hpp"
#include "strata/program/cuda_stack.hpp"
#include "strata/program/logits_selection.hpp"
#include "strata/program/conv_cache.hpp"
#include "strata/program/checkpoint_budget.hpp"
#include "strata/program/split_rules.hpp"
#include "strata/program/stage_reserve.hpp"
#include "strata/program/split_walk.hpp"
#include "strata/program/gpu_report.hpp"
#include "strata/program/kv_stream_telemetry.hpp"
#include "strata/prefill/loan_rules.hpp"
#include "strata/prefill/fit_out_rule.hpp"
#include "strata/prefill/equal_cut_rule.hpp"
#include "strata/prefill/share_rules.hpp"
#include "strata/platform/host_limits.hpp"
#include "strata/program/split_ring.hpp"
#include "strata/program/batch_window_planner.hpp"
#include "strata/program/prefill_plan.hpp"
#include "strata/program/draft_kv_plan.hpp"
#include "strata/program/message_boundary.hpp"
#include "strata/program/reply_branch.hpp"
#include "strata/spec/draft_policy.hpp"
#include "strata/spec/draft_vocab.hpp"
#include "strata/spec/window_rule.hpp"
#include "strata/spec/ubtree.hpp"
#include "strata/spec/draft_controller.hpp"
#include "strata/spec/draft_adapter.hpp"
#include "strata/program/runtime_config.hpp"
#include "strata/spec/draft_source.hpp"
#include "strata/execution/plan.hpp"
#include "strata/spec/linear_draft_plan.hpp"
#include "strata/spec/draft_ledger.hpp"
#include "strata/spec/suffix_drafter.hpp"
#include "strata/spec/bw_deep_spec.hpp"
#include "strata/spec/draft_copy.hpp"
#include "strata/spec/pack_bpe_codec.hpp"
#include "strata/spec/spec_start.hpp"
#include "strata/program/bdone_drafts.hpp"
#include "strata/core/batch_rows.hpp"
#include "strata/program/batch_groups.hpp"
#include "strata/program/kve3_auto.hpp"
#include "strata/program/kv_auto_spill.hpp"
#include "strata/program/par_counters.hpp"
#include <execinfo.h>
#include <fcntl.h>
#include <signal.h>
#include <unistd.h>
#include "strata/program/pipe_probe.hpp"
#include "strata/kernels/cvec.hpp"
#include "strata/kernels/loop_adapter.hpp"
#include "strata/core/progress.hpp"
#include "strata/core/stream_watch.hpp"
#include "strata/core/gpu_pause_time.hpp"
#include "strata/core/vram_request_notice.hpp"
#include "strata/core/device.hpp"
#include "strata/core/emulate.hpp"
#ifndef NOMINMAX
#define NOMINMAX   // gguf_reader.hpp includes windows.h
#endif
#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/family_layout.hpp"
#include <unistd.h>
#include <cerrno>
#include <sys/stat.h>
#include <sys/sysmacros.h>

#include <array>
#include <chrono>
#include <algorithm>
#include <memory>
#include <iostream>
#include <functional>
#include <future>
#include <thread>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <map>
#include <mutex>
#include <optional>
#include <new>
#include <charconv>
#include <cmath>
#include <limits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include "strata/core/token_mask.hpp"
#include <fstream>
#include <sstream>
#include <exception>
#include <stdexcept>
#include <string>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#define PEER_HELPER_BIN_ENV "STRATA_CUDA_HELPER_BIN"
#define PEER_HELPER_PACK_ENV "STRATA_CUDA_HELPER_PACK"
#define PEER_HELPER_NATIVE_ENV "STRATA_CUDA_HELPER_NATIVE"
#define PEER_HELPER_PLE_ENV "STRATA_CUDA_HELPER_PLE"
#define PEER_HELPER_PLE_GGUF_ENV "STRATA_CUDA_HELPER_PLE_GGUF"
#define PEER_HELPER_BINARY "strata-cuda-helper"

namespace strata::program::generate_detail {
using DraftControl = strata::spec::DraftController;
using DraftReady = DraftControl::Readiness;
// REVIEW-NV M3: the engine's main card takes the #8211 drafting / batching defaults (a CUDA card of the strata/core/nv8211.hpp table).  Set once at
// start; false on HIP, Metal and SYCL, which keep the 0.1.75.1 defaults (STRATA_SUFFIX_SHADOW, STRATA_BATCH_WIDE_DF2, STRATA_BATCH_ASYNC_COMMIT,
// STRATA_SOLO_DF2_DEFER, the pipelined-groups MTP rows and the suffix index; each switch still wins in both directions).
inline bool g_nv8211_main = false;

// STRATA_DF2_TAP_DUMP=FILE (research, off by default): every prompt tap batch the DFlash2 context takes is appended to FILE as
// int64 pos0, int64 rows, then rows x floats_per_row float32 (the tap rows [rows][taps][n_embd]), for the layer-major / chunk-major
// equivalence test (DF-08).  Nothing runs without the variable.
void df2_tap_dump(const float* dev, int64_t rows, int64_t pos0, int64_t floats_per_row) ;

// STRATA_R9700_TEACHER_DUMP=<dir> (offline training data collection only, strictly OFF unless env var is set):
// Writes one compact binary file per serve request (<dir>/req_<idx>.tbin) containing BF16 block-input taps,
// prompt tokens, teacher greedy outputs, top-16 teacher logits, and layer-39 QSA selected positions.
struct R9700TeacherDumper {
    std::string dir;
    std::FILE* f = nullptr;
    int req_idx = 0;
    int n_taps = 5;
    int n_embd = 2048;
    std::vector<float> h_tap;
    std::vector<uint16_t> h_bf16;
    std::vector<float> h_logits;
    std::vector<int32_t> h_sel;
    std::vector<int32_t> ord;

    void init(int nt, int ne) {
        const char* e = ::strata::program::RuntimeConfig::value("STRATA_R9700_TEACHER_DUMP");
        if (e && e[0]) {
            dir = e;
            n_taps = nt;
            n_embd = ne;
            std::filesystem::create_directories(dir);
        }
    }
    bool active() const { return !dir.empty(); }
    static uint16_t f32_to_bf16(float v) {
        uint32_t u;
        std::memcpy(&u, &v, 4);
        if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t) ((u >> 16) | 0x0040u);
        return (uint16_t) ((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
    }
    void begin_request(const int64_t* ids, int64_t n) {
        if (!active()) return;
        end_request();
        char path[512];
        std::snprintf(path, sizeof path, "%s/req_%04d.tbin", dir.c_str(), req_idx++);
        f = std::fopen(path, "wb");
        if (!f) return;
        const char magic[4] = {'R', '9', 'T', 'D'};
        const int32_t hdr[5] = {1, (int32_t) n, n_taps, n_embd, 16};
        std::fwrite(magic, 1, 4, f);
        std::fwrite(hdr, sizeof(int32_t), 5, f);
        std::vector<int32_t> p32((size_t) n);
        for (int64_t i = 0; i < n; ++i) p32[(size_t) i] = (int32_t) ids[i];
        std::fwrite(p32.data(), sizeof(int32_t), (size_t) n, f);
    }
    void write_ctx_taps(const float* dev_taps, int64_t rows, int64_t pos0, int stride) {
        if (!f || rows <= 0) return;
        const size_t row_f = (size_t) n_taps * (size_t) n_embd;
        h_tap.resize((size_t) rows * row_f);
        if (strata::rt::memcpy(h_tap.data(), dev_taps, h_tap.size() * sizeof(float), strata::rt::CopyDeviceToHost) != strata::rt::Ok) return;
        h_bf16.resize(row_f);
        for (int64_t r = 0; r < rows; ++r) {
            const float* src = h_tap.data() + (size_t) r * row_f;
            for (size_t j = 0; j < row_f; ++j) h_bf16[j] = f32_to_bf16(src[j]);
            const int32_t rec[2] = {1, (int32_t) (pos0 + r * stride)};
            std::fwrite(rec, sizeof(int32_t), 2, f);
            std::fwrite(h_bf16.data(), sizeof(uint16_t), row_f, f);
        }
    }
    void write_decode_step(const strata::core::Verifier& ver, int row_idx, int64_t pos, int32_t in_tok, int32_t out_tok,
                           const float* tap_row_dev) {
        if (!f || tap_row_dev == nullptr) return;
        const size_t row_f = (size_t) n_taps * (size_t) n_embd;
        h_tap.resize(row_f);
        if (strata::rt::memcpy(h_tap.data(), tap_row_dev, row_f * sizeof(float), strata::rt::CopyDeviceToHost) != strata::rt::Ok) return;
        h_bf16.resize(row_f);
        for (size_t j = 0; j < row_f; ++j) h_bf16[j] = f32_to_bf16(h_tap[j]);
        const int64_t V = ver.vocab();
        h_logits.resize((size_t) V);
        int32_t top_id[16] = {};
        float top_val[16] = {};
        if (ver.copy_logits(row_idx, h_logits.data())) {
            if (ord.size() != (size_t) V) {
                ord.resize((size_t) V);
                for (int64_t v = 0; v < V; ++v) ord[(size_t) v] = (int32_t) v;
            }
            std::partial_sort(ord.begin(), ord.begin() + 16, ord.end(),
                              [&](int32_t a, int32_t b) { return h_logits[(size_t) a] > h_logits[(size_t) b]; });
            for (int k = 0; k < 16; ++k) { top_id[k] = ord[(size_t) k]; top_val[k] = h_logits[(size_t) top_id[k]]; }
        }
        int32_t n_sel = 0;
        const int32_t* d_sel = ver.qsa_sel_dev();
        const int64_t sc = ver.qsa_sel_cap();
        std::vector<int32_t> long_sel;
        if (d_sel != nullptr && sc > 0 && pos > 1024) {
            h_sel.resize((size_t) sc);
            if (strata::rt::memcpy(h_sel.data(), d_sel + (size_t) row_idx * (size_t) sc, (size_t) sc * sizeof(int32_t), strata::rt::CopyDeviceToHost) == strata::rt::Ok) {
                long_sel.reserve(512);
                const int32_t lim = (int32_t) (pos - 1024);
                int32_t last = -1;
                for (int64_t i = 0; i < sc && long_sel.size() < 512; ++i) {
                    const int32_t sp = h_sel[(size_t) i];
                    if (sp >= 0 && sp < lim && sp != last) { long_sel.push_back(sp); last = sp; }
                }
                n_sel = (int32_t) long_sel.size();
            }
        }
        const int32_t rec[5] = {2, (int32_t) pos, in_tok, out_tok, n_sel};
        std::fwrite(rec, sizeof(int32_t), 5, f);
        std::fwrite(top_id, sizeof(int32_t), 16, f);
        std::fwrite(top_val, sizeof(float), 16, f);
        if (n_sel > 0) std::fwrite(long_sel.data(), sizeof(int32_t), (size_t) n_sel, f);
        std::fwrite(h_bf16.data(), sizeof(uint16_t), row_f, f);
    }
    void end_request() {
        if (f) { std::fclose(f); f = nullptr; }
    }
    ~R9700TeacherDumper() { end_request(); }
};

// logprobs=K / allowed=...: one `LP` line for the token just emitted, from `ver`'s head
// logits for the window row it came from (before sampling, penalties and temperature).
// Format matches the SYCL port's LP line so one server-side reader serves both.
// Called only when the request asked (`req_logprobs >= 0`): a request without logprobs never reaches it, so the
// default path does no work for this and prints exactly what it printed before.
void print_lp_line(const std::vector<float>& row, int32_t token, int k,
                          const std::vector<int32_t>& allowed) ;

namespace nib = strata::core::nibble;
// llama.cpp's MMQ prompt kernels are in this build (STRATA_PREFILL_MMQ, defined on strata_prefill only): the start-up lines that name them ask
[[maybe_unused]] constexpr bool kMmqBuilt = false;
// Windows' WDDM driver model: native Windows, or WSL2 (its GPU goes through /dev/dxg to the Windows driver).  There,
// pinning a large arena into two CUDA contexts leaves WDDM refusing every later allocation (the 5080 + 3090 rig);
// a Linux driver has no such limit (#253: the 8 GiB cap cost a 4090 + 3060 split 3x of its prompt speed).
bool under_wddm() ;

// #620 #486: " (N MiB of M MiB VRAM free on this GPU)" for an allocation's failure message (clears the error first)
// How many cache slots a prompt-path loan leaves behind (128 on a card with room; a card too short for that lends against 16, see the cache sizing).
inline int64_t g_lend_keep = 128;

// The expert layout is Q4S (a .strata tier's experts read in place, the "sk" layout).  `ExpertLayout::sk` exists only in a build with Q4S
// (STRATA_HAVE_Q4S: the CUDA / HIP q4_lite shape and the SYCL engine); a Metal, CPU-only or Flash-Next build has no Q4S layout.
bool q4s_layout() ;



// May a start short of VRAM be moved off the GPU (strata/core/spill_gate.hpp)?  A discrete card only: not Metal, not an integrated GPU (Strix Halo and the other APUs share the host's RAM).
bool spill_discrete_gpu() ;

std::string vram_free_note() ;

// The plain reason for an out-of-memory in the loads that follow the request slots' sessions (the draft layer, the native head): with --batch N
// those N sessions came out of the card before the cache was sized, and a card that is short for them has nothing left for these.
std::string vram_batch_hint(const std::string& err, int batch) ;

// STRATA_CRASH_BT=1 (research): a fatal signal prints the call stack to stderr (the addresses go through addr2line -e <binary>)
inline char g_crash_path[512] = "";
void crash_bt_handler(int sig) ;
inline const bool crash_bt_installed = [] {
    const char* v = ::strata::program::RuntimeConfig::value("STRATA_CRASH_BT");
    if (v == nullptr || v[0] == '\0' || v[0] == '0') return false;
    if (v[0] != '1' || v[1] != '\0') std::snprintf(g_crash_path, sizeof g_crash_path, "%s", v);
    for (int sg : {SIGFPE, SIGSEGV, SIGBUS, SIGABRT}) signal(sg, crash_bt_handler);
    return true;
}();

// EXIT (kfd_quiet.hpp), integrated gfx11 under Linux only: SIGTERM / SIGINT / SIGHUP no longer end the process with kernels in flight
// and the arena registered (the kernel's exit then evicts busy queues: reset 45 on p2006).  The handler only writes the signal's
// number into a pipe; a thread of its own stops the request, releases the verify windows' GPU waits, waits at most 3 s for the
// device, drops the arena's registration only when the device finished, and then ends the process by the same signal (the same
// wait status as before).  Installed only once the card is known to be of that class, only for a signal whose action is still the
// default (nohup's ignored SIGHUP stays ignored); no signal mask is changed.  A second signal during the stop ends it at once.
namespace kfdq_exit {
inline std::atomic<std::atomic<bool>*> g_stop{nullptr};   // the serve loop's STOP flag while it exists
inline int g_pipe[2] = {-1, -1};
inline volatile sig_atomic_t g_count = 0;
inline int g_dev = 0;

void handler(int sig) ;

[[noreturn]] void stop_and_end(int sig) ;

void install(int dev) ;
}  // namespace kfdq_exit


// STRATA_PIPE_BYIELD_NODRAIN=1 (read once; off by default): with the pipelined groups, a BYIELD that reaches the main
// loop is dropped without draining the groups first.  A pipelined read never gives way (batch_read_piece), so the
// BYIELD is for a read that has ended, and the drain (and the refill after it) did nothing for it
bool pipe_byield_nodrain_env() ;
// STRATA_ADMIT_MERGE_FIRST=1 (read once; off by default): a batch admission reads the last prompt tokens of its last
// windowed part (up to a window's max_t, the last prompt token included) and its first token in ONE window instead of
// the part's last windows and a window of the last token alone.  A row computes what it computes in any window while
// every expert is in VRAM, and row T-1 is the first window's position with its history and its Philox draw, so the
// token and the state are the same; the rows before it commit as the prompt windows commit them
bool admit_merge_first_env() ;
// STRATA_CKPT_POOL=1 (read once; off by default): the serve loop keeps the running-state vectors of the conversation
// checkpoints it drops (evicted, pruned, a batch slot's old one) and saves the next checkpoint into them, so a save
// resizes nothing (no zero-fill of ~118 MB of fresh vectors) and a slot's copy reuses their pages.  Every byte is
// overwritten by the copy, so the checkpoints are the same
bool park_async_env() ;
// STRATA_CKPT_POOL: unset = the engine's default (on in a single-stage serve with a conversation cache: park_pool_plan), 0 = off, any
// other value = on.  -1 unset, 0 off, 1 on (read once)
int ckpt_pool_env_state() ;
bool ckpt_pool_env() ;
// STRATA_CKPT_POOL_READY=N (opt-in, N = 1..16, read once; only with the pool on, STRATA_CKPT_POOL): the pool keeps N ready
// checkpoints, each a running-state image with its pages in (~118 MB on Qwen3.8-Flash-Next), allocated on a background
// thread after any take.  Unset: the pool holds the dropped checkpoints only, as with STRATA_CKPT_POOL=1 before - that
// variable alone allocates nothing ahead of time and its value is not a count.
// The engine's own count when STRATA_CKPT_POOL_READY is unset (park_pool_plan, set once at the start of a serve with a cache)
std::atomic<size_t>& ckpt_pool_ready_default() ;
size_t ckpt_pool_ready_env() ;
// how many dropped checkpoints the pool keeps (a batch admission drops and takes about two): 2, or more when STRATA_CKPT_POOL_READY asks
size_t ckpt_pool_cap_env() ;
// STRATA_PARK_SEGPOOL_MIB=N (read once; Linux only, inert where the OS layer is not written - Windows, macOS): the host buffers of parked
// conversations (K/V segments of 512 KiB and more) come from one arena of N MiB (at most a quarter of the conversation cache) that a
// background thread makes resident, so a park's first touch of fresh pages is paid once at start instead of at every park (include/
// strata/core/conversation_segment_pool.hpp).  Unset: the engine's default, min(2 GiB, a quarter of the cache) in 64 MiB steps
// (park_pool_policy.hpp); 0: off (a diagnostic switch).  Its idle bytes count against --conversation-cache-mib and are given back
// before any parked conversation is evicted and before the RAM floor is reached.  Every byte a park writes is the same; only where
// the buffers live differs.  -1: unset.
long long park_segpool_env_mib() ;
// STRATA_CKPT_THREADS=1 (read once; off by default): a layer split's checkpoint saves every stage's part at once, the
// first on the calling thread and each later stage's on a thread of its own device (kept for the process: the copies'
// private streams are per thread), instead of one stage after the other.  Each part is the same copy of the same state
bool ckpt_threads_env() ;
// STRATA_SLOT_CKPT_MOVE=1 (read once; off by default): a batch admission MOVES its own turn checkpoint into the slot
// instead of copying it (~112 MB of host vectors).  The main session's chain no longer holds it, so the request path
// looks for it in the slots' checkpoints too: while the main session's cells still hold its tokens it is restored there
// as before (no K/V copy), else an active slot holding it gives it back like an idle one (a second request with the
// same history).  The same bytes are restored from another container, so the tokens are the same.  It keeps the
// dropped checkpoints' storage as STRATA_CKPT_POOL does (the slot's old checkpoint is the next save's)
bool slot_ckpt_move_env() ;
// STRATA_SLOT_COPY_BATCHSYNC=1 (read once; off by default): the direct slot copy (STRATA_SLOT_COPY_DIRECT) only queues
// its copies on each device's private copy stream and synchronizes every device once at the end, instead of waiting
// for each of its ~116 copies.  A streamed K/V state's residency refresh waits for its copies through an event.  The
// same copies in the same order on one stream, so the slot holds the same bytes
// STRATA_SLOT_CKPT_CARRY_MIB=N (read once; N = MiB; 0 = no limit): how much of the checkpoint chain a batch admission
// copies into the slot.  #6533 carries EVERY prefix checkpoint of the chain into the slot, and a checkpoint is a
// running-state image (~118 MB on Qwen3.8-Flash-Next) plus its token ids and every stage's copy of them: a chain of a
// thousand checkpoints is tens of gigabytes copied per admission, inside the batch loop, so every request of the
// engine waits while the GPUs sit idle (the work is host memory, not the SMs).  With a limit the most recently used
// checkpoints are carried (a rewritten history diverges at a recent turn) and a pinned prefix first of all; 0 carries
// every one of them, as #6533 does.
size_t slot_ckpt_carry_mib_env() ;
// STRATA_SLOT_CKPT_CHAIN_MIB=N (read once; N = MiB; 0 = no limit): how much host memory one conversation's checkpoint
// chain may hold.  The count budget (--prompt-cache) bounds how many checkpoints the chain holds, not how much memory
// that is: a checkpoint's size depends on the model, on the layer split and on the conversation.  The chain is what a
// parked conversation's image carries, so this is what decides how much memory the serve holds; with the count budget
// alone a long agent session parked tens of gigabytes per conversation.  0: only the count budget applies.
size_t slot_ckpt_chain_mib_env() ;
bool slot_copy_batchsync_env() ;

// perf-review D-4: the lent slots are refilled with queued copies and one wait; STRATA_REFILL_BLOCKING=1 waits on each
// A file-backed arena on AMD (STRATA_ARENA_MMAP; the engine raises ROCclr's pin-in-place threshold, see main): an
// adaptive swap copies one expert straight from the mapped file.  Through ROCclr's staging that copy blocks the host
// (decode windows of 150+ ms); instead the batch's pages are locked here for the async copies and unlocked when they
// have landed (unpin_blobs), so the release that follows can hand them back.  Neighbouring experts share a page and
// a copy from a range only PART of which is registered fails ("invalid argument"), so the page ranges are merged
// first and each merged span is registered once.  A span that does not register is copied through the staging
// path.  Portable: a layer split copies to either card.
// Whether pin_blobs locks anything (AMD on Linux with STRATA_ARENA_MMAP=1): the callers only gather the swaps' spans
// then - `blob()` is not free (it counts reads, and the file tier may assemble the blob), so the default runs skip it.
bool pin_blobs_on() ;
// #884 (HIP, opt-in STRATA_HIP_ADAPT_KERNEL_COPY=1): an adaptive swap's host-to-device copy as a kernel on the refill stream
// instead of a copy-engine (SDMA) memcpy.  2x RX 6900 XT hung after a long prompt only with the MMQ prompt path, adaptive swaps
// AND SDMA together (any one off avoids it; the barrier packet that never passes is a ROCm-side problem, #884).  This keeps
// the swaps off SDMA without turning SDMA off for the prompt read (HSA_ENABLE_SDMA=0 costs 10-24% of it).  Needs the source to
// be mapped, 16-byte aligned memory (the registered arena); anything else takes the normal cudaMemcpyAsync.
strata::rt::Error adapt_copy_h2d(void* dst, const void* src, size_t bytes, strata::rt::Stream st) ;
int pin_blobs(std::vector<std::pair<uintptr_t, uintptr_t>> r, std::vector<void*>& live) ;
void unpin_blobs(std::vector<void*>& v) ;

// STRATA_RSS_TRACE=1: the process's mapped file pages (the arena) at a startup step - who reads the arena back
void rss_probe(const char* where) ;

bool refill_blocking() ;

using Clock = std::chrono::steady_clock;

// --pipeline-windows: every STRATA_PIPELINE_* test and tuning variable (THETA, FORCE_MISS, SWITCH, LOG, TRACE, DOOM_SKIP,
// LOOKUP_PON, PRESTAGE, AGREE, SNAP_OVERLAP, SPEC_DEPTH) is read only with STRATA_PIPELINE_DEBUG=1; without it the
// defaults apply.
const char* pipe_dbg_env(const char* name) ;

// The resident RAM mode and the adaptive tier.  A swap copies `in` (held in RAM) into the slot of `out` (held only
// by that slot).  Before the slot is overwritten, `out`'s bytes are copied back from it into an exchange buffer, so
// the CPU computes `out` from RAM while the swap is in flight; when the swap has landed, `commit_exchanges` moves
// them into `in`'s place in RAM.  The RAM copy then again holds exactly the experts no core slot does, and no swap
// reads the file.  Swaps that need no exchange (`out` in the lend region is held in RAM already; or `in` is not) go
// on as before; ones beyond the buffers' room wait for a later round.  Runs on the adaptive tier's thread while the
// GPU commits and drafts: the copies back are on its stream, and waited for before the refills are queued.
//
// With a layer split, `host_res` holds slot numbers of WHICHEVER cache owns the layer, so the copy back must read the
// owning card's cache on that card's stream: `locate(layer)` names them (cache, stream, device; -1 = CUDA0).  Reading
// a later stage's slot number out of CUDA0's cache copied another expert's bytes into RAM - the resident mode with a
// split then computed some experts from the wrong weights after the first adaptive swaps (garbage output).
struct SwapHome {
    strata::core::ExpertCache* cache;
    strata::rt::Stream stream;
    int dev;
};
template <class Swap, class Locate>
bool resident_stage_swaps(strata::core::FileExpertSource& src, const std::vector<int32_t>& host_res,
                          int64_t n_expert, std::vector<Swap>& swaps, Locate locate) {
    if (!src.complement_ready() || swaps.empty()) return true;
    struct Staged { int32_t layer, in, out; int64_t q; };
    std::vector<Staged> staged;
    std::vector<SwapHome> used;
    std::vector<Swap> kept;
    kept.reserve(swaps.size());
    for (const Swap& s : swaps) {
        if (!src.has_resident(s.layer, s.in) || src.has_resident(s.layer, s.out)) { kept.push_back(s); continue; }
        const int64_t q = (int64_t) staged.size();
        if (q >= src.exchange_capacity()) continue;
        const int32_t slot = host_res[(size_t) s.layer * (size_t) n_expert + (size_t) s.out];
        if (slot < 0) continue;
        const SwapHome home = locate(s.layer);
        const strata::core::OnDevice on(home.dev);
        nib::guard_raw(s.layer, "the adaptive tier's copy back (resident_stage_swaps)");
        if (const strata::rt::Error e = strata::rt::memcpy_async(src.exchange_buffer(q, s.layer), home.cache->device_slot(slot),
                            (size_t) strata::kernels::cpu::expert_layout().blob_bytes(s.layer), strata::rt::CopyDeviceToHost,
                            home.stream); e != strata::rt::Ok) {
            std::fprintf(stderr, "strata: copy back of layer %d slot %d (device %d) failed: %s\n", (int) s.layer,
                         (int) slot, home.dev, strata::rt::error_string(e));
            return false;
        }
        bool seen = false;
        for (const SwapHome& u : used) seen = seen || u.stream == home.stream;
        if (!seen) used.push_back(home);
        staged.push_back({s.layer, s.in, s.out, q});
        kept.push_back(s);
    }
    if (!staged.empty()) {
        for (const SwapHome& u : used) {
            const strata::core::OnDevice on(u.dev);
            if (const strata::rt::Error e = strata::rt::stream_sync(u.stream); e != strata::rt::Ok) {
                std::fprintf(stderr, "strata: copy back sync (device %d) failed: %s\n", u.dev, strata::rt::error_string(e));
                return false;
            }
        }
        for (const Staged& x : staged)
            if (!src.stage_exchange(x.layer, x.in, x.out, x.q)) {
                std::fprintf(stderr, "strata: stage_exchange refused layer %d in %d out %d\n", (int) x.layer,
                             (int) x.in, (int) x.out);
                return false;
            }
    }
    swaps.swap(kept);
    return true;
}

struct Options {
    strata::spec::DraftAdapter draft_adapter{};
    std::string pack = "pack/full";
    std::string device_policy;      // hot-cold[-ple], e.g. cuda-cpu, cuda-ram, cuda-hip, hip-cpu
    std::string device_order;       // --device-order "cuda:0,hip:0,cpu" (structured priority list)
    std::string device_budget;      // --device-budget "cuda:0=...,hip:0=...,cpu=..." (exact bytes)
    std::string scheduler;          // --scheduler layered|parallel|hybrid (default layered)
    uint64_t hot_expert_budget_bytes = 0;  // budget for the hot device's expert cache (0 = auto)
    uint64_t hip_budget_bytes = 0;         // budget for the HIP helper's PLE + cold experts (0 = auto)
    bool ple_auto = false;                 // PLE device is chosen by the engine from the device budgets
    std::string cold_device;        // override the cold device role: cpu | ram | hip | cuda
    std::string ple_device;         // override the PLE device role: cpu | ram | hip | cuda
    std::vector<int64_t> tokens;      // the prompt, PRE-TOKENIZED
    int64_t max_new = 16;
    int64_t max_context = 4096;
    bool greedy = true;
    uint64_t seed = 0;
    int top_k = 20;
    float top_p = 0.95f;
    float temperature = 1.0f;
    std::string dump_logits;          // one line of logits per generated position
    int64_t logits_stride = 1;        // storage selection; all prompt tokens remain conditioned
    /// **THE RESIDUAL, SO THE HEAD CAN BE CHECKED WITHOUT THE LAYERS.**
    ///
    /// C1 fails (LEDGER L116) and the pipeline is `embed -> 48 layers -> head`.  Dumping `R` splits it in half:
    /// the head is one norm, two bf16 projections and one 794 MB GEMV, all of which can be recomputed in Python
    /// from the manifest.  If Python agrees with the engine on the same `R`, the head is right and the layers
    /// are wrong; if it disagrees, the head is wrong.  Nothing else in the engine can be split that cheaply.
    std::string ple_gguf;              // the ORIGINAL second GGUF shard: the PLE table is not in the pack
    bool no_ple = false;              // explicit diagnostic ablation; never a normal inference default
    bool stream_token = false;        // R2.6 experiment: ordered work on the session stream
    bool check_logits = false;        // optional full-vocabulary finite scan
    bool gr_fp32_activations = false;  // pinned CUDA single-token BF16 activation contract
    bool gr_native_mmvf = false;       // pinned projection reduction tree as well as FP32 inputs
    bool native_bf16 = false;          // SSM gates, router and indexer projections only
    bool native_bf16_extra = false;    // PLE value and shared expert scalar gate
    bool native_ple_key = false;       // unchanged Q2_0 key and CUDA Q8_1 activations
    bool native_moe_combine = false;   // pinned fused CUDA weighted reduction
    bool native_gdn = false;          // pinned CUDA recurrence and preprocessing
    bool native_flash_attn_short = false; // diagnostic pinned attention, context <=256
    bool native_qsa_indexer = false;  // pinned F16 key cache and F32 pooling
    bool native_qsa = false;          // pinned F32 QSA norms and gate
    /// THE CONTEXT EXTENSION (rope scaling, rope_scaling.hpp).  These knobs resolve to ONE process config,
    /// set once before `session_init` builds the rope table and the graphs capture the kernels.  There is
    /// deliberately no per-request form: K sits in the cache POST-RoPE, so one cache must never mix two
    /// scalings.  Precedence: an EXPLICIT flag over the model file's rope keys over the struct defaults -
    /// `none` and `1` are explicit values (the opt-outs), the absent flag is not.
    std::string rope_scaling;           ///< --rope-scaling none|linear|yarn (llama.cpp's names); empty = the flag is absent
    double rope_scale = 0;              ///< --rope-scale F: the extension factor; 0 = the flag is absent (the model file's, else 1 = off)
    double rope_freq_base = 0;          ///< --rope-freq-base N: 0 = the model's (1e7)
    double rope_freq_scale = 0;         ///< --rope-freq-scale F: the raw ggml knob; 0 = 1/--rope-scale
    double yarn_orig_ctx = 0;           ///< --yarn-orig-ctx N: 0 = the model file's original_context_length, else its context_length, else 262144
    double yarn_ext_factor = -1.0;      ///< --yarn-ext-factor F: <0 = auto (1 for yarn, 0 otherwise)
    double yarn_attn_factor = 1.0;      ///< --yarn-attn-factor F
    double yarn_beta_fast = 32.0;       ///< --yarn-beta-fast F
    double yarn_beta_slow = 1.0;        ///< --yarn-beta-slow F
    bool native_rope = false;         // pinned text-only CUDA rotary arithmetic
    bool native_ple_postops = false;  // pinned PLE postprojection arithmetic
    bool native_router = false;       // pinned fused 512-expert top-10 router
    bool cpu_oracle_q8_0 = false;      // pinned x86 activation scales/codes at both expert stages
    std::string native_head_gguf;      // native output.weight experiment; same model shard as the pack
    std::vector<std::string> native_dense_gguf; // repeat for native GDN/QSA projection shards
    /// Every shard of --native's model (strata::gguf_split_paths: the metadata shard first; a missing shard is an
    /// error) and of --native-head-gguf's (the same list unless that names another model).
    std::vector<std::string> native_shards, native_head_shards;
    /// Plan v0.3 P1: the whole native arithmetic set as ONE switch (model shard 1). It enables exactly the
    /// combination recorded in bench/results/2026-09-23-attention-ple plus the native indexer, and never the
    /// <=256-token attention adapter. It becomes the default once P0 shows it is not slower.
    std::string native_preset;
    /// The token embedding from this GGUF instead of --native's (tools/embd_bf16_pack.py: BF16 as shipped)
    std::string embd_gguf;
    /// Plan v0.3 P2: how the n-gram table is read. Direct (default) = unbuffered SSD reads, table never in RAM.
    std::string ple_io = "direct";
    bool ple_io_explicit = false;      ///< --ple-io was given: the engine only warns when direct measures slow
    int64_t ple_row_cache = 1 << 20;   ///< bounded row cache (rows of 90 B); 0 disables
    int ple_inflight = 256;   // the prompt path reads a chunk's rows at once: 64 left the SSD half idle (32K: 303 -> 189 ms)
    bool ple_inflight_explicit = false;
    double ple_delay_us = 0;           ///< fault injection: every row read completes no earlier than this
    bool ple_sync_submit = false;      ///< A/B arm: submit reads on the token thread, no I/O worker
    std::string kv = "fp16";           ///< plan v0.3 P7: KV storage, fp16 (default) or int8 (half the VRAM)
    bool kv_given = false;             ///< --kv was on the command line (the Metal build says what its int8-only KV does with another value)
    int64_t kv_resident = 0;           ///< KV streaming: resident cells per QSA layer (0: all in VRAM)
    bool kv_grow = false;              ///< the elastic K/V (--kv-grow, STRATA_KV_GROW=1; kvg_ensure)
    std::string dump_residual;
    /// The head input, `bb.mixed`.  It exists so the head can be SPLIT: steps 1-4 (the per-stream norm, the two
    /// bf16 projections and the stream mean) recompute cheaply in Python, and only the 794 MB GEMV does not.
    std::string dump_mixed;
    /// One residual snapshot per layer per position: `n_layers * hc * n_embd` floats per position, appended in
    /// position order.  This is the C1 BISECTION LADDER - it is what `llama-debug --tensor-filter l_last` prints
    /// for the reference, so the first layer whose `sum` diverges is the layer that holds the bug.  It needs the
    /// captured path (the expert pool only exists there), so it is refused with `--no-capture`.
    std::string dump_layers;
    /// `2 * n_embd + 2 * hc` floats per layer per position: the attention half's block output, the MoE half's,
    /// and the two injection vectors.  It separates `linear_attn_out-<l>` from `ffn_out-<l>`, which the residual
    /// ladder cannot.  **CAPTURED INTO THE LAYER GRAPHS**, so it must be armed before `session_capture`.
    std::string dump_halves;
    /// P0.S8's routing trace, and a prerequisite the Phase 3 plan names explicitly.  One record per layer per
    /// position: `int32 layer, int32 k, k int32 ids, k float weights`.  It is what a hit-rate curve for a
    /// candidate VRAM expert cache is computed from, and it needs no new kernels - the doorbell already
    /// publishes exactly this much to pinned memory.
    std::string dump_routing;
    bool no_capture = false;          // run the layers directly instead of replaying graphs
    bool no_pool = false;             // skip the CPU expert pool: the GPU-only floor
    bool sync_every_layer = false;
    /// Per-stage CUDA-event timings inside the layer halves.  `--no-capture` only: an event recorded inside a
    /// stream capture is silently dropped, so the captured path cannot carry this.
    bool stage_timing = false;
    /// Launch the 48 captured `pre` graphs back to back with no host work between them and report the pure GPU
    /// time per token.  This is the only measurement that separates host-bound from GPU-bound, because the
    /// stage events include every gap where the GPU waited for the host.
    bool graph_only = false;
    bool gpu_only_full = false;   ///< R0.3: pre + post + head, the true per-token GPU floor
    int pool_workers = 0;         ///< R2.2: 0 = "all physical cores minus the host's"; >0 overrides
    int pool_tasks = 0;           ///< Batched CPU expert tasks per phase; 0 keeps the existing policy
    /// #272: the pool's core layout; `all` (the default) is the layout it always had, auto / p-cores are opt-in
    strata::kernels::cpu::PoolAffinity pool_affinity = strata::kernels::cpu::PoolAffinity::All;
    /// --pool-affinity measure (opt-in, hybrid CPUs, native packs): `all` and `p-cores` are timed on this pack's
    /// own experts at start and the faster layout is taken (measure_pool_affinity)
    bool pool_measure = false;
    /// --host-core first|last|sibling (STRATA_HOST_CORE): the host thread's core (see HostCore in pool.hpp)
    std::string host_core;
    /// --pool-cores LIST (STRATA_POOL_CORES; experimental, off by default): the logical processors the pool's workers are pinned to
    std::string pool_cores;
    /// --aux-cpus off|auto|LIST (STRATA_AUX_CPUS): where the non-pool, non-host threads run (strata/platform/aux_cpus.hpp)
    std::string aux_cpus;
    /// R2.2's first half, as an A/B arm.  **ON by default**, because the measurement that justifies it is the
    /// pool's own drain: 33.7 GB/s against 5/6 x 44.14 = 36.8 for five workers, on a machine whose sixth core
    /// is reserved for a host thread that has nothing to do while the drain runs.
    bool no_host_worker = false;
    bool coupled_draft = strata::core::coupled_draft_env(); ///< Coupled draft sampling for MTP drafter under sampling
    bool mmap_experts = false;    ///< R2.1: opt OUT of the resident arena, back to MapViewOfFile
    std::string shared_expert_arena; ///< Linux: optional file backing for the resident arena shared by processes
    bool resident_cpu_experts = false; ///< mmap-backed static-cache misses copied into ordinary RAM
    /// `--resident-experts` (the low-RAM PC's resident mode, chosen by setup): `--resident-cpu-experts` with the copy
    /// page-locked when the driver allows (else locked in the working set), 4 GiB of RAM headroom, and plain mmap
    /// (with a warning) when even the experts no slot holds do not fit.
    bool resident_pin = false;
    uint64_t resident_headroom = 8ull << 30;
    /// `--ram-keep-gib W` (or STRATA_RAM_KEEP_GIB): the RAM, in bytes, the person wants left free for their own work (0: none).  The expert
    /// arena is used only if this much stays available after it; the RAM copy that replaces it, and the explicit RAM modes, leave
    /// max(this, their own headroom) free.  STRATA_RESIDENT_HEADROOM_GIB, when set, still decides the headroom.  ple_residency.hpp.
    uint64_t ram_keep = 0;
    bool resident_soft = false;
    bool resident_cpu_explicit = false;   ///< #384: --resident-cpu-experts given by itself (not only implied)
    /// CS-T `--resident-budget-gib N`: the resident mode with a RAM budget - the N GiB of experts the GPU cache does
    /// not hold that the expert profile ranks hottest are copied into RAM, the rest are read from the files in place
    /// (the GGUF shards when the pack has no experts.bin).  0 = the whole complement (--resident-experts).
    uint64_t resident_budget = 0;
    /// First-class `GPU + SSD` Only / `CPU + SSD` Only mode (`--ssd-experts` or `--ram-experts-gb 0` / `--resident-budget-gib 0`):
    /// allocates 0 multi-GB host expert arena (bounded pinned DMA bounce/prefetch ring only, O_DIRECT / FILE_FLAG_NO_BUFFERING, 0 swap).
    bool ssd_experts = false;
    /// R4: slots of VRAM-resident experts.  **0 = off, and off is the default.**
    /// **THE COMMENT THAT USED TO BE HERE WAS FALSE AND ROUND 328 MEASURED IT.**  It said "the cache has no
    /// consumer yet - `moe_hit_grouped_s2` does not exist - so switching it on costs the fill traffic and
    /// saves nothing".  The kernel exists (`src/kernels/cuda/s2_expert_grouped.cu`), it is wired at line ~660
    /// via `expert_hit_run`, and switching the cache on **does** move work off the CPU pool: the drain fell
    /// **19.076 -> 10.312 ms/token** at 4096 per-layer slots, for **-2.7 ms/token** end to end.  What was
    /// true is that the ADMISSION POLICY gave every slot to the first position, which is why the earlier
    /// measurement found nothing - see `expert_cache_per_layer`.
    int expert_cache = 0;
    std::array<int, 3> expert_cache_remote{}; ///< CUDA1..3 slots; CUDA0 keeps dense/state/MTP
    std::array<bool, 3> expert_cache_remote_auto{};
    bool remote_expert_opt = false; ///< optional optimization of the existing remote-expert decode path
    std::string expert_cache_remote_placement = "stripe"; ///< stripe experts or assign complete layers to CUDA1..3
    bool expert_cache_cpu_order = false;
    /// **R4.2g.  ROUND 328 MEASURED THAT THE GLOBAL ADMISSION POLICY CANNOT WORK, AND THIS IS THE FIX.**
    /// The default policy hands out slots in arrival order from one counter shared by all 48 layers, so the
    /// first `n_slots` distinct pairs - about 26 LAYERS OF POSITION 0 - take every slot and hits are confined
    /// to them.  Measured at 256 slots: **1781 of 60000 = 2.97%**, against **21.4%** for 8 slots per layer and
    /// **70.4%** for 64, from `Memory/cache_allocation.py` on the same run's routing.  Off by default.
    bool expert_cache_per_layer = false;
    /// Multi-GPU: a second expert tier on CUDA device `peer_device` (-1 = off), `peer_reserve_mib` left free
    /// there, `peer_slots` caps its size (0 = as many as fit), `peer_adapt_swaps` per adaptive round
    /// (-1 = adapt_swaps).
    int peer_device = -1;
    int peer_reserve_mib = 600;
    int64_t peer_slots = 0;
    int peer_adapt_swaps = -1;
    /// the prompt path's rows per layer the peer computes: -1 = half of chunk x top-k, 0 = the prompt path stays on
    /// the primary
    int64_t peer_prefill_rows = -1;
    /// The PLE gather's prefetch, as an A/B arm.  The gather measured 2.10-2.61 ms/token because its sixteen
    /// row reads are sixteen SEPARATE page faults into a 26.8 GB mapping; see `ple_prefetch_enable`.
    bool no_ple_prefetch = false;
    /// R4.2e: a `profile.bin` from `tools/make_profile.py`.  **When given, it decides residency instead of the
    /// compulsory-miss policy**, which is the whole point: a profile ranked by routing frequency over a whole
    /// trace is what the plan's `h = 0.6447` refers to, and compulsory-miss measured 0.4864 because it fills
    /// with whatever the prompt touched FIRST.  Empty means no profile.
    std::string expert_profile;
    /// #477 (--serve, opt-in): where to save what the adaptive tier learned, as a profile `--expert-profile` reads
    /// (the resident experts first, then the routing counted since the start); on QUIT and every
    /// `expert_profile_save_min` minutes between requests.  Empty (the default): nothing is counted or written.
    std::string expert_profile_save;
    double expert_profile_save_min = 10.0;
    /// --serve, --draft-costs FILE (the server passes it; empty = off, the policy measures as before): the draft policy's window costs are
    /// a table learned once on this machine and then fixed, so the same request gives the same answer on every start.  A file learned
    /// under another key (card, driver, engine, model, settings; draft_costs_key()) or a missing / broken one: this run learns a new one
    /// with today's adaptive policy and writes it once the stretch is long enough (strata/spec/draft_policy.hpp, CostLearner).
    /// --draft-costs-key TEXT: more of the key from the server (the engine file's identity, say).
    std::string draft_costs, draft_costs_key;
    /// R4.2d: **ON by default**, because the measurement is unambiguous and the alternative is known-broken.
    /// Without it, 17 of 10,562 layers had the hit work done when the pool returned; with it, 9,190.  The
    /// A/B arm is `--no-hit-poke`.
    bool no_hit_poke = false;
    /// R0.9: capture each layer as THREE graphs and time them from outside the capture, which is the only
    /// valid way to get a per-stage table on the real graph.  Prints and exits; it is a measurement, not a run.
    bool gpu_stages = false;
    bool stats = false;
    bool shared_late = false;          ///< plan v0.3 P3 A/B: shared expert inside post[l] (old order)
    bool keep_canonical = false;       ///< plan v0.3 P1 A/B: load canonical copies of natively served tensors
    bool no_token_graph = false;       ///< plan v0.3 P3 A/B: two graphs per layer instead of one per token
    bool no_fused_gr = false;          ///< plan v0.3 P3 A/B: the six-kernel native gr_read + separate gr_write
    bool no_fast_attn = false;         ///< plan v0.3 P3 A/B: gather + one-block-per-head QSA attention
    bool no_publish_kernel = false;    ///< plan v0.3 P3 A/B: memcpy nodes for the doorbell and QSA step
    bool no_fused_gdn = false;         ///< plan v0.3 P3 A/B: llama.cpp-layout GDN step + separate out norm
    bool no_fast_select = false;       ///< plan v0.3 P7 A/B: FP64 row scores + bit-serial cell top-k
    /// Plan v0.3 P4: `--expert-cache auto` sizes the VRAM tier from what is free after the weights, the session
    /// and the KV state, minus this reserve for the graphs, the hit scratch and the head.
    int vram_reserve_mib = 700;
    bool vram_reserve_given = false;   ///< --vram-reserve-mib on the command line (#496: no smaller automatic reserve)
    /// #533 (opt-in): the expert cache in physical segments (CUDA virtual memory management), so the serve loop's
    /// `VRAM <reserve_mib>` command can give part of it back to other programs and take it again.  Off: one cudaMalloc.
    bool vram_elastic = false;
    int64_t vram_segment_mib = 512;
    /// `--vram-reserve-later-mib N`: the reserve on a layer split's later cards (default: the same as the first).
    /// A card that drives no display needs less than the one the monitors are on.
    int vram_reserve_later_mib = -1;
    /// Plan v0.3 P5: batched prompt processing in chunks of this many tokens (0 = the token path).
    int64_t prefill_chunk = 0;
    int64_t configured_chunk = 0;
    /// `--prefill auto`: the largest chunk (up to 8192) whose buffers the expert cache can lend.  A chunk of
    /// stream_all_min tokens or more (1024 by default) streams every expert the GPU does not hold once, routed or not
    /// (a smaller one only the experts it routes to), so a bigger chunk streams fewer bytes per token (the "ubatch"
    /// effect).
    bool prefill_auto = false;
    /// #282, opt-in: the largest chunk `--prefill auto` may take - 8192 by default; `--prefill auto:16384` or
    /// `auto:32768` (or STRATA_PREFILL_AUTO_MAX) lets it go further, never past the context
    int64_t prefill_auto_max = 8192;
    /// #1630: a bare `--prefill auto` stops here on a Windows HIP build (0: no cap). A chunk the user names is not capped.
    int64_t prefill_auto_cap = 0;
    /// a bare `--prefill auto` (no ":N", no STRATA_PREFILL_AUTO_MAX): the gfx12 Linux rule below may raise its ceiling
    bool prefill_auto_bare = false;
    /// 0.2.8 (Strix Halo on Windows): the prompt path keeps its own buffers by default (no lending), so `--prefill auto`
    /// must not fall back to 2048 ("reserved buffers, keep them small") - the gfx1151 rule above has already chosen a
    /// chunk that fits this box's carve-out.
    bool prefill_own_keep_chunk = false;
    bool prefill_own_from_auto = false;   ///< true when --prefill auto fell back to 2048 because no lending is active (STRATA_PF_OWN_CHUNK)
    /// #1630's warning for a chunk the user named (8192 or more on a Windows HIP build), held until the device is known: it was printed at argument
    /// parsing, so it also appeared on the Strix Halo (gfx1151), where 8192 and 16384 are the measured default and a bare auto no longer stops at 6144.
    std::string prefill_cap_warn;
    bool prefill_cap_warn_skip = false;   ///< set by the gfx1151 rule below: that card is not the 7900 XTX of #1630
    bool prefill_gfx12_16k = false;   ///< a default (gfx12 Linux: 32768, 0.2.10.1; NVIDIA cc 8.0+: 32768, round 0212) raised the auto chunk ceiling (a layer split takes 8192 back, 0.1.44)
    const char* prefill_raise_who = "gfx12";   ///< who raised it, for the log lines ("gfx12" or "NVIDIA")
    /// --prefill-pipe (opt-in): a layer split's prompt chunks sized for its pipeline (Prefill::pipeline_chunk): 0 off,
    /// 1 today's chunk count evened out, a number > 1 the rig's b/a in tokens (setup's --calibrate measures it).
    /// < 0: not given - STRATA_PREFILL_PIPE, else off.
    double prefill_pipe = -1.0;
    bool no_split_rows = false;        ///< plan v0.3 P4 A/B: one whole expert per pool thread
    /// Plan v0.3 P5: the prompt path borrows the top expert-cache slots for its buffers and refills them after
    /// the prompt (default); `--no-prefill-borrow` reserves the buffers' VRAM for the whole session instead.
    bool no_prefill_borrow = false;
    /// Plan v0.3 P5 validation: batch only positions [0, P) and run the rest of the prompt through the token path
    /// (teacher-forced), so the logits of positions >= P - which depend on the batched state - can be scored
    /// against the oracle at many positions.  0 = the whole prompt but the last position.
    int64_t prefill_until = 0;
    /// Plan v0.3 P6: after every processed position, append the residual after the last layer (hc x n_embd
    /// floats, the MTP draft head's input) to this file.  Token path only.
    std::string dump_final_r;
    /// Plan v0.3 P6: speculative decoding with a verify window of this many tokens (the last accepted token and
    /// spec-1 drafts); 0 = plain decode.  `spec_oracle` drafts from a token file (the expected continuation, for
    /// the exactness test); `spec_corrupt` N > 0 replaces every Nth draft with a wrong token.
    int spec = 0;
    /// --serve runs up to this many sequences at once, one token each per batch window (0 = off).  A request
    /// sent as `BGEN <slot> <max_new> ...` reads its prompt and its first token through the usual path, then
    /// continues in slot <slot> of the batch windows (`BT <slot> <id>` lines, then `BDONE <slot> ...`).
    int batch = 0;
    /// The --batch slots in this many groups pipelined through the stages of a layer split (stage k
    /// runs one group while stage k+1 runs another).  1 = every slot in one window, stage after stage.
    int batch_groups = 1;
    bool batch_groups_set = false;    ///< --batch-groups was given (a number or auto): no default then
    bool batch_groups_auto = false;   ///< --batch-groups auto (#417 stage 1): one group per stage of a layer split, if it divides --batch
    bool batch_mtp = false;      ///< --batch-mtp / STRATA_BATCH_MTP=1 (opt-in): one MTP proposal per batch slot
    std::string spec_oracle;
    int spec_corrupt = 0;
    /// Benchmarks and A/B checks (eddoursul's fork, F19): the run emits this continuation (token ids) instead of
    /// the window's argmax, and a draft is accepted when it matches it, so runs with different speculation
    /// settings process the same text.
    std::string spec_follow;
    /// Per verify window: a line with its size, a hash of its final residual rows and its argmaxes.
    std::string window_hashes;
    /// Plan v0.3 P6: the MTP draft layer's runtime directory (tools/mtp_rt.py); drafts come from it.
    std::string mtp;
    int64_t mtp_window = 32768;   ///< the draft layer attends to the last N cells (0 = every cell)
    bool mtp_window_given = false;
    /// Plan v0.3 P6: the share (0..1) of each layer's distinct missed experts the GPU reads over PCIe from the
    /// pinned arena while the CPU computes the rest (verify windows).
    double pcie_frac = -1.0;   ///< < 0: the model's default (0.2 direct for the Q2_0 pack, 0.55 DMA for native packs)
    bool pcie_frac_auto = false;     ///< universal dynamic CPU-miss vs PCIe-DMA share calibration (CpuMoeMissPool)
    double pcie_probe_gbps = 0.0;    ///< the start-up probe's reading (for CpuMoeMissPool)
    std::string cpu_experts;         ///< --cpu-experts auto|0|N (overrides STRATA_CPU_EXPERTS)
    std::string pcie_mode = "auto";   ///< auto | dma | kernel | direct
    /// Plan v0.3 P6: every `adapt_every` rounds, swap up to `adapt_swaps` of the most-routed missing experts into
    /// the VRAM tier in place of the least-routed resident ones (decayed counts).  0 = static residency.
    int adapt_every = 4;
    bool adapt_every_given = false;   ///< --adapt-every was on the command line (the per-card warm-up interval below does not override it)
    int adapt_warm_every = 0;         ///< dflash2-kern: > 0: the interval for the first adapt_warm_rounds verify rounds of a speculative run
    int64_t adapt_warm_rounds = 0;
    int adapt_iv(int64_t rounds) const { return adapt_warm_every > 0 && rounds < adapt_warm_rounds ? adapt_warm_every : adapt_every; }   ///< the interval in force at verify round `rounds`
    float adapt_decay = 0.7f;   ///< the usage counts are multiplied by this after each adaptation (--adapt-decay)
    bool adapt_decay_given = false;   ///< --adapt-decay was on the command line (#4870 coverage default does not override it)
    /// an expert is swapped into the VRAM tier only when its decayed routing count beats the one it replaces by more than
    /// this (--adapt-min-gain; both the blocking and the asynchronous tier)
    float adapt_min_gain = 1.5f;
    /// --adapt-async 1 (--serve with the resident RAM mode; opt-in): the adaptive tier's rounds advance between verify
    /// windows on a helper thread instead of one window waiting for a whole round (see the tier in the --serve block).
    /// Not bit-exact run to run.  0 = the blocking tier.
    int adapt_async = 0;
    int adapt_async_given = -1;      ///< --adapt-async on the command line (-1: not given; then the engine may decide, adapt_async_default.hpp)
    bool adapt_async_self = false;   ///< the engine measures and chooses the asynchronous tier during the session (adapt_async_default.hpp)
    /// Plan v0.3 P6: a draft enters the verify window only while every draft before it (and itself) has at least
    /// this probability under the draft layer; 0 = always --spec-1 drafts.
    double spec_min_p = 0.0;
    int64_t spec_long_ctx = 0;   ///< ONE-ENG: a request whose prompt has this many tokens or more drafts one token (a window of 2) whatever --spec K says; 0 = off
    /// Stop when the model emits an end-of-turn token (<|endoftext|> 248044, <|im_end|> 248046, or --eos-ids).
    bool stop_eos = false;
    std::vector<int64_t> eos_ids = {248044, 248046};
    bool spec_split = false;   ///< opt-in split verify window (the overlap study: ~7% slower; not bit-exact against no-split, the batch shape of its windows differs)
    /// --serve, multi-GPU layer split: "K" or "K1,K2,.." (the first layer of each later stage) or "auto" (placed
    /// from each GPU's free VRAM); empty = one GPU
    std::string layer_split;
    /// the later stages' devices "D1,D2,.." (default: the next visible GPUs; "0" with one K: both stages on this
    /// GPU, sharing everything - the bit-exact A/B of the hand-off)
    std::string split_device;
    /// --split-skip-if-fits (opt-in; the server passes it for a config's "split_skip_if_fits"): with
    /// --layer-split auto, run on CUDA0 alone when it holds every profiled expert pair plus the whole session (KV),
    /// the drafter and the reserve - a split then only adds hand-offs (two RDNA4 cards: 1,384 vs 1,794 tok/s at 4K)
    bool split_skip_if_fits = false;
    /// Plan v0.3 P8: stay resident and take requests on stdin (see the --serve block in main).
    bool serve = false;
    /// The vision path: keep a per-cell (t, h, w) rotary position table so --serve can take GENI requests.
    bool vision = false;
    int adapt_swaps = 96;
    bool adapt_swaps_given = false;
    /// --serve: how many conversation checkpoints to keep between requests (0 = every request reads its whole
    /// prompt again, the v0.1.2 behaviour).  One is the GDN recurrence of the 36 layers, the QSA indexer tails and
    /// the PLE history (~118 MB of host RAM); the KV cache itself is positional and stays where it is.
    int prompt_cache = 6;
    int64_t conversation_cache_mib = -1; // host RAM for independent conversations; -1: not given, --serve sizes it from the free RAM (#3493), 0: off
    int conversation_cache_slots = 4;
    int conversation_cache_swap_block_mib = strata::core::conversation_cache_swap_default_block_mib;
    int64_t conversation_cache_min_free_mib = 2560;
    /// --serve: park only conversations of at least this many tokens.  Every parked conversation costs one of
    /// conversation_cache_slots whatever its length, so without it a client that interleaves short side requests
    /// with one long conversation evicts the long one (oldest first).  0 = park every conversation.
    int64_t conversation_cache_min_tokens = 0;
    /// --serve: park only after the conversation has advanced this many tokens past the copy it would supersede.
    /// A conversation that moved a few hundred tokens writes a full snapshot again, and the turn after that drops it
    /// (drop_superseded) after writing the same bytes once more, so on a long single conversation every turn pays a
    /// whole-snapshot copy for nothing.  0 = park every turn, as before.
    int64_t conversation_cache_park_gain = 0;
    /// --serve: skip the park when the request resumes this conversation and at most this many of its live tokens sit
    /// past the resume point - the client's stripped answer.  The park is a 6-8 GB copy on the follow-up's critical
    /// path (4.7-5.0 s at 460K); the suffix is re-read only if that branch is ever revisited.  0 = park, as before.
    int64_t conversation_cache_rewind_keep = 0;
    /// --memory-limit-mib N / STRATA_MEMORY_LIMIT_MIB: the total RAM this engine's container or cgroup may use, for a
    /// container that cannot see its real limit (0 or unset = none; the flag wins over the variable)
    int64_t memory_limit_mib = -1;
    /// --serve SAVE: disk space a session file must leave free where it is written (MiB; 0 = no check)
    int64_t session_min_free_mib = 4096;
    /// --serve: the conversation cache's SSD tier (conversation_spill.hpp): parked conversations the RAM tier evicts or cannot
    /// hold are written there instead of dropped.  The folder: --conversation-spill-dir, else `<data>/conversation-spill` of the
    /// data folder --pack sits in (`<data>/packs/<tag>`); none: off.  --conversation-spill-mib N caps it (0 = off; unset = min(32
    /// GiB, a quarter of the free disk), never into --session-min-free-mib).  Tester flags; the tier is on by default.
    std::string conversation_spill_dir;
    /// --conversation-spill-persist: the tier's folder is `<root>/fp-<model fingerprint>` and its entries survive a restart (a reboot): at
    /// start those of the current model and settings are adopted and indexed, the folders of other fingerprints are removed.  No time
    /// limit: an entry goes when the size cap needs room (least recently used first) or when a longer spill of the same conversation
    /// replaces it.  Off by default (a per-process folder, removed at the end).
    bool conversation_spill_persist = false;
    /// --conversation-spill-idle-s N (with --conversation-spill-persist): after N seconds without a request the live
    /// conversation and then the parked ones the SSD tier lacks are written (one per wait), so a restart finds them; a graceful
    /// stop (QUIT / EOF) writes the rest, and a snapshot the RAM tier cannot take goes to the tier at once.  0: no idle writes (stop and oversized stay).
    int64_t conversation_spill_idle_s = 20;
    int64_t conversation_spill_mib = -1;
    bool session_save_reclaim = false;
    /// --serve: also keep a checkpoint every N freshly read prompt tokens (0 = only at the last turn boundary)
    int64_t prompt_cache_every = 16384;
    bool prompt_cache_tail = false;   // optional extra checkpoint at an existing near-tail chunk boundary
    bool prompt_cache_spread = false;   ///< --prompt-cache-spread: keep checkpoints spread back from the end, not the latest
    /// --serve: a prompt read from token 0 is also checkpointed at its first turn boundary - the end of the system
    /// prompt, which every chat of the same client shares - when that is at least N tokens (0 = never)
    int64_t prompt_cache_root = 2048;
    /// --serve: the token that opens a chat turn (<|im_start|>).  The last one in a prompt is where the chat's
    /// history ends and the new assistant turn begins, which is the checkpoint the next request can reuse.
    int64_t turn_token = 248045;
    /// --serve (#458, opt-in): the role token of a short turn the server puts right before the new assistant turn
    /// (the "system" of a trailing reasoning-effort turn).  When the turn before the last <|im_start|> opens with it,
    /// the checkpoint goes in front of that turn instead, so it holds the conversation and not the effort text.
    /// -1 = off (the checkpoint at the last <|im_start|>, as before).
    int64_t tail_role_token = -1;
    /// --serve: a text part of the prompt of at most N tokens (a chat message, the assistant header, a short tool
    /// result) goes through the verify windows, S tokens at a time, instead of the batched prompt path (0 = always
    /// the batched path).  On a long reused prefix the limit shrinks (see windows_ok): a window costs more per
    /// token there, while the batched path's fixed expert stream does not grow with the context.
    int64_t short_read = 64;
    bool short_read_set = false;       // --short-read given: the class default (Prefill::short_read_default) does not apply
    /// --prefill-yield-tokens N (--serve --batch, opt-in): a prompt read beside decoding slots goes in N-token pieces
    /// with one decode step for every slot between two (prefill_yield.hpp).  -1 = not given (STRATA_PREFILL_YIELD_TOKENS
    /// decides; unset = off), 0 = off.
    int64_t prefill_yield_tokens = -1;
    bool prefill_head_alias = false;   // lend the native output head's VRAM to prompt buffers between request phases
    /// --pipeline-windows N (--serve, a layer split on exactly two GPUs; opt-in): 1 = a prompt's short reads through
    /// the verify windows run with the stages overlapped (stage 0 reads window K+1 while stage 1 reads window K);
    /// 2 = the decode windows too: stage 0 runs window K+1 speculatively while stage 1 verifies window K (rolled back
    /// when K is not accepted as guessed).  0 = off (the stages take turns).
    /// -1 (not asked for) = 2 on gfx12 (HIP) layer splits of 3 or more stages, else 0; --pipeline-windows N asks for it.
    int pipeline_windows = -1;
    /// A layer split: each card keeps the dense weights of its own layers only (the rest of the model's are another
    /// card's), and the VRAM this frees goes to its expert cache.  --no-trim-stage-weights: every card keeps them all.
    bool trim_stage_weights = true;
    /// 1 = --trim-stage-weights was given, 0 = --no-trim-stage-weights, -1 = neither (the default trim is on).
    int trim_stage_flag = -1;
    /// The suffix drafter (prompt lookup): when the text being written repeats an earlier stretch of the context (code
    /// edits, quoted input, tool-call JSON) by at least this many tokens, the window may be filled with what followed
    /// it there instead of the MTP's drafts, where the MTP's own first guess agrees and the draft policy expects it to
    /// pay (strata/spec/draft_policy.hpp).  On by default; 0 = MTP only.
    int suffix_draft = 3;
    /// The MTP's own window cap (0 = --spec): with --spec 6 --mtp-max-t 4 the long windows come from suffix matches.
    int mtp_max_t = 0;
    bool mtp_max_t_set = false;
    /// --lookup-chain K (opt-in, 0 = off): prompt lookup CHAINED after the MTP's proposal.  The suffix drafter matches
    /// the context followed by the MTP's drafts and appends up to K of the tokens that followed that match to the same
    /// verify window (the window grows to at most 8).  Greedy verification keeps the output; its own counts are kept.
    int lookup_chain = 0;
    int lookup_chain_min = 3;   ///< --lookup-chain-min M: the shortest match (in tokens, drafts included) it extends on
    /// --lookup-max-t N (-1 = not given: 12 on a build whose windows hold 8 rows, one GPU, no batch / DFlash2 / lookup chain, owner decision
    /// 11-01 for #4040; 0 = off, the --spec + 2 rule): prompt-lookup windows up to N tokens (<= kVerifyLongT) while
    /// the MTP keeps its --spec windows.  A copy-heavy turn (an edit that rewrites a file) accepts nearly every lookup
    /// draft, so its decode is bound by the window length.  Each window size is a graph of its own (~20-35 MiB of
    /// VRAM), so only --lookup-sizes get one past the MTP's sizes; a size whose graph finds no VRAM is dropped.
    int lookup_max_t = -1;
    /// --lookup-sizes A,B,.. : the lookup window sizes above the MTP's (default with --lookup-max-t N: MTP+1, MTP+2, N)
    std::string lookup_sizes;
    /// --mtp-hnorm stream (opt-in): the draft layer's pre_fc_norm_hidden normalizes each hyper-connection stream on
    /// its own (llama.cpp's qwen4exp MTP graph) instead of one RMS over all four (the default, tools/mtp_probe.py).
    bool mtp_hnorm_stream = false;
    /// --mtp-q4 (opt-in): the draft layer's projections and draft head from 4-bit copies (fewer bytes per draft
    /// step); head/all need the draft head's subset (--mtp-draft-vocab FILE or rt/draft_vocab.bin) and say so without one
    std::string mtp_q4;   ///< "" (off), all, proj (the projections only) or head (the draft head only)
    /// --mtp-draft-vocab FILE (opt-in): the draft head's token subset from FILE instead of <mtp>/draft_vocab.bin
    std::string mtp_draft_vocab;
    /// --draft dflash2 --draft-model PACK (opt-in, CUDA / HIP): the DFlash2 block drafter for Qwen3.8-Flash-Next (tools/dflash2_pack.py) drafts instead
    /// of the MTP layer, which is not loaded (--draft-fallback mtp loads it too, as the fallback).  Needs --mtp DIR (its draft_vocab.bin), --spec, --draft-model and a native pack; DFlash2 that cannot start is an error unless the fallback is mtp.
    std::string draft, draft_model;
    /// --draft-tap output|block-input (with --draft dflash2; CUDA / HIP): which tensor of each target layer the pack reads (core/tap_plan.hpp).
    /// output (the default) is the layer's completed output, the mean of the hc streams - every pinned pack (incoai/Flash-Next).  block-input is the
    /// NEXT layer's input, after its hyper-connection mix and per-stream norm and before attention - the RadixArk/Qwen4-DFlash2 and SGLang taps.
    bool draft_tap_block = false;
    bool draft_tap_explicit = false;
    /// --draft-fallback mtp|none (with --draft dflash2): none = the MTP layer is NOT loaded, DFlash2 is the only drafter (the draft vocabulary still comes
    /// from <mtp>/draft_vocab.bin).  A DFlash2 that cannot start then ends the start with an error: nothing drafts instead.  A per-run choice, not a per-round one.
    /// Unset: `--draft dflash2` means none (the owner's order: the DFlash2 and the MTP layer are never loaded together unless asked); `--draft auto` needs both.
    std::string draft_fallback;
    double draft_conf = 0.0;   ///< --draft-conf P: with --draft dflash2 the window ends where the product of the selector's probabilities falls below P (replaces --spec-min-p)
    bool draft_conf_set = false;   ///< --draft-conf was given explicitly (keeps 0.0 when user disables pruning)
    /// --draft auto (serve): both drafters stay current and each request picks one (its key draft=mtp|dflash2, else draft_rule); the CLI treats auto as dflash2
    bool draft_auto = false;
    std::string draft_rule = "df2";   ///< --draft-rule df2|mtp|learn: what a request without a draft= key gets
    int draft_mtp_spec = 4;   ///< --draft-mtp-spec N: the widest window of a request that drafts with the MTP layer under --draft auto
    bool draft_mtp_spec_set = false;   ///< --draft-mtp-spec was given: it is also the window the MTP runs when --draft dflash2 falls back to it (the wider --spec was for DFlash2)
    double draft_mtp_min_p = -1.0;   ///< --draft-mtp-min-p P: the MTP requests' --spec-min-p under --draft auto (-1 = --spec-min-p)
    int draft_cap = 0;   ///< --draft-cap N: the widest verify window with --draft dflash2 (0 = by card class, see where the drafter loads)
    bool bw_deep_spec = false;   ///< Blackwell cc 12.0 >= 22 GiB wide-window adaptive chained DFlash2 + LOOK (T up to 17)
    /// A control vector on the residual stream (strata/kernels/cvec.hpp), with llama.cpp's flags: the
    /// `experimental-speed-projection` profile passes `--control-vector-scaled FILE:1.0 --control-vector-layer-range
    /// 4 44 --cvec-mode project --cvec-dir per-layer`.  None by default; --serve switches a loaded one per request.
    std::vector<std::pair<std::string, float>> cvec_files;
    int cvec_first = -1, cvec_last = -1;   ///< llama.cpp's defaults: 1 .. the last layer
    int cvec_mode = 1;                     ///< 0 = project, 1 = add (llama.cpp's default)
    int cvec_single = -1;                  ///< --cvec-dir single:L (project mode): layer L's direction everywhere
    /// Looped Qwen3.8-Flash-Next recurrent core adapter (strata/kernels/loop_adapter.hpp). Opt-in.
    std::string loop_adapter;              ///< --loop-adapter FILE (.safetensors, optional sibling .json)
    int loop_passes = 0;                   ///< --loop-passes N (default 2 when --loop-adapter is given)
    std::string loop_coda = "universal";   ///< --loop-coda universal|compact: the dual-coda file's coda LoRA set (compact for the Compact tier)
    float loop_cd_omega = 0.0f;            ///< --loop-cd-omega F (optional LoopCD-Hidden weight, default 0.0)
    bool loop_cd_thinking = false;         ///< --loop-cd-thinking (gate LoopCD-Hidden to active <think>...</think> spans)
    int32_t loop_cd_think_start = 248068;  ///< --loop-cd-think-ids START END (<think>, default Qwen3.8-Flash-Next)
    int32_t loop_cd_think_end = 248069;    ///< --loop-cd-think-ids START END (</think>, default Qwen3.8-Flash-Next)
};

void usage() ;

// --lookup-chain: the context's last tokens for the draft sources (at most 64), the MTP's pending drafts last
// The window sizes the draft policy may give a lookup or chained window: every size up to --spec, unless
// --lookup-max-t is on - then the MTP's own sizes and --lookup-sizes (default MTP+1, MTP+2 and --spec).
struct LookupMask {
    uint64_t lo = 0;
    uint64_t hi = 0;
    void set(int t) {
        if (t >= 1 && t < 64) lo |= 1ull << t;
        else if (t >= 64 && t < 128) hi |= 1ull << (t - 64);
    }
    bool has(int t) const {
        if (t < 1 || t >= 128) return false;
        return t < 64 ? (((lo >> t) & 1ull) != 0) : (((hi >> (t - 64)) & 1ull) != 0);
    }
};

LookupMask lookup_size_mask(const Options& o) ;

std::string size_list(uint64_t m, int max_t, uint64_t m_hi = 0);

int chain_tail(const strata::spec::SuffixDrafter& sfx, const int32_t* pending, int n_pending, std::vector<int32_t>& tail) ;

// --lookup-chain: the registered extra draft sources (strata/spec/draft_source.hpp) see the committed context too
void extra_sources_reset() ;
void extra_sources_append(const int32_t* t, size_t n) ;

bool parse_i64_list(const char* s, std::vector<int64_t>& out, std::string& err) ;

/// The pool's adapter plus the wall-clock it spent, so the report can say how much of the token was the CPU.
struct Drive {
    strata::core::ExpertDispatch d;
    double cpu_ms = 0;
    int64_t calls = 0;
    /// THE ROUTING TRACE, which is P0.S8 and a stated prerequisite of Phase 3.  `drive_pool` is called once
    /// per layer from the main loop - the workers live inside `expert_pool_dispatch` - so a single FILE* here
    /// needs no locking.  `d.layers` is the CURRENT layer on entry (the adapter increments it as it walks the
    /// blob), which is why the layer index comes from there rather than from a counter of our own.
    std::FILE* routing = nullptr;
    /// STRATA_L3_PF: every layer's router (BF16) and the RAM copy the pool's prefetch of the next layer reads; empty = off
    std::vector<std::vector<uint16_t>> l3_routers;
    strata::core::FileExpertSource* l3_src = nullptr;
    const strata::core::ArenaExpertSource* l3_arena = nullptr;
    int l3_top = 4;
};

void drive_pool(void* user, const float* x_f, const int32_t* ids, const float* weights, int64_t n_embd, int64_t k,
                float* out) ;

/// Plan v0.3 P6: the pool for a verify window.
void drive_pool_multi_impl(void* user, const float* x_f, const int32_t* ids, int64_t n_tok, int64_t k, float* out,
                           int64_t layer, strata::kernels::cpu::NativeArithmetic arithmetic) ;

/// The verify window's pool as every decode has always run it (Default arithmetic), and the same with the window-invariant native
/// arithmetic that a probabilistic (STRATA_SPEC_PROB) decode uses, so a row's target distribution does not depend on the window.
void drive_pool_multi(void* u, const float* x, const int32_t* ids, int64_t n, int64_t k, float* out, int64_t l) ;
void drive_pool_multi_invariant(void* u, const float* x, const int32_t* ids, int64_t n, int64_t k, float* out, int64_t l) ;

/// Layer split: every verify stage shares one Drive (its counters, usage and failure flags); the GPU plan, the expert
/// cache and the PCIe share the pool uses for a layer are those of the stage that runs it.
struct SplitDrive {
    Drive* base = nullptr;
    int n = 0;                                    ///< stages
    std::vector<int64_t> end;                     ///< stage i runs the layers from end[i - 1] (0) below end[i]
    std::vector<strata::core::GpuPlanSink*> plan;
    std::vector<const uint8_t*> cache_base;
    std::vector<const uint64_t*> cache_slot_off;
    std::vector<int> pcie_num;

    // One slot even without a split: PcieAuto writes pcie_num[0] on a single card (fix_pcie_share, pcie_auto_step).
    SplitDrive() { resize(1); }

    /// Size every per-stage array at once.  There is no fixed cap: the only bound is the number of visible GPUs
    /// (each stage must own a distinct device), so a split can use every card the runtime reports.
    void resize(int stages) {
        n = stages;
        end.assign((size_t) stages, 0);
        plan.assign((size_t) stages, nullptr);
        cache_base.assign((size_t) stages, nullptr);
        cache_slot_off.assign((size_t) stages, nullptr);
        pcie_num.assign((size_t) stages, 0);
    }
};
void drive_pool_split_impl(void* user, const float* x_f, const int32_t* ids, int64_t n_tok, int64_t k, float* out,
                           int64_t layer, strata::kernels::cpu::NativeArithmetic arithmetic) ;
void drive_pool_split(void* u, const float* x, const int32_t* ids, int64_t n, int64_t k, float* out, int64_t l) ;
void drive_pool_split_invariant(void* u, const float* x, const int32_t* ids, int64_t n, int64_t k, float* out, int64_t l) ;

/// Layer split across GPUs: a later stage on its own device, with its own copy of the dense weights, a session, an
/// expert cache for its layers, a verify window and a prompt path; the last one also holds the head (the drafter
/// lives on its device too).
struct GpuStage {
    explicit GpuStage(const strata::execution::RuntimePolicy& config)
        :ver(config),ver_b(config),sp(config){}
    int dev = 0;
    int64_t lb = 0, le = 0;
    double pcie_frac = 0.0;
    double link_gbps = 0.0;   ///< this card's probed host->device bandwidth (PcieAuto's per-stage share)
    strata::memory::WeightStore weights;                 ///< its dense weights (arena + table)
    strata::core::NativeDense dense;
    strata::core::NativeHead head;
    strata::core::SessionState ss;
    strata::memory::Workspace ss_arena;                  ///< this stage's session arena owner
    strata::rt::Stream stream = nullptr;
    strata::core::ExpertCache cache;
    std::vector<std::pair<int32_t, int32_t>> profile;   ///< its layers' share of the profile, hottest first
    int32_t* d_res = nullptr;                            ///< the residency table on its device
    strata::core::Verifier ver;
    strata::core::Verifier ver_b;                        ///< --pipeline-windows: the odd windows' verifier
    strata::prefill::Prefill sp;
    strata::rt::Stream adapt_stream = nullptr;
    strata::rt::Event adapt_ev = nullptr;
    bool adapt_live = false;                             ///< swaps of this request are in flight on it
    int32_t* mrope = nullptr;                            ///< --vision: the image-position table on its device
};

// what a refusal on the RAM guard says it had: "900 MiB available, source cgroup" (the smallest of MemAvailable, the
// cgroup limits above the engine and --memory-limit-mib; see strata/core/conversation_memory.hpp)
std::string ram_note(const std::optional<strata::core::HostMemoryReading>& mem) ;

// ---- issue #31: what the watchdog prints before it stops a stalled engine
struct MemSample {
    unsigned long long faults = 0, rss_mib = 0, avail_mib = 0, commit_mib = 0;   // faults: hard (Linux) / all (Windows)
};
MemSample mem_sample() ;

// the stage the watchdog names: "<where> <detail>", and the prompt chunk a batched read is in (#251)
// #1407: the file tier's activity as the OS counts it (Linux: major page faults and bytes read from storage). The #29
// watchdog treats a growing count as "the step is slow, not stuck": a prompt layer whose experts are re-read from the
// pack (low RAM, mmap experts) can take minutes while the heartbeat stands still. Zero where unavailable.
uint64_t file_tier_activity() ;

std::string stage_text() ;

// #605: whether `path` is on a rotational disk (1), not (0) or unknown (-1), from sysfs; `dev` is the disk's name
int on_rotational_disk(const std::string& path, std::string& dev) ;

// #605: the engine's threads in uninterruptible sleep (state D - almost always waiting for the disk), and where
// (wchan): 16 threads in blk_io_schedule is a disk that cannot keep up, not a deadlock in the engine
void disk_wait_threads(std::FILE* f) ;

// #2824: what the drive under `path` reads at, GB/s, for the prompt planner (it prices the file set a chunk re-reads).  Linux:
// rotational disk 0.15, NVMe 2.5, other 0.45 (SATA); elsewhere 1.5.  STRATA_SSD_GBPS overrides.  `why` says where it came from.
double drive_read_gbps(const std::string& path, std::string& why) ;

// --pipeline-windows: what the watchdog prints about the pipelined decode loop (set while it runs)
struct PlDiag {
    strata::core::Verifier* v[2][2] = {};
    std::atomic<int> a_seq{0}, a_bits{0}, b_bits{0}, d_bits{0}, chain_kind{0}, doomed{0}, ending{0}, chain_live{0};
    std::atomic<long long> iters{0};
};
inline PlDiag g_pl_diag;
void pl_diag_print(std::FILE* f) ;

// #1341 #964: CUDA_LAUNCH_BLOCKING=1 in the environment.  A verify window's graph waits on the GPU for flags the host
// raises once cudaGraphLaunch has returned, and a blocking launch returns only when the graph has finished, so the
// first window never ends (the batched prompt path has no such wait and runs).  HIP's own switches are not checked.
bool launch_blocking() ;

/// #2065: the VRAM free when the current request began (-1 before the first); the stall report prints it, because a
/// card this full is the one measured cause of a window that never finishes (the driver pages GPU memory).
inline std::atomic<int64_t> g_req_vram_free_mib{-1};
/// The free VRAM the serve start-up line reported ("MiB of VRAM free with everything loaded"; -1 before it or when it did not run): the first
/// request's note is said only when the free memory fell since then or is under 512 MiB (strata/core/vram_request_notice.hpp).
inline std::atomic<int64_t> g_startup_vram_free_mib{-1};
/// 0.2.21 (QPERF): the auto expert cache's own measurement of what the load allocates after the cache.  Free MiB once the slots were written (-1: no
/// auto cache), the draft head and the other priced buffers bound after it, and what was priced for the rest.  The start-up line prints the difference.
inline std::atomic<int64_t> g_cache_free_after_write_mib{-1}, g_cache_priced_bound_mib{0}, g_cache_priced_late_mib{0}, g_cache_free_before_sizing_mib{-1};
/// AMD on Linux: the driver's paused-GPU counter (ms, strata/core/gpu_pause_time.hpp) when the current request began;
/// -1 before the first request, when not available, and in every other build.  Read once per request, never per step.
inline std::atomic<int64_t> g_req_gpu_pause_ms{-1};
int64_t gpu_pause_now() ;
/// The same counter when the engine last went idle (READY, then the end of every request): the next request's begin reports a pause that
/// happened in between.  Only the request loop's thread touches it.
inline strata::core::GpuPauseIdle g_gpu_pause_idle;
inline constexpr int64_t kVramSafeMib =
    512;

/// Round 0216 (STRIX-NEXT): true on an integrated GPU (a Strix Halo) whose expert complement is page-locked in RAM.  There the free figure the
/// serve checks read counts that pinned memory about twice (the figure is the driver's hipMemGetInfo, src/core/device.cu only lowers it by the DXGI
/// budget gap: 12,244 MiB after the cache, then 2.0 x the complement + 691 MiB less once it is pinned; RESULTS-STRIX2.md), so it reads 0 on a start
/// that works and a larger --vram-reserve-mib only moves experts from the cache into the complement.  The checks say so instead of advising a reserve.
inline std::atomic<bool> g_uma_pinned_complement{false};


void stall_report(std::FILE* f, uint64_t layers_during) ;

/// One more launch with the prompt path's buffers in place: a 64 MiB allocation, a stream, a fill and a wait.  On an integrated GPU whose pool is full the driver cannot
/// build the command buffer ("PAL failed to submit CMD") and every later launch fails with "unspecified launch failure"; this finds it before the prompt is read.
bool uma_launch_probe(std::string& why) ;

/// Integrated GPU (Strix Halo), the prompt path's own buffers, a chunk above the 16384 default that the person or the environment named: the unified pool reads 0 MiB free
/// on a start that works, so how much room is left cannot be read, and 32768 on a UD-Q4_K_XL cache that fills the pool takes the last of it (the driver then cannot create a
/// stream, and the context is unusable from then on: HIP 719 at the first launch, after the prompt was read).  So once the buffers are in place one stream, fill and wait are
/// tried; if they fail the engine says so in one line and ends, before any prompt is read, instead of dying after the prefill.  It cannot step down in the same process (the
/// failed context aborts on the first call that touches it).  Never for the 16384 default, a chunk that borrows cache slots, or a discrete GPU.  STRATA_PF_OWN_PROBE_OFF=1 skips it.
void uma_refuse_chunk_if_full(int64_t chunk, bool borrows, double cache_gib) ;

/// STRATA_TRACE=1: the VRAM left at a step of the startup (finds what fills the card after the cache is sized)
void mem_mark(const char* where) ;

/// #463's A/B: STRATA_ADAPT_NOWAIT=1 lets a verify window start before the adaptive tier's copies have landed (0.1.37)
bool adapt_nowait() ;

/// #463 without the stall: a verify window takes the adaptive tier's previous swaps only once they are this many windows
/// old, and then waits for their copies (which have landed by then).  The window that first computes a swapped-in expert on
/// the GPU depends only on the window count, as with #463's wait, so the answers are as reproducible.  Default 1 = #463 and
/// 0.1.39 (the very next window waits for the copies: ~4.6 ms per window on an RTX 2060 SUPER over PCIe 3.0 x8); lag 2 is
/// opt-in (STRATA_ADAPT_LAG=2).  The batch paths, --pipeline-windows and the peer tier are not lagged.  (#764)
int adapt_lag() ;

/// STRATA_ADAPT_OVERLAP=1: the adaptive tier's copies land while the next decode window already runs.  The window
/// sees the swapped-in experts as resident from its first layer, exactly as after #463's wait (so the tokens are the same
/// ones); what changes is only when the bytes arrive: the copies go in layer order and the verify window holds a layer's
/// plan back until that layer's copies have landed (AdaptGate in strata/core/verify.hpp).  The ~10 ms a 96-swap round
/// took at the next window's start (PCIe 3.0 x16, Q2_0) is then hidden behind the window.  Opt-in on every backend
/// (=1 turns it on); the startup log names the state, and why when it cannot run.
inline constexpr bool kWinHip = false;
inline constexpr bool kHipBuild = true;
bool adapt_overlap() ;

/// --draft-costs: what a learned draft cost table is valid for.  The engine version and backend, every visible card (name, compute
/// capability, memory), the driver and runtime versions, the adaptive tier's timing switches and the cost-aware window, and the
/// engine's own command line (a file argument by its name and size, so a moved install keeps its table and another model file does
/// not), without the table's own flags.  Any change re-learns the table once; nothing in it changes from start to start.
std::string draft_costs_key(int argc, char** argv, const std::string& extra, bool spec_cost) ;

/// STRATA_ADAPT_FETCH (opt-in; 2 is the default of a compute capability 12.x card with 16 GiB or less, see nv_defaults.hpp): 1 = the PCIe share also admits into the VRAM tier (ExpertDispatch::fetch_admit), beside
/// the tier's own copies from RAM; 2 = instead of them (the tier's counts still decay).  STRATA_ADAPT_FETCH_MIN and
/// STRATA_ADAPT_FETCH_MARGIN: the admission's thresholds (default 1 and 0.5).
int adapt_fetch() ;

/// STRATA_ADAPT_FETCH_DMA (opt-in, default 0): allow DMA copy engine (pcie_mode=0) to write admitted experts directly
/// into VRAM cache slots via dst2; when unset/0, --pcie-mode auto and --pcie-mode dma keep upstream behavior.
bool adapt_fetch_dma() ;

/// ExpertDispatch::evict_sync where the tier does not wait for its copies; STRATA_ADAPT_EVICT_SYNC=0 turns it off.
bool adapt_evict_sync() ;

/// STRATA_ADAPT_CHECKRES=1: before a verify window, the device's residency table read back into `back` and
/// compared with the host's (the pool's plan); the mismatched entries, the first ones reported.
int64_t res_check(const int32_t* d_res, const std::vector<int32_t>& host_res, std::vector<int32_t>& back,
                  int64_t n_expert, int64_t window) ;

/// #3797: when the engine cannot start for lack of GPU memory, the cards' free and total memory and the largest other
/// programs that hold some, as a warning added to the message that says it (program/gpu_report.hpp). Best effort: a
/// card that cannot be asked, or a driver that does not list its programs, is left out or said so; it never changes the
/// failure and never throws. `devices`: the CUDA ordinals to report (duplicates are skipped).
void print_startup_gpu_report(const std::vector<int>& devices) ;

/// The pre-launch hook's patch: the changed entries of the host's residency table (`idx`) as (index, entry) pairs into
/// the mapped `pairs` (room for `cap`); their count, or -1 when they do not fit (then the whole table goes up).
int64_t res_patch_pairs(const std::vector<int32_t>& idx, const std::vector<int32_t>& host_res, int32_t* pairs, size_t cap) ;

/// Mapped host memory for res_patch_pairs (portable: every card of a layer split reads it), or null.  The kernels read
/// it at the host's address: each of `devs` (-1: the current device) must map it there, else the whole table goes up.
int32_t* res_pairs_alloc(size_t cap, const std::vector<int>& devs) ;

/// --adapt-async: one background job at a time (the asynchronous adaptive tier's copies and memcpys).  `post` hands
/// it over, `idle` says whether it has finished; the owner never posts while a job runs.
class JobThread {
public:
    JobThread() : th_([this] { loop(); }) {}
    ~JobThread() {
        { std::lock_guard<std::mutex> lk(mu_); quit_ = true; }
        cv_.notify_one();
        th_.join();
    }
    JobThread(const JobThread&) = delete;
    JobThread& operator=(const JobThread&) = delete;
    void post(std::function<void()> f) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            job_ = std::move(f);
            has_ = true;
            done_.store(false, std::memory_order_release);
        }
        cv_.notify_one();
    }
    bool idle() const { return done_.load(std::memory_order_acquire); }
    void wait() const { while (!idle()) std::this_thread::yield(); }
private:
    // The second logical processor of the last physical core that has two: an SMT sibling no pool worker or host loop
    // is pinned to (the pool takes the first of every core but the first, the host the first core), or -1.
    static int smt_spare_cpu() {
        return -1;
    }
    void loop() {
        // the job's memcpys stay off the host's core and the pool's: by default the spare SMT sibling of the last
        // two-thread core (Windows); STRATA_ADAPT_JOB_CPU=<logical cpu>, or -1 for no pinning.  Without either, --aux-cpus
        // (off by default) puts the thread on the spare CPUs; an explicit STRATA_ADAPT_JOB_CPU is the user's word over it.
        strata::platform::name_this_thread("strata-adapt-job");
        const char* c = ::strata::program::RuntimeConfig::value("STRATA_ADAPT_JOB_CPU");
        const int cpu = c != nullptr ? std::atoi(c) : smt_spare_cpu();
        if (cpu >= 0) (void) strata::kernels::cpu::pin_current_thread(cpu);
        if (c != nullptr) strata::aux_cpus::note_owned_thread();
        else if (cpu < 0) strata::aux_cpus::pin_current_thread();
        for (;;) {
            std::function<void()> f;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return has_ || quit_; });
                if (!has_) return;
                f = std::move(job_);
                has_ = false;
            }
            f();
            done_.store(true, std::memory_order_release);
        }
    }
    std::mutex mu_;
    std::condition_variable cv_;
    std::function<void()> job_;
    bool has_ = false, quit_ = false;
    std::atomic<bool> done_{true};
    std::thread th_;   // last: started once the members above exist
};

// ---- --serve's conversation cache.  A chat or an agent sends the whole conversation again with every request, and
// reading it again is what made a long session wait minutes for every turn.  What a sequence leaves behind splits in
// two, and only one half needs copying:
//   * POSITIONAL state - the KV cache of the 12 QSA layers and their pooled indexer keys, the draft layer's KV.  A
//     cell is written once for its position and read only by later positions (the block scores take `dead` for the
//     block being filled, never its pooled row), so rewinding to a position just means writing from there again.
//   * RUNNING state - the 36 GDN recurrences and conv histories, each QSA layer's indexer tail (the unfinished
//     block's raw keys) and the PLE's normalized history.  Each describes "everything so far" and cannot be
//     rewound, so a checkpoint is a copy of exactly these: ~118 MB, the same set the verifier snapshots to roll
//     back rejected drafts.
// A checkpoint is only valid while the positional cells below it still hold ITS tokens, so the serve loop keeps
// just the checkpoints that are prefixes of the tokens the session holds now.
using ImgKey = strata::core::ConversationImageKey;
using ConvCheckpoint = strata::core::ConversationCheckpoint;

uint64_t fnv1a(const void* data, size_t n, uint64_t h = 1469598103934665603ull);

using ConvStateSizes = strata::core::ConversationStateSizes;

ConvStateSizes conv_state_sizes(const strata::core::ModelGeometry& g, const strata::core::SessionState& ss) ;

/// Copies the running state out (this session's carve only).  The caller has synchronized the device.
bool checkpoint_save(ConvCheckpoint& c, const strata::core::SessionState& ss, const strata::core::ModelGeometry& g) ;

/// #3350: a conversation checkpoint is an optimization, like parking.  After a failed save: true when the failure was
/// only the copy's memory (a host or driver allocation, which does not stick), so the caller goes on without that
/// checkpoint; false when the GPU itself is unwell (a sticky error comes back from the synchronize), which still ends
/// the request as before.
bool checkpoint_failure_is_survivable() ;

/// Puts a checkpoint's running state back; the positional cells below it are the caller's to guarantee.
bool checkpoint_restore(const ConvCheckpoint& c, strata::core::SessionState& ss, const strata::core::ModelGeometry& g) ;

/// STRATA_CKPT_POOL: the storage of dropped checkpoints, for the next save or slot copy to reuse.  `give` keeps a
/// checkpoint's vectors (its tokens, pictures and marks cleared), `take` hands one back (an empty checkpoint when none
/// is kept).  At most `cap` are kept (a batch admission drops and takes about two; STRATA_CKPT_POOL=N), the rest are
/// freed as before.
class CheckpointPool {
public:
    explicit CheckpointPool(bool on, size_t cap = 2) : on_(on), cap_(cap) {}
    /// Sets the switch and the cap once the serve loop knows its cache (before the first give or take, on the host thread)
    void configure(bool on, size_t cap) { std::lock_guard<std::mutex> lk(mu_); on_ = on; cap_ = cap; }
    bool on() const { return on_; }
    size_t cap() const { return cap_; }
    size_t held() { std::lock_guard<std::mutex> lk(mu_); return free_.size(); }
    /// The bytes of the kept checkpoints (idle memory), and giving them back to the system, newest first
    size_t idle_bytes() const { std::lock_guard<std::mutex> lk(mu_); size_t n = 0; for (const ConvCheckpoint& c : free_) n += c.bytes(); return n; }
    size_t shrink(size_t want) {
        std::vector<ConvCheckpoint> out;   // freed outside the lock
        size_t given = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            while (!free_.empty() && given < want) { given += free_.back().bytes(); out.push_back(std::move(free_.back())); free_.pop_back(); }
        }
        return given;
    }
    void give(ConvCheckpoint&& c) {
        if (!on_ || c.shared_payload != nullptr || c.gdn.empty()) return;
        strata::core::conversation_checkpoint_join(c.gdn.data());
        clear_marks(c);
        std::lock_guard<std::mutex> lk(mu_);
        if (free_.size() < cap_) free_.push_back(std::move(c));
    }
    ConvCheckpoint take() {
        std::lock_guard<std::mutex> lk(mu_);
        if (!on_ || free_.empty()) return ConvCheckpoint{};
        ConvCheckpoint c = std::move(free_.back());
        free_.pop_back();
        return c;
    }
    /// v.erase(remove_if(v, drop)) with the dropped ones given to the pool (the kept ones keep their order)
    template <class Drop> void erase_if(std::vector<ConvCheckpoint>& v, Drop drop) {
        size_t w = 0;
        for (size_t i = 0; i < v.size(); ++i) {
            if (drop(static_cast<const ConvCheckpoint&>(v[i]))) { give(std::move(v[i])); continue; }
            if (w != i) v[w] = std::move(v[i]);
            ++w;
        }
        v.erase(v.begin() + (std::ptrdiff_t) w, v.end());
    }
private:
    static void clear_marks(ConvCheckpoint& c) {
        c.ids.clear(); c.imgs.clear(); c.used = 0; c.pinned = false; c.dev_tag = 0;
        for (ConvCheckpoint& part : c.stage_parts) clear_marks(part);
    }
    bool on_;
    size_t cap_;
    mutable std::mutex mu_;
    std::vector<ConvCheckpoint> free_;
};

/// What the conversation cache counts as the park pools' idle memory (ConversationCache::set_pool): the segment pool's resident
/// bytes that no image uses, and the checkpoint pool's kept checkpoints.  Giving back takes the arena first (it is the cheaper to
/// top up again), then the checkpoints.
class ParkPoolsBudget final : public strata::core::SegmentPoolBudget {
public:
    ParkPoolsBudget(strata::core::SegmentPool* seg, CheckpointPool* ck) : seg_(seg), ck_(ck) {}
    size_t idle_bytes() const override { return (seg_ ? seg_->idle_bytes() : 0) + (ck_ ? ck_->idle_bytes() : 0); }
    size_t shrink(size_t want) override {
        size_t given = seg_ ? seg_->shrink(want) : 0;
        if (given < want && ck_) given += ck_->shrink(want - given);
        return given;
    }
private:
    strata::core::SegmentPool* seg_;
    CheckpointPool* ck_;
};

/// STRATA_CKPT_THREADS: runs job(0) on the calling thread and job(k), k = 1..n-1, on persistent thread k at the same
/// time, and returns when all have.  The threads live as long as this object: a short-lived thread would leave its
/// private copy stream behind on every device it used (conversation_detail::copy_nonblocking).  A thread inherits the
/// host thread's one CPU (aux_cpus.hpp), where the copies would only take turns, so each first goes to the aux CPUs
/// (--aux-cpus) or else to every CPU the process may use.  One caller at a time; a job does not throw.
class StageThreads {
public:
    StageThreads() = default;
    StageThreads(const StageThreads&) = delete;
    StageThreads& operator=(const StageThreads&) = delete;
    ~StageThreads() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        go_.notify_all();
        for (std::thread& t : threads_) t.join();
    }
    void run(size_t n, const std::function<void(size_t)>& job) {
        if (n == 0) return;
        {
            std::lock_guard<std::mutex> lk(mu_);
            while (threads_.size() + 1 < n) {
                const size_t k = threads_.size() + 1;
                threads_.emplace_back([this, k] { loop(k); });
            }
            job_ = &job;
            n_ = n;
            pending_ = n - 1;
            ++round_;
        }
        go_.notify_all();
        job(0);
        std::unique_lock<std::mutex> lk(mu_);
        done_.wait(lk, [&] { return pending_ == 0; });
        job_ = nullptr;
    }
    static void spread_current_thread() {
        // wide first: the mask the aux placement keeps as this thread's own is the one restore() puts back (a request
        // with aux_cpus=0), and the host's one CPU must not be it; wide = the process's CPU set from the start-up
        // (strata/platform/home_cpus.hpp)
        strata::platform::widen_to_home();               // the kernel keeps the CPUs the cgroup allows
        strata::aux_cpus::pin_current_thread();          // (a no-op while the feature is off)
    }
private:
    void loop(size_t k) {
        strata::platform::name_this_thread("strata-ckpt", (int) k);
        spread_current_thread();
        uint64_t seen = 0;
        std::unique_lock<std::mutex> lk(mu_);
        for (;;) {
            go_.wait(lk, [&] { return stop_ || round_ != seen; });
            if (stop_) return;
            seen = round_;
            if (k >= n_) continue;   // a round with fewer jobs than threads
            const std::function<void(size_t)>* job = job_;
            lk.unlock();
            (*job)(k);
            lk.lock();
            if (--pending_ == 0) done_.notify_all();
        }
    }
    std::mutex mu_;
    std::condition_variable go_, done_;
    std::vector<std::thread> threads_;
    const std::function<void(size_t)>* job_ = nullptr;
    size_t n_ = 0, pending_ = 0;
    uint64_t round_ = 0;
    bool stop_ = false;
};

// --control-vector-scaled: llama.cpp's `common_control_vector_load` (every file's `direction.<l>` times its scale,
// summed; layer 0 has none) and `llama_adapter_cvec::apply` with the projection-mode patch (project: the unit
// direction and its norm as the scale), into the tables `cvec_upload` takes.  `summary` is what INFO reports;
// `digest` identifies the uploaded tables, mode and range exactly (a session file is bound to it).
bool load_control_vectors(const Options& o, const strata::core::ModelGeometry& g, std::string& summary,
                          uint64_t& digest, std::string& err) ;

/// 0.1.43: PcieAuto also refines a layer split's shares, each stage by its own probed link.  0.2.10.1: on by default for a discrete CUDA card
/// (strata/core/pcie_share_rule.hpp), STRATA_PCIE_AUTO_SPLIT=0 restores the fixed probe share; HIP stays opt-in (=1), as does an integrated GPU.
bool pcie_auto_split_ok() ;

// 0.1.43: the HIP defaults of the decode speed push (route tail skip, measured PCIe share) were measured on gfx1201 (Radeon AI PRO
// R9700) and apply on gfx1200 / gfx1201 only; every other AMD part (gfx11, gfx906, ...) keeps its earlier behaviour.  CUDA: always true.
[[maybe_unused]] bool decode_defaults_arch_ok() ;

/// 0.1.44: the pipelined decode puts the drafter on the first stage's card by default where it was measured (gfx12; the HIP builds
/// only).  STRATA_MTP_STAGE0=0 / 1 decides either way.
[[maybe_unused]] bool mtp_first_default_on() ;

/// 0.2.7: gfx12 native packs start their decode miss split at 0.15 instead of the x16 share 0.55.  Measured on an R9700
/// (p620, IQ3_S, 24576 expert pairs of which 13207 resident): --pcie-frac 0.15 decodes 94.6 tok/s at 8K against 86.1 and
/// 84.4 against 67.2 at 32K (rotated pairs; at 64K the window is attention-bound and it is +4.7%); under serve/server.py a
/// short chat decodes 93.2 against 84.4.  The CPU lane rounds a missing expert's FP32 rows differently from the GPU lane,
/// so this changes bits; the first-token KL of 0.0 against 0.55 is 0.0013 mean with the same top-1 in 12 of 12 prompts
/// (below the engine's own implementation-noise scale).  An explicit --pcie-frac always wins, and
/// STRATA_PCIE_FRAC_DEFAULT=old restores the old share; the HIP-only gate keeps every CUDA build on its own measured
/// values.
[[maybe_unused]] bool pcie_share_gfx12_default() ;

// HIP outside gfx12: the same refinement, opt-in with STRATA_PCIE_FRAC_DEFAULT=auto (#2224), and on by default on discrete
// gfx103x (#4007) and discrete RDNA3 (gfx1100 / gfx1101 / gfx1102; STRATA_GFX11_DEFAULTS=0 or STRATA_PCIE_FRAC_DEFAULT=old turns it off).
[[maybe_unused]] bool pcie_auto_fork_arch_ok() ;

// The effective host->device bandwidth of the PCIe link: copies from pinned host memory, as the expert arena's
// reads are.  The native default share (0.55) was measured on x16 links (~26-28 GB/s); a x8 card in a x8 slot
// carries about half of that.  Returns < 0 when the probe cannot run (then the caller keeps the default).
//
// #485: a single timed burst read an x16 PCIe 4 link (RTX A3000 laptop) at 18.5, 6.9 and 5.8 GB/s in three starts -
// a link still in a low-power state, other DMA, a context not yet up to speed - and the low reading set the share.
// Such a disturbance only ever slows a copy: nothing makes a correctly timed copy faster than the link carries.  So
// the same 1 GiB is now copied as four bursts of 256 MiB, timed one by one, and the fastest is the link's figure (the
// median would still follow a disturbance that lasts through half the bursts).  Each burst takes ~10 ms on an x16
// PCIe 4 link, so the probe takes no longer than the one 1 GiB burst did.  `samples`, when given, gets every
// burst's reading for the log.
inline double g_last_h2d_gbps = -1.0;   // the last probe's reading, for the prompt planner (#2824)
double probe_pcie_h2d_gbps(std::string* samples = nullptr);

// The PCIe share of the missed experts for a link measured at `gbps`: `base` (the share measured on x16 links) from
// 20 GB/s up, and below that in proportion to the bandwidth, so the time the link spends on its share stays about
// what the x16 share costs.  Continuous (#485): before, 19.9 GB/s gave 0.42 and 20.0 the full 0.55 (and 4.0 GB/s
// gave 0.08, 3.9 none), so a reading near either edge moved the share by a quarter of its range.  From 20 GB/s up
// (an x16 PCIe 4/5 link: ~26-28 GB/s) the share is unchanged.
double pcie_frac_for_gbps(double gbps, double base) ;

// --pool-affinity measure: `all` against `p-cores` on a hybrid CPU, timed on this pack's own experts.
//
// The pool's default layout puts a worker on every physical core, and a layer's experts are done when the slowest
// worker is.  Measured on a Core i7-13700K (8 P + 8 E), IQ3_XXS, RTX 5090, same prompt and build: `all` (15 workers)
// spent 6.7 ms per verify window in the pool and decoded 148 tok/s, `p-cores` (7 workers) 2.2 ms and 188-191 tok/s;
// in an earlier run of the same day `all` took 2.4 ms, so the difference is not constant.  Hence a measurement at
// start and not a rule.
//
// What is timed is the decode's own call: two missed experts of four tokens per layer (run_split_multi_native on
// blobs from the arena), every layer in turn, with the host spinning ~150 us between two layers as it does on the
// GPU's flags.  The two layouts take turns in kBlocks blocks and the medians are compared; `p-cores` is taken
// unless `all` is more than 10% faster (fewer threads wait on fewer cores when the two are close).  The layout
// changes no result, only where threads run.  It is one reading at start and is not repeated: on the same PC one
// server start in four read `all` as the faster layout (6.6 ms against 8.6), where the others read it 2.4 to 4 times
// slower.
strata::kernels::cpu::PoolAffinity measure_pool_affinity(strata::core::ExpertSource* src, int workers, bool host_works,
                                                         int tasks) ;

// HIP: the thread that warms hipBLAS's libraries while the expert arena loads (see warm_gemm_libraries); joined at exit.
inline std::thread g_warm_thr;
struct WarmJoin { ~WarmJoin() { if (g_warm_thr.joinable()) g_warm_thr.join(); } };

inline WarmJoin g_warm_join;

/// The ceiling of the CPU/PCIe miss share the auto rules use (PcieAuto, its start value and the later stages of a layer split) and the pool factor k
/// of the rule (strata/core/pcie_share_rule.hpp).  0.2.10.1 defaults on a discrete card: ceiling 0.95 and k falling with the pool rate (2 workers
/// 31 -> 63 tok/s, 4 workers 56 -> 79, a strong pool unchanged: k is 1.85 from 30 GB/s of expert bytes and the shares stay below 0.60); an integrated
/// GPU (Strix Halo and the other APUs, whose "link" is the shared memory) and STRATA_DEFAULTS=026 keep 0.60 and 1.85.  STRATA_PCIE_SHARE_MAX /
/// STRATA_PCIE_K_RULE=0 or 1 set either by hand.
double pcie_share_max() ;
double pcie_pool_k(double r) ;
bool pcie_fast_link_enabled() ;

// 0.1.42, CUDA single-GPU serve, no --pcie-frac: the share refined from what the CPU pool measures in the first decode
// windows.  The balance share of the missed experts is link / (link + CPU rate).  The link is the start-up probe; the CPU
// rate is the expert bytes over the pool's wall time per missed expert (ExpertDispatch::ms_run / multi_misses), which the
// engine already times.  The best shares measured with the route tail skip on (RTX 3060 0.15-0.20, Tesla P100 0.20, RTX
// A4000 flat from 0.15 to 0.40; the 0.1.41 rule gave 0.55, 0.29, 0.30) lie within one 0.05 step of link / (link + 1.85 x pool rate).
// Three updates at most (after 48, then 96 and 96 more windows), each rounded to 0.05, so a noisy window cannot move
// the share by less than a step and it stops moving after the third.  STRATA_PCIE_FRAC_DEFAULT=old keeps the 0.1.41 rule.
struct PcieAuto {
    static constexpr double kPoolFactor = 1.85;
    bool on = false;
    double link_gbps = 0.0, blob_bytes = 0.0;
    double mark_ms = 0.0;
    int64_t mark_jobs = 0;
    double acc_ms = 0.0;
    int64_t acc_jobs = 0;
    int acc_win = 0, updates = 0;
    void mark(double ms_run, int64_t jobs) { mark_ms = ms_run; mark_jobs = jobs; }
    /// After a decode window: the new share, or -1 while there is nothing to change.  `tc_us`/`rate` get the reading.
    double window(double ms_run, int64_t jobs, double cur, double* tc_us, double* rate) {
        if (!on) return -1.0;
        acc_ms += ms_run - mark_ms;
        acc_jobs += jobs - mark_jobs;
        mark(ms_run, jobs);
        ++acc_win;
        if (acc_win < (updates == 0 ? 12 : 48)) return -1.0;
        if (acc_jobs < 300) {          // too few missed experts to read the pool's speed (everything hits): look again
            if (acc_win >= 2000) on = false;
            return -1.0;
        }
        const double tc = acc_ms * 1000.0 / (double) acc_jobs;
        acc_ms = 0.0;
        acc_jobs = 0;
        acc_win = 0;
        if (++updates >= 3) on = false;
        if (!(tc > 1.0) || !(blob_bytes > 0.0) || !(link_gbps > 0.0)) return -1.0;
        const double r = blob_bytes / (tc * 1e-6) / 1e9;
        const double f = strata::pcie_share_for_fast(
            link_gbps, r, pcie_share_max(),
            strata::pcie_k_rule_default(spill_discrete_gpu(), strata::qwen_defaults_026(), ::strata::program::RuntimeConfig::value("STRATA_PCIE_K_RULE")),
            pcie_fast_link_enabled());
        *tc_us = tc;
        *rate = r;
        return std::fabs(f - cur) < 0.025 ? -1.0 : f;
    }
};

// ---- STRATA_EXPERT_NIBBLE=1 (strata/core/expert_nibble.hpp): the gate/up experts of IQ2_S / IQ3_XXS / IQ3_S layers as
// 4-bit codes in their VRAM slots.  Everything below runs only with the switch on.

/// The largest slot an expert cache can hold for this pack: the GGUF `max_blob`, or a converted layer's 4-bit slot when
/// that is larger (the sizings that count slots of the largest blob would otherwise come out short of a full cache and
/// leave converted experts out of VRAM, which the switch refuses).  `max_blob` exactly with the switch off.
uint64_t nibble_max_slot_bytes() ;

// A build without the 4-bit kernels (STRATA_EXPERT_NIBBLE_BUILT 0: HIP, Metal, a CUDA build without
// STRATA_EXPERIMENTAL_SM60): nibble_refusal refuses the switch, so no cache is ever converted and none of this is entered.
struct NibbleCache {
    int64_t n = 0;
    double seconds = 0;
    std::vector<std::pair<int32_t, int32_t>> pairs;
    bool active() const { return false; }
    bool begin(strata::core::ExpertCache&, int64_t, std::string& err) { err = "the 4-bit slots are not in this build"; return false; }
    bool add(int32_t, int32_t, int32_t, const uint8_t*, std::string& err) { err = "the 4-bit slots are not in this build"; return false; }
    bool finish(std::string&) { return true; }
    bool check(int32_t, int32_t, const uint8_t*, std::string& err) const { err = "the 4-bit slots are not in this build"; return false; }
    bool recheck(std::string&, int64_t& bad_layer) { bad_layer = -1; return true; }
};

/// Whether --peer-device names a second card.  Device 0 is one only when STRATA_PRIMARY_DEVICE puts the model on another card;
/// with the model on device 0, `--peer-device 0` stays off.
bool peer_on(const Options& o) ;

/// With STRATA_EXPERT_NIBBLE=1, why this start cannot have 4-bit slots (empty: nothing here stops it): what the build,
/// the GPUs, the environment and the options decide, before anything is allocated.  The full residency, the loans and
/// the prompt chunk are checked where they are known.
std::string nibble_refusal(const Options& o) ;


// #1425 #1549 #1629: --ple-io direct (the default) does unbuffered random reads of the n-gram table; on some drives
// (DRAM-less NVMe, Windows unbuffered I/O) they run at 34 MB/s or 4-8 tok/s and a prompt reads layer 1 for minutes.
// Rows per second of a short cold probe: a few batches of random rows through the same batched reader a prompt chunk
// uses, stopped after ~0.6 s. Returns <= 0 when nothing could be measured.
double ple_direct_rows_per_s(strata::kernels::PleTable& t) ;


// STRATA_SPEC_PROB=1 with the default (pick) gate: a draft that fails the confidence gate is still a proposal attempt, and the
// verifier gets the gated measure (core/gated_proposal.hpp).  That is exact only where the window choice cannot see a draw or a
// timing that the next rounds draw again.  Where it cannot be kept, say why and return false: the caller keeps the older rule
// (a warning, not a refusal).
bool gated_proposal_usable(bool serial_single_device, int lookup_chain, int adapt_swaps, bool pcie_share, bool own_window_rule,
                                  int window, double min_p) ;

// A draft at MTP cell c is sampled at counter c+1. The next target starts
// there and needs one final cell for its bonus. Cap BEFORE any proposal draw;
// a zero budget therefore means no attempt, never a discarded failed NULL.
class GatedDraftLimit {
public:
    GatedDraftLimit(strata::core::MtpDrafter& mtp, bool active, int configured_mtp,
                    int64_t next_target_pos, int64_t context_end)
        : mtp_(mtp), active_(active), configured_(configured_mtp - 1) {
        if (active_) {
            const int64_t room = std::max<int64_t>(0, context_end - next_target_pos);
            mtp_.set_max_drafts((int) std::min<int64_t>(configured_, std::max<int64_t>(0, room - 1)));
        }
    }
    ~GatedDraftLimit() { if (active_) mtp_.set_max_drafts(configured_); }
    GatedDraftLimit(const GatedDraftLimit&) = delete;
    GatedDraftLimit& operator=(const GatedDraftLimit&) = delete;
private:
    strata::core::MtpDrafter& mtp_;
    bool active_;
    int configured_;
};

// Prepare one gated window from the last successful producer result. Context room
// is fixed before consulting D; the producer was already capped before drawing.
// No max_new/output-cap shortening: the ordinary emission loop owns that limit.
bool prepare_gated_window(strata::core::gated::Packet& packet,
                                 const strata::core::MtpDrafter::DraftResult& generation,
                                 strata::spec::SuffixDrafter& suffix, const strata::spec::DraftPolicy& policy,
                                 bool suffix_enabled, bool initial, int room, int configured_mtp,
                                 int vocab, float threshold, const int32_t* q, const int32_t* drafts,
                                 const float* scores, int32_t* suffix_tokens, int& match, std::string& err) ;

// #4350: after a fatal GPU error (an illegal memory access, a launch failure) the device context cannot be used again, and unwinding the
// destructors on it can hang until the stall watchdog (#224).  A failed decode window / commit therefore ends the engine at once when the
// runtime holds a sticky error, with "ERR fatal GPU error: ..." as its last stdout line: the server fails the request in flight with a 503
// and starts the engine again on the next request, like any engine death.
// STRATA_INJECT_FATAL=N (a test hook, off when unset): the Nth decode window fails with the text of a real fatal error, the same way.
[[noreturn]] void exit_gpu_fatal(const std::string& what) ;
void exit_if_gpu_fatal(const std::string& err) ;

// The client-cancel flag for the prompt read (the engine half of #962/#3675): the stdin reader thread and the
// in_shared stop flag live below where the E-9 on_chunk lambda needs the flag, so a file-scope atomic carries it.
inline std::atomic<bool> g_prompt_stop_req{false};

// STRATA_PEER_AUTONOMOUS runs a window with no host in it (include/strata/core/peer_autonomous_policy.hpp says when that is right):
// no STRATA_ADAPT_OVERLAP=1 (the window would not wait for the adaptive copies; FORCE does not override), a main card of sm_120
// (FORCE overrides, for testers: the start never returned on sm_86 / sm_89 pairs), and every expert on one of the two cards (an
// expert on neither is computed by nobody, so its rows would be stale or zero and the answer would differ; LOSSY accepts that).
// Otherwise one log line and the normal peer path.
void peer_autonomous_guard(strata::core::PeerExperts& peer, const std::vector<int32_t>& host_res, int64_t n_layers, int64_t n_expert) ;

// --deterministic / STRATA_DETERMINISTIC=1 (opt-in, off by default; ioq-sweep 2026-12-01): which experts of a token run on the CPU and which on the GPU depends on timing
// (the adaptive tier's copies landing, the prefill's CPU share), and the CPU and GPU kernels do not give the same last bits, so two runs of the same prompt can diverge.
// This mode computes every missed expert on the GPU (--pcie-frac 1 when none is given), keeps the prefill's CPU share off (STRATA_PREFILL_CPU_SHARE=0 when it is not set) and fixes the
// draft policy's window sizes (STRATA_SPEC_FIXED=1 when it is not set; a window's size is a batch shape, and the live round times would pick it): 6 of 6 runs gave the same tokens, and two runs
// with STRATA_LOGITS_DUMP the same logits byte for byte (RTX A6000, IQ3_S pack, MTP spec 4, default cache; decode about 3% slower than the default flags).
inline bool g_deterministic = false;
// STRATA_REPEATABLE=1 (opt-in, prepared for the owner's decision on a repeatable default, KQP-TAKE 0.2.34): the same tokens on every run
// whatever the RAM free at start-up.  --deterministic's "every miss on the GPU" only reaches the misses whose blobs sit in the pinned RAM
// complement (the in-graph copy kernel reads them through its device alias); the complement is sized by the free RAM, so the CPU / GPU
// split, and the tokens, still follow it.  This mode keeps every non-resident miss on the CPU instead (--pcie-frac 0 when none is given),
// so the split depends only on the GPU cache.  The adaptive swaps stay on: for one chat their rounds fall at fixed windows of the one
// request (no adaptive overlap, which is timed), so the cache, and the tokens, repeat.  The prefill's CPU share is off and the window
// table fixed, as --deterministic.  What it promises: the same answer for a single chat on the same card, whatever the RAM state;
// parallel chats can still differ, because batched arithmetic depends on how the chats overlap (a later chat's prompt chunks fall
// between the earlier chats' decode windows by timing; RTX 3090, every expert resident, a fixed arrival order: 8K chats still differ
// between rounds).  Freezing the adaptive tier was measured and dropped: it does not fix that, and it costs decode (R9700 8% at 4K,
// RTX 5070 about half the short decode, --batch 4 -11..-17%).  Measured: RTX 5070 (Qwen4 GSQ-RCO-Q4_K_S, 4K prompt, 128 ids), pinned
// budgets 1 and 8 GiB give byte-identical logits, short decode 205 vs 197 tok/s default; R9700 (Ultra) 3 of 3 starts the same, d4k
// 148.0 vs 149.7 tok/s; the numbers are in phaseA-tests\kqp-take.  It wins over --deterministic's --pcie-frac 1.  Measured per request:
// over several requests in one process the adaptive tier's swap history can still move an answer (R9700 Ultra, 1.2K -> 4K -> 16K, the
// tier on); with the tier frozen (--adapt-every 100000 --adapt-swaps 0) those runs were bit-equal.
inline bool g_repeatable = false;


}  // namespace strata::program::generate_detail
