// src/kernels/cuda/sampler.cu - P2.S2: the sampler chain, in llama.cpp's order.
//
//     penalties -> top_k -> top_p -> min_p -> temperature -> pick
//
// THE ORDER IS THE WHOLE CONTENT OF THIS FILE.  llama.cpp builds its chain by walking `params.samplers`, whose
// default is { PENALTIES, DRY, TOP_N_SIGMA, TOP_K, TYPICAL_P, TOP_P, MIN_P, XTC, TEMPERATURE } (`common/common.h`
// at 3cf03257) - ONE penalties stage, first, and TEMPERATURE AFTER THE TRUNCATION FILTERS.  (Issue #53: this file
// used to apply the penalties a second time after the temperature, and min_p before top_p - both taken from the
// order of the `case` labels in `common/sampling.cpp`, which is not the order the chain runs.)  Every order
// produces a valid token, so only a comparison at the distribution level can tell them apart; the parity test
// does that against an independently computed distribution.
//
// `sampler_greedy_kernel` is the plain argmax, one block per token over the vocabulary (on sm_90+ without penalties,
// `sampler_greedy_cluster_kernel`: the same token from a cluster of 8 CTAs per row).  The sampled chain has
// three implementations that pick the same token, bit for bit:
//   - the SPLIT top_k (default): `sampler_split_part_kernel` cuts each row into 4,096-logit blocks over the whole
//     GPU, each keeps its own top_k, and `sampler_split_merge_kernel` merges those lists and runs the tail;
//   - `sampler_one_block_kernel` (`STRATA_SAMPLER_ONE_BLOCK=1`, and the fallback when the split cannot run): one
//     block per token, `top_k` block-argmax rounds, each over the logits after the previous pick;
//   - `sampler_kernel` (`STRATA_OLD_SAMPLER=1`), the kernel of engine 0.1.20, kept as the reference.
// The two new ones share `sampled_tail_warp` (top_p / min_p / temperature / draw on one warp).
#include "strata/platform/runtime.hpp"
#include "strata/ace/kernel_refs.hpp"
#include "strata/quant/host_blocks.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/core/coupled_draft.hpp"
#include "strata/core/spec_prob.hpp"
#include "strata/core/spec_proposal.hpp"
#include "strata/core/emulate.hpp"
#include "strata/core/kqp_amd.hpp"
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

namespace strata::kernels {
namespace {

// Philox 4x32-10, the counter-based generator the phase asks for.  Counter-based matters because it makes the
// stream a function of (seed, position) rather than of how many draws came before - so a batch can be sampled
// in any order and a run is reproducible.




// GUMBEL-MAX COUPLING (STRATA_SPEC_GUMBEL=1, ported from llama.cpp-lab's --spec-coupled, lab PRs #26/#30).  The pick
// is argmax_i p_i / E_i with E_i = -log(u_i) ~ Exp(1) and u_i a hash of (seed, counter, TOKEN ID) - exactly
// equivalent to argmax(log p_i + Gumbel_i), so it is an exact sample of p.  Unlike the inverse-CDF pick over a
// probability-sorted list, the noise a token gets does not depend on which other tokens survived the cut, so a
// drafter whose candidate set differs from the target's still agrees with it on the tokens they share ("support
// invariant").  The MTP drafter keys on the draft's token id (via sub_to_id), the target on its row's token id.


// `count_in_history` and the penalty application, transcribed from `llama_sampler_penalties_apply`.
// The repeat penalty MULTIPLIES for non-positive logits and DIVIDES for positive ones - dividing
// unconditionally is the natural reading of the source paper and it INVERTS the penalty on half the
// vocabulary.  The presence penalty is `float(count > 0)`, a boolean, not the count.




/// **THE GREEDY ARGMAX, ONE BLOCK PER TOKEN, COVERING THE VOCABULARY.**
///
/// **WHY THIS IS A SEPARATE KERNEL AND NOT A BRANCH.**  `sampler_kernel` is launched as a grid over TOKENS
/// with 64 threads and a `if (t >= n_tokens) return;` at the top.  The decode path has `n_tokens == 1`, so
/// that launch was `<<<1, 64>>>`, 63 threads exited on the first line, and ONE THREAD walked all 248,320
/// logits in a dependent loop on one SM of 48.  Measured in isolation (`bench/micro/sampler_cost.cu`):
/// **3.11 ms per token**, 5.7% of an ~54 ms token, and the whole of round 309's `sample` phase - the two
/// synchronisations around it are 0.03 ms each.
///
/// The obvious repair is to parallelise the scan inside `sampler_kernel`, and it is WRONG: with one thread
/// per token, a block reduction over the vocabulary has nothing to reduce, and the threads that returned
/// early are not there for `__syncthreads` or `__shfl_down_sync`.  The first attempt did exactly that and
/// produced the token `5120` thirty-two times.  The grid has to be over tokens with the BLOCK over the
/// vocabulary, which is a different launch configuration and therefore a different kernel.
///
/// **THE TIE RULE IS UNCHANGED AND THAT IS THE WHOLE CORRECTNESS ARGUMENT.**  The serial scan walked `v`
/// ascending with `if (s > bv)`, so the LOWEST index wins a tie.  Each thread keeps that rule over its own
/// strided subset and the reduction resolves two candidates by taking the larger value and, on equality, the
/// SMALLER index - the same total order, so `sampler_parity` and C1 see no change.



/// **THE SAMPLED PATH, ONE BLOCK PER TOKEN.**  The kernel below replaced a version that ran the whole chain
/// in ONE THREAD per token (`<<<ceil(T/64), 64>>>`, so a 4-token window fielded four threads): `top_k` alone
/// was `k` sequential scans of the vocabulary with an inner sweep over the already-taken list - 20 x 248,320
/// iterations of dependent work on one SM - and a verify window measured **1.6 s in the sampler**, which made
/// every temperature-bearing request ~30x slower than a greedy one.  The selection is `k` argmax rounds, and
/// an argmax over the vocabulary parallelises exactly like `sampler_greedy_kernel` (block over the vocab), so
/// the rounds run back to back inside a block-per-token launch: the per-token cost falls to
/// `k x n_vocab / 1024` plus `k` block reductions.
///
/// THE SEMANTICS ARE THE SERIAL ONES, EXACTLY.  Each round's argmax resolves ties to the LOWEST index (the
/// serial scan's strict `>` keeps the first maximum it meets), so the kept sequence - both its set and its
/// order - is unchanged; `top_p`'s cut reads that order in double arithmetic as before; temperature and the
/// Philox draw apply after the cut.  `sampler_parity` pins all of it against the host reference.
///
/// **KEPT AS THE REFERENCE, BEHIND `STRATA_OLD_SAMPLER=1`.**  Two costs remain in it: the `taken`
/// sweep is O(k) per logit per round, O(k^2 x n_vocab) per row (47 M shared-memory compares at k = 20, 500 M at
/// 64), and the double-precision tail runs on all 1,024 threads where one warp suffices - GeForce issues FP64 at
/// 1/64 of FP32.  The kernels after this one remove both and select the same list in the same order.


// ---- the same list, in the same order, without the `taken` sweep ----
//
// THE SELECTION ORDER.  `sampler_kernel`'s rounds rank a candidate (value, id) before (value', id') when value >
// value', or value == value' and id < id' - each thread's ascending scan keeps the first maximum it meets (strict
// `>`), and the reductions resolve a tie to the lower id.  That is a strict total order (-0 and +0 compare equal and
// fall to the id, as there), so round i picks the i-th logit of the order.  NaN and -inf are never picked (`s > bv`
// from -inf fails); a round that finds nothing yields the SENTINEL (-inf, n_vocab), stored as id 0.

constexpr int kSelMax = 64;               // the widest top_k list, `sampler_kernel`'s KMAX
constexpr unsigned kFullMask = 0xFFFFFFFFu;

// top_k 1..64 as given; 0 ("off") and anything wider keep 64; never more than the vocabulary
 int sampled_k(int top_k, int n_vocab) {
    int k = (top_k > 0 && top_k < kSelMax) ? top_k : kSelMax;
    return k > n_vocab ? n_vocab : k;
}

// (bv, bi) <- the first of (bv, bi) and (ov, oi) in the selection order


// The first of the warp's 32 candidates, left in EVERY lane.  An XOR butterfly is exact here: "the first of two" is
// associative and commutative in a strict total order (two lanes never hold different candidates that compare
// equal - an id is in one lane at most, and two sentinels are the same pair), so every lane ends with the same pair.


/// **THE TAIL ON ONE WARP, WITH `sampler_kernel`'S ARITHMETIC.**  `sel_ids` / `sel_logit` (shared, `k` entries) are
/// the top_k list in selection order; the 32 lanes of one warp call this and lane 0 writes `out[t]`.  The old tail
/// ran on all 1,024 threads, each computing the same ~4k double `exp`s - FP64 issues at 1/64 of FP32 on GeForce.
/// Here the lanes share the `exp`s (one per entry, into `ex`) and then the quotients, and lane 0 alone runs the two
/// ORDERED sums and the two cumulative scans.  Every double is the one the old chain computed: the same `exp` of
/// the same argument, the sums in the same order, `cum += e / sum` with the same correctly rounded quotient - so
/// the cut, the survivors and the pick are the same.  (`n_keep == 0`, reachable only with min_p > 1, which the
/// callers clamp, read `sel_ids[-1]` in the old tail; it reads `sel_ids[0]` here.)
/// kProb (the coupled draft only): lane 0 also writes the pick's probability under the final distribution to
/// `*prob_out`.  The sampler's own calls take kProb = false, whose code is the tail above, unchanged.


/// **THE ONE-BLOCK SAMPLED PATH: `sampler_kernel` WITHOUT THE `taken` SWEEP.**  Round i's candidates are the logits
/// strictly AFTER round i-1's pick in the selection order, `s < prev_v || (s == prev_v && v > prev_i)`, which is
/// exactly the set `taken` left: the picks so far are the first i of the order, so what comes after the last one is
/// what has not been picked.  The round is then the same block argmax with the same tie rule, so the list is the
/// same list in the same order.  An empty round leaves (-inf, id 0) as before, and every round after it is empty
/// in both versions (nothing after -inf beats -inf).  O(k x n_vocab) per row instead of O(k^2 x n_vocab), then warp
/// 0 runs the tail.  `STRATA_SAMPLER_ONE_BLOCK=1`, and the fallback when the split path cannot run.


// ---- THE SPLIT top_k.  `sampler_kernel` and the one-block kernel keep a row on ONE SM of 170 (5090) and walk its
// 248,320 logits k times.  Here a warp keeps the top_k of 1,024 logits held in registers, four warps make a block of
// 4,096 logits that merges their lists, and a row is 61 such blocks over the whole GPU; one warp per row then
// merges the 61 lists and runs the tail.  Exact, because the first k of a union are within the first k of each part
// and a merge of ordered lists is ordered - the selection order being a strict total order (above).
constexpr int kSplitPerLane = 8;                                // logits per lane, in registers
constexpr int kSplitWarpSpan = 32 * kSplitPerLane;              // 256 logits per logical 32-lane warp
constexpr int kSplitWarps = 16;
constexpr int kSplitBlockSpan = kSplitWarps * kSplitWarpSpan;   // 4,096 logits per block
constexpr int kSplitPartThreads = 512;                          // 4096 span / 8 per thread (kernel geometry)
constexpr int kSplitMaxBlocks = 64;                             // lists the merge holds: n_vocab <= 262,144
constexpr int kSplitMaxRows = 64;                               // rows per split launch (the scratch's bound)
// Static ACE_SHARED footprints of the two split kernels, checked against ACE device props.
constexpr size_t kSplitPartShmem = 128u * 4u + 1024u * 4u + 1024u * 4u + 128u;
constexpr size_t kSplitMergeShmem = 4096u * 4u + 4096u * 4u + 64u * 4u + 64u * 4u + 64u * 8u + 8u * 4u + 2u * 8u + 16u + 256u;
constexpr size_t kSplitVerifyShmem = 4096u * 4u + 4096u * 4u + 64u * 4u + 64u * 4u +
                                    64u * 8u + 64u * 8u + 8u * 4u + 2u * 8u + 4u + 256u;

struct SamplerDevShape {
    int wave = 32;
    int max_threads = 1024;
    size_t max_shared = 0;   // 0 = ACE 未报告，按未知处理
};
SamplerDevShape sampler_dev_shape() {
    static thread_local SamplerDevShape cache[16];
    static thread_local bool known[16] = {};
    int dev = 0;
    if (strata::rt::get_device(&dev) != strata::rt::Ok || dev < 0 || dev >= 16) {
        (void) strata::rt::last_error();
        return {};
    }
    if (!known[dev]) {
        strata::rt::DeviceProps p{};
        SamplerDevShape d;
        if (strata::rt::get_device_properties(&p, dev) == strata::rt::Ok) {
            if (p.warpSize > 0) d.wave = p.warpSize;
            if (p.max_threads > 0) d.max_threads = (int) p.max_threads;
            d.max_shared = p.max_shared_memory;
        } else {
            (void) strata::rt::last_error();
        }
        cache[dev] = d;
        known[dev] = true;
    }
    return cache[dev];
}

/// Merge `nl` (<= 64) lists of `k` candidates - list L at `lists[L * stride]`, each in the selection order and
/// padded with sentinels - into their first `k`: `sink(i, value, id)` runs in every lane for i = 0..k-1 with the
/// same pair.  Lane owns lists `lane` and `lane + 32`; a round takes the first of all heads and advances the list
/// it came from.  An id is in one list at most (the lists cover disjoint logits), so exactly one head matches.


/// **SPLIT STAGE 1: THE top_k OF EACH 4,096-LOGIT BLOCK.**  Grid (blocks per row, rows), 128 threads.  Each warp
/// loads its 1,024 penalised logits once into registers (lane + 32 j: every load is one coalesced 128-byte line)
/// and runs `k` warp-argmax rounds over them with the threshold of `sampler_one_block_kernel` - no shared memory
/// and no block barrier per round.  Warp 0 then merges the four warp lists into the block's list in `cand`
/// (row-major: row t, block b, entry i at `(t * n_blocks + b) * k + i`, as (id, value bits)).




/// **SPLIT STAGE 2: ONE WARP PER ROW MERGES THE BLOCK LISTS, THEN RUNS THE TAIL.**  The row's lists (at most 64 x
/// 64 entries, 32 KB) are copied to shared memory, merged into the row's top_k list, and `sampled_tail_warp` picks.




// ---- COUPLED DRAFT SAMPLING (include/strata/core/coupled_draft.hpp): the MTP draft layer samples its draft with the
// target's chain and the target's Philox draw.  Everything that varies per request or per round - the chain's
// parameters, the seed, the counter (from the cell's step record), the penalty history - is read from DEVICE memory:
// these kernels are captured into the drafter's round/step graphs.  One row, `nv` logits: the draft head's
// vocabulary subset (rt/draft_vocab.bin) or the whole vocabulary; `sub_to_id` maps a subset index to its token id.

/// The round's inputs: the request's SamplerParams and the history base (the last h slots before `cap`), from
/// mapped host memory into the device copies the chain's kernels read.


/// The penalties, applied in place to the draft logits before the selection - the target applies the same
/// `apply_penalties` to the same token with the same count over the same window before its own.  Draft j's window
/// is the ring's [cap + j - h, cap + j): the base plus drafts 0 .. j-1.  A history token outside the draft head's
/// subset has no logit here.  Each distinct token is penalised once: the entry whose `atomicOr` sets its bit does it.


/// The merge of `sampler_split_merge_kernel` (lists of `kpart` entries, the request's top_k taken from them), then
/// `sampled_tail_warp` with the counter of the row that will verify this draft.  Lane 0 maps the pick to its token
/// id, writes it and its probability, and appends it to the ring for the next draft's penalty window.


// ---- PROBABILISTIC DRAFT ACCEPTANCE (include/strata/core/spec_prob.hpp, STRATA_SPEC_PROB=1) ----
//
// `sampled_probs_warp` is `sampled_tail_warp`'s chain without the pick: the same arithmetic instruction for
// instruction (top_p's cut in double over the top_k list, min_p's threshold in logit space, temperature, the two
// ordered sums), leaving the row's probabilities in `ex[0 .. n_keep)` and returning n_keep in every lane.  It is a
// copy, not a refactor, so the sampler's own kernels keep their SASS.


/// The drafter's last kernel in probabilistic mode (replaces `coupled_merge_kernel`): the merge of the draft head's
/// block lists, the chain's distribution q over them, ONE draw from q with the drafter's own Philox stream
/// (counter = the verifying row's position | kSpecCtrDraft - not the verifier's uniform), and q itself - the
/// (token id, probability) list - into `qrow` (kSpecQStride int32: ids, -1 terminated, then float bits).  The draft's
/// id goes to *out_id and the ring, its probability under q to *out_prob (`--spec-min-p` gates on it).


/// THE VERIFIER (one warp per window row): the row's post-chain distribution p from the split sampler's block lists,
/// then spec_prob.hpp's rule - accept the row's draft d with min(1, p(d)/q(d)) (q from the drafter's list for rows
/// < n_q, a point mass otherwise), and write out[t] = d on an accept, the residual sample on a reject (never d), the
/// plain sample on the window's last row.  The host's `while (window[a+1] == out[a]) ++a` is unchanged.  Rows are
/// independent: each draws its own uniforms from its position (p.counter + t).  `dtok` holds the T-1 drafts.


// Which sampled path runs, read once: `STRATA_OLD_SAMPLER=1` is `sampler_kernel` (engine 0.1.20),
// `STRATA_SAMPLER_ONE_BLOCK=1` the one-block kernel; by default the split top_k wherever it applies.
enum class SampledPath { Split, OneBlock, Old };

bool env_flag(const char* name) {
    const char* e = std::getenv(name);
    return e != nullptr && *e != '\0' && std::strcmp(e, "0") != 0;
}

bool gumbel_env() {
    static const bool on = env_flag("STRATA_SPEC_GUMBEL");
    return on;
}

SampledPath sampled_path() {
    static const SampledPath path = env_flag("STRATA_OLD_SAMPLER")         ? SampledPath::Old
                                    : env_flag("STRATA_SAMPLER_ONE_BLOCK") ? SampledPath::OneBlock
                                                                           : SampledPath::Split;
    return path;
}

// A stream being captured into a graph must not reach `split_scratch` (cudaMalloc): it
// gets the one-block kernel, which needs no memory of its own.  The legacy stream cannot be captured.
bool stream_capturing(void* stream) {
    if (stream == nullptr) return false;
    strata::rt::CaptureStatus st = strata::rt::CaptureStatusNone;
    if (strata::rt::stream_is_capturing((strata::rt::Stream) stream, &st) != strata::rt::Ok) {
        (void) strata::rt::last_error();
        return true;
    }
    return st != strata::rt::CaptureStatusNone;
}

// The split's block lists, one buffer per (device, stream): launches on one stream run in order, so a stream reuses
// its buffer with no sync, and two streams never share one.  Grown on demand (at least doubling, up to the size of
// `kSplitMaxRows` rows at the widest vocabulary: 2 MB), never shrunk.  A grown-out buffer is retired, not freed: a
// pointer handed out earlier (to another host thread on the same stream, say) may still be waiting for its launch,
// and freeing it would need a sync that proves nothing about that thread.  Doubling keeps a slot's retired buffers
// smaller than its live one, so a slot holds about 4 MB at most (0.5 MB for the engine's <= 16 rows).  nullptr
// when the memory cannot be had, and the caller falls back to the one-block kernel; a failed grow is remembered, so
// later calls of that size do not retry cudaMalloc each time.
int2* split_scratch(void* stream, size_t entries) {
    struct Slot {
        int device;
        void* stream;
        int2* ptr;
        size_t entries;
        size_t failed;                       // the smallest size cudaMalloc refused (0: none)
    };
    static std::mutex mu;
    static std::vector<Slot> slots;
    static std::vector<int2*> retired;
    int device = 0;
    if (strata::rt::get_device(&device) != strata::rt::Ok) {
        (void) strata::rt::last_error();
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(mu);
    Slot* slot = nullptr;
    for (Slot& s : slots)
        if (s.device == device && s.stream == stream) slot = &s;
    if (slot == nullptr) {
        slots.push_back({device, stream, nullptr, 0, 0});
        slot = &slots.back();
    }
    if (slot->entries >= entries) return slot->ptr;
    if (slot->failed != 0 && entries >= slot->failed) return nullptr;
    constexpr size_t kCap = (size_t) kSplitMaxRows * kSplitMaxBlocks * kSelMax;
    size_t want = 2 * slot->entries < kCap ? 2 * slot->entries : kCap;
    if (want < entries) want = entries;
    int2* ptr = nullptr;
    if (strata::rt::malloc(&ptr, want * sizeof(int2)) != strata::rt::Ok) {
        (void) strata::rt::last_error();
        want = entries;
        if (strata::rt::malloc(&ptr, want * sizeof(int2)) != strata::rt::Ok) {
            (void) strata::rt::last_error();
            slot->failed = entries;
            return nullptr;
        }
    }
    if (slot->ptr != nullptr) retired.push_back(slot->ptr);
    slot->ptr = ptr;
    slot->entries = want;
    return ptr;
}

}  // namespace

bool sample_greedy_cluster(const float* logits, int n_tokens, int n_vocab, int* out, void* stream) {
    (void) logits; (void) n_tokens; (void) n_vocab; (void) out; (void) stream;
    return false;
}

bool sample_tokens_slots(const float* logits, int n_vocab, const SamplerSlotRow* rows, int n_rows, int* out, void* stream) {
    // ACE 后端尚未移植 slots 专用批采样核：逐行复用标准 sample_tokens 路径（每行独立权重/惩罚/历史），
    // 语义与批内核一致；调用方本就有同样的逐行回退。
    if (!logits || !rows || !out || n_vocab <= 0 || n_rows < 1) return false;
    for (int i = 0; i < n_rows; ++i) {
        const auto& r = rows[i];
        if (r.logits_row < 0 || r.out_idx < 0) return false;
        sample_tokens(logits + (size_t) r.logits_row * (size_t) n_vocab, 1, n_vocab, r.history, r.history_len,
                      r.params, out + r.out_idx, stream);
    }
    return strata::rt::last_error() == strata::rt::Ok;
}

void sample_tokens(const float* logits, int n_tokens, int n_vocab, const int* history, int history_len,
                   const SamplerParams& p_in, int* out, void* stream) {
    SamplerParams p = p_in;
    p.gumbel = p_in.gumbel || gumbel_env();            // the target's pick; greedy rows never read it
    if (n_tokens <= 0 || n_vocab <= 0) return;
    if (p.penalty_last_n > 0 && (history == nullptr || history_len <= 0)) {
        std::fprintf(stderr, "sample_tokens: penalty_last_n %d needs a history (got %p, len %d)\n",
                     p.penalty_last_n, (const void*) history, history_len);
        std::exit(1);
    }
    const unsigned shmem = (history != nullptr && history_len > 0 && p.penalty_last_n > 0)
                               ? (unsigned) ((n_vocab + 31) / 32) * sizeof(unsigned)   // the penalty bitmap
                               : 0;
    if (p.greedy || sampler_temperature_greedy(p.temperature)) {   // (a NaN or tiny temperature too: kSamplerMinTemperature)
        // Without penalties (shmem == 0: no window) on sm_90+, a cluster of CTAs per token - the same token; see
        // `sampler_greedy_cluster_kernel`.  STRATA_ARGMAX_MULTI=0: always the one-block kernel.
        static const bool multi = [] {
            const char* v = std::getenv("STRATA_ARGMAX_MULTI");
            return !v || std::atoi(v) != 0;
        }();
        // Split vocabulary scan: one block per 4,096-logit span (the same penalty path as the sampled split's
        // stage 1 with k = 1) and one wave per row to merge the block winners.  Falls back to the one-block
        // argmax when the split cannot run.
        const int gthreads = 1024;
        const int gblocks = (n_vocab + kSplitBlockSpan - 1) / kSplitBlockSpan;
        const SamplerDevShape sd = sampler_dev_shape();
        const bool part_hw_ok = sd.wave >= 32 && sd.max_threads >= kSplitPartThreads &&
                                (kSplitPartThreads % sd.wave) == 0 &&
                                (sd.max_shared == 0 || sd.max_shared >= kSplitPartShmem);
        int2* gscratch = nullptr;
        if (part_hw_ok && sd.wave <= sd.max_threads && gblocks <= kSplitMaxBlocks &&
            n_tokens <= kSplitMaxRows && !stream_capturing(stream))
            gscratch = split_scratch(stream, (size_t) (n_tokens > 16 ? n_tokens : 16) * gblocks * kSelMax);
        if (gscratch != nullptr) {
            ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_sampler_split_part_kernel_v0), ::strata::rt::to_dim3((strata::rt::Dim3((unsigned) gblocks, (unsigned) n_tokens))), ::strata::rt::to_dim3(((unsigned) kSplitPartThreads)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), logits, n_vocab, history, history_len, p, 1, gblocks, gscratch);
            ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_sampler_greedy_merge_kernel_v0), ::strata::rt::to_dim3(((unsigned) n_tokens)), ::strata::rt::to_dim3(((unsigned) sd.wave)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), gscratch, gblocks, n_vocab, out);
        } else if (!(multi && shmem == 0 && !p.logit_bias && sample_greedy_cluster(logits, n_tokens, n_vocab, out, stream)))
             ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_sampler_greedy_kernel_v0), ::strata::rt::to_dim3(((unsigned) n_tokens)), ::strata::rt::to_dim3((gthreads)), (size_t)(shmem), (::strata::rt::Stream)((strata::rt::Stream) stream), logits, n_vocab, history, history_len, p, p.penalty_last_n, p.penalty_last_n, out);
    } else if (sampled_path() == SampledPath::Old) {
        // The same block-per-token shape: the selection's k argmax rounds reduce inside the block.  See
        // `sampler_kernel`'s header for what the old one-thread-per-token launch cost.
         ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_sampler_one_block_kernel_v0), ::strata::rt::to_dim3(((unsigned) n_tokens)), ::strata::rt::to_dim3((1024)), (size_t)(shmem), (::strata::rt::Stream)((strata::rt::Stream) stream), logits, n_vocab, history, history_len, p, out);
    } else {
        // The split top_k by default: stage 1 over (61 blocks x rows) for 248,320 logits, stage 2 one warp per
        // row.  The one-block kernel when asked for, or when the split cannot run: a wider vocabulary than the merge
        // holds, more than `kSplitMaxRows` rows (the engine samples at most a verify window), a stream under capture,
        // no scratch.
        const int k = sampled_k(p.top_k, n_vocab);
        const int n_blocks = (n_vocab + kSplitBlockSpan - 1) / kSplitBlockSpan;
        const SamplerDevShape sd = sampler_dev_shape();
        const bool part_hw_ok = sd.wave >= 32 && sd.max_threads >= kSplitPartThreads &&
                                (kSplitPartThreads % sd.wave) == 0 &&
                                (sd.max_shared == 0 || sd.max_shared >= kSplitPartShmem);
        int merge_threads = 128;
        if (merge_threads < sd.wave) merge_threads = sd.wave;
        if (merge_threads < k) merge_threads = k;
        merge_threads = ((merge_threads + sd.wave - 1) / sd.wave) * sd.wave;
        if (merge_threads > sd.max_threads) merge_threads = sd.max_threads;
        const bool merge_hw_ok = (merge_threads % sd.wave) == 0 && merge_threads >= sd.wave &&
                                 merge_threads >= k && merge_threads >= 32 &&
                                 (sd.max_shared == 0 || sd.max_shared >= kSplitMergeShmem);
        int2* scratch = nullptr;
        if (sampled_path() == SampledPath::Split && part_hw_ok && merge_hw_ok &&
            n_blocks <= kSplitMaxBlocks && n_tokens <= kSplitMaxRows && !stream_capturing(stream))
            // sized for 16 rows and 64 entries at least, so a verify window or a wider top_k does not regrow it
            scratch = split_scratch(stream, (size_t) (n_tokens > 16 ? n_tokens : 16) * n_blocks * kSelMax);
        if (scratch != nullptr) {
             ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_sampler_split_part_kernel_v0), ::strata::rt::to_dim3((strata::rt::Dim3((unsigned) n_blocks, (unsigned) n_tokens))), ::strata::rt::to_dim3(((unsigned) kSplitPartThreads)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), logits, n_vocab, history, history_len, p, k,
                                                                 n_blocks, scratch);
             ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_sampler_split_merge_kernel_v0), ::strata::rt::to_dim3(((unsigned) n_tokens)), ::strata::rt::to_dim3(((unsigned) merge_threads)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), scratch, n_blocks, n_vocab, p, k, out);
        } else {
             ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_sampler_one_block_kernel_v0), ::strata::rt::to_dim3(((unsigned) n_tokens)), ::strata::rt::to_dim3((1024)), (size_t)(shmem), (::strata::rt::Stream)((strata::rt::Stream) stream), logits, n_vocab, history, history_len, p, out);
        }
    }
    const strata::rt::Error e = strata::rt::last_error();
    if (e != strata::rt::Ok) {
        std::fprintf(stderr, "sample_tokens launch: %s\n", strata::rt::error_string(e));
        std::exit(1);
    }
    if (stream == nullptr) strata::rt::device_sync();
}

namespace {
// ACE coupled 内核按固定 20×int（80 字节）布局读取设备端 SamplerParams；布局变化必须在编译期暴露。
static_assert(sizeof(SamplerParams) == 20 * sizeof(int), "SamplerParams device layout must stay 80 bytes");
static_assert(offsetof(SamplerParams, penalty_last_n) == 20, "SamplerParams penalty_last_n offset");
static_assert(offsetof(SamplerParams, penalty_repeat) == 24, "SamplerParams penalty_repeat offset");
static_assert(offsetof(SamplerParams, penalty_freq) == 28, "SamplerParams penalty_freq offset");
static_assert(offsetof(SamplerParams, penalty_present) == 32, "SamplerParams penalty_present offset");
static_assert(offsetof(SamplerParams, seed) == 40, "SamplerParams seed offset");
static_assert(offsetof(SamplerParams, greedy) == 56, "SamplerParams greedy offset");
static_assert(offsetof(SamplerParams, gumbel) == 72, "SamplerParams gumbel offset");

int coupled_blocks(int nv) { return (nv + kSplitBlockSpan - 1) / kSplitBlockSpan; }
int coupled_kpart(int nv) { return nv < kSelMax ? nv : kSelMax; }
void coupled_check(const char* what) {
    const strata::rt::Error e = strata::rt::last_error();
    if (e != strata::rt::Ok) {
        std::fprintf(stderr, "%s launch: %s\n", what, strata::rt::error_string(e));
        std::exit(1);
    }
}
}  // namespace

size_t coupled_draft_scratch_bytes(int nv) {
    if (nv <= 0 || coupled_blocks(nv) > kSplitMaxBlocks) return 0;
    return (size_t) kSplitMaxBlocks * (size_t) kSelMax * sizeof(int2);
}

void coupled_draft_stage(const SamplerParams* mapped_params, const int32_t* mapped_hist, SamplerParams* params,
                         int32_t* ring, int cap, void* stream) {
    ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_sampler_coupled_stage_kernel_v0),
                                ::strata::rt::to_dim3((1)), ::strata::rt::to_dim3((256)), (size_t)(0),
                                (::strata::rt::Stream) stream, (const int*) mapped_params, mapped_hist,
                                (int*) params, ring, cap, gumbel_env() ? 1 : 0);
    coupled_check("coupled_draft_stage");
}

void coupled_draft_sample(float* logits, int nv, const int32_t* sub_to_id, const int32_t* id_to_sub, int id_vocab,
                          const SamplerParams* params, int32_t* ring, int cap, int j, const int32_t* step_rec,
                          void* scratch, int32_t* out_id, float* out_prob, void* stream) {
    const strata::rt::Stream s = (strata::rt::Stream) stream;
    const int n_blocks = coupled_blocks(nv), kpart = coupled_kpart(nv);
    if (nv <= 0 || n_blocks > kSplitMaxBlocks || scratch == nullptr) {
        std::fprintf(stderr, "coupled_draft_sample: %d logits need scratch and at most %d blocks\n", nv, kSplitMaxBlocks);
        std::exit(1);
    }
    const SamplerDevShape sd = sampler_dev_shape();
    if (sd.wave < 32 || sd.wave > sd.max_threads) {
        std::fprintf(stderr, "coupled_draft_sample: unsupported wave %d max_threads %d\n", sd.wave, sd.max_threads);
        std::exit(1);
    }
    int pblock = sd.max_threads >= 512 ? 512 : (sd.max_threads > 0 ? sd.max_threads : 256);
    if (pblock > 1024) pblock = 1024;
    ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_sampler_coupled_penalize_kernel_v0),
                                ::strata::rt::to_dim3((1)), ::strata::rt::to_dim3((unsigned) pblock), (size_t)(0), s,
                                logits, nv, id_to_sub, id_vocab, (const int*) params, ring, cap, j);
    coupled_check("coupled_penalize");
    // the selection of the split sampler, unchanged: every 4,096-logit block's first `kpart` (the widest list,
    // since the request's top_k is only known on the device), penalties already applied above
    SamplerParams empty{};
    ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_sampler_split_part_kernel_v0),
                                ::strata::rt::to_dim3((strata::rt::Dim3((unsigned) n_blocks, 1u))),
                                ::strata::rt::to_dim3((unsigned) kSplitPartThreads), (size_t)(0), s, logits, nv,
                                (const int*) nullptr, 0, empty, kpart, n_blocks, (int2*) scratch);
    coupled_check("coupled_draft split part");
    ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_sampler_coupled_merge_kernel_v0),
                                ::strata::rt::to_dim3((1)), ::strata::rt::to_dim3((unsigned) sd.wave), (size_t)(0), s,
                                (const int*) scratch, n_blocks, nv, kpart, (const int*) params, step_rec, sub_to_id,
                                ring, cap, j, out_id, out_prob, 0, 0, 1.0f, (int*) nullptr);
    coupled_check("coupled_draft merge");
}


template<bool Augmented>
static bool sample_tokens_spec_impl(const float* logits, int n_tokens, int n_vocab, const int* history, int history_len,
                        const SamplerParams& p, const int32_t* dtok, const int32_t* qbuf, int n_q, int* out,
                        void* stream) {
    // 贪心目标的验证窗口退化为逐行 argmax：目标分布 p 是 argmax 处的点质量，
    // 草稿等于 argmax 时接受并输出该 token，否则拒绝后的残差分布 (p-q)+ 仍只落在 argmax；
    // 最后一行是普通贪心 bonus。因此 sample_tokens_spec 与标准贪心 sample_tokens 逐位一致。
    // Proposal（MuOffer gated measure）在贪心目标下仍需 mu 归一化与零残差错误契约，不走此捷径。
    if (logits == nullptr || out == nullptr || n_tokens <= 0 || n_vocab <= 0) return false;
    if (p.penalty_last_n > 0 && (history == nullptr || history_len <= 0)) return false;
    if (n_q < 0 || n_q > n_tokens) return false;
    if (n_q > 0 && qbuf == nullptr) return false;
    if (n_tokens > 1 && dtok == nullptr) return false;
    const bool greedy_target = p.greedy || sampler_temperature_greedy(p.temperature);
    if constexpr (!Augmented) {
        if (greedy_target) {
            sample_tokens(logits, n_tokens, n_vocab, history, history_len, p, out, stream);
            return true;
        }
    } else {
        // proposal gated measure 不走贪心快捷路径；贪心目标下不启动随机验证核。
        if (greedy_target) return false;
    }
    const int k = sampled_k(p.top_k, n_vocab);
    const int n_blocks = (n_vocab + kSplitBlockSpan - 1) / kSplitBlockSpan;
    const SamplerDevShape sd = sampler_dev_shape();
    const bool part_hw_ok = sd.wave >= 32 && sd.max_threads >= kSplitPartThreads &&
                            (kSplitPartThreads % sd.wave) == 0 &&
                            (sd.max_shared == 0 || sd.max_shared >= kSplitPartShmem);
    const bool merge_hw_ok = sd.wave >= 32 && sd.wave <= sd.max_threads && k <= kSelMax &&
                             (sd.max_shared == 0 || sd.max_shared >= kSplitVerifyShmem);
    int2* scratch = nullptr;
    if (part_hw_ok && merge_hw_ok && n_blocks <= kSplitMaxBlocks && n_tokens <= kSplitMaxRows &&
        !stream_capturing(stream))
        scratch = split_scratch(stream, (size_t) (n_tokens > 16 ? n_tokens : 16) * n_blocks * kSelMax);
    if (scratch == nullptr) return false;
    ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_sampler_split_part_kernel_v0),
                                ::strata::rt::to_dim3((strata::rt::Dim3((unsigned) n_blocks, (unsigned) n_tokens))),
                                ::strata::rt::to_dim3(((unsigned) kSplitPartThreads)), (size_t)(0),
                                (::strata::rt::Stream) stream, logits, n_vocab, history, history_len, p, k,
                                n_blocks, scratch);
    if (strata::rt::last_error() != strata::rt::Ok) return false;
    ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_sampler_spec_verify_merge_kernel_v0),
                                ::strata::rt::to_dim3((unsigned) n_tokens),
                                ::strata::rt::to_dim3((unsigned) sd.wave), (size_t)(0),
                                (::strata::rt::Stream) stream, scratch, n_blocks, n_vocab, p, k, n_tokens,
                                dtok, qbuf, n_q, out, Augmented ? 1 : 0);
    return strata::rt::last_error() == strata::rt::Ok;
}

bool sample_tokens_spec(const float* logits, int n_tokens, int n_vocab, const int* history, int history_len,
                        const SamplerParams& p, const int32_t* dtok, const int32_t* qbuf, int n_q, int* out,
                        void* stream) {
    return sample_tokens_spec_impl<false>(logits, n_tokens, n_vocab, history, history_len, p, dtok, qbuf, n_q, out, stream);
}

bool sample_tokens_proposal(const float* logits, int n_tokens, int n_vocab, const int* history, int history_len,
                        const SamplerParams& p, const int32_t* dtok, const int32_t* qbuf, int n_q, int* out,
                        void* stream) {
    return sample_tokens_spec_impl<true>(logits, n_tokens, n_vocab, history, history_len, p, dtok, qbuf, n_q, out, stream);
}

bool coupled_draft_sample_host(const float* logits, int n_tokens, int n_vocab, const int* history, int history_len,
                               const SamplerParams& p_in, int* out, void* stream) {
    if (logits == nullptr || out == nullptr || n_tokens <= 0 || n_vocab <= 0) return false;
    if (n_tokens > kSplitMaxRows) return false;
    const int plen = p_in.penalty_last_n > 0 ? p_in.penalty_last_n : 0;
    if (plen > 0 && (history == nullptr || history_len <= 0)) return false;
    const int cap = plen > 0 ? (history_len < plen ? history_len : plen) : 0;
    const size_t scratch_bytes = coupled_draft_scratch_bytes(n_vocab);
    if (scratch_bytes == 0) return false;
    const strata::rt::Stream s = (strata::rt::Stream) stream;
    float* logits_d = nullptr;
    void* params_d = nullptr;
    int32_t* ring_d = nullptr;
    int32_t* step_d = nullptr;
    int32_t* out_id_d = nullptr;
    float* out_prob_d = nullptr;
    void* scratch_d = nullptr;
    bool ok = false;
    do {
        if (strata::rt::malloc(&logits_d, (size_t) n_vocab * sizeof(float)) != strata::rt::Ok) break;
        if (strata::rt::malloc(&params_d, sizeof(SamplerParams)) != strata::rt::Ok) break;
        if (strata::rt::malloc(&ring_d, (size_t) (cap + n_tokens) * sizeof(int32_t)) != strata::rt::Ok) break;
        if (strata::rt::malloc(&step_d, (size_t) n_tokens * sizeof(int32_t)) != strata::rt::Ok) break;
        if (strata::rt::malloc(&out_id_d, (size_t) n_tokens * sizeof(int32_t)) != strata::rt::Ok) break;
        if (strata::rt::malloc(&out_prob_d, (size_t) n_tokens * sizeof(float)) != strata::rt::Ok) break;
        if (strata::rt::malloc(&scratch_d, scratch_bytes) != strata::rt::Ok) break;
        SamplerParams pc = p_in;
        pc.gumbel = p_in.gumbel || gumbel_env();
        std::vector<int32_t> ring_host((size_t) (cap + n_tokens), -1);
        std::vector<int32_t> step_host((size_t) n_tokens);
        for (int r = 0; r < n_tokens; ++r)
            step_host[(size_t) r] = (int32_t) (p_in.counter + (unsigned long long) r - 1ull);
        if (strata::rt::memcpy_async(params_d, &pc, sizeof(SamplerParams), strata::rt::CopyHostToDevice, s) != strata::rt::Ok) break;
        if (strata::rt::memcpy_async(ring_d, ring_host.data(), ring_host.size() * sizeof(int32_t),
                                     strata::rt::CopyHostToDevice, s) != strata::rt::Ok) break;
        if (cap > 0 && strata::rt::memcpy_async(ring_d, history + (size_t) (history_len - cap),
                                                 (size_t) cap * sizeof(int32_t),
                                                 strata::rt::CopyDeviceToDevice, s) != strata::rt::Ok) break;
        if (strata::rt::memcpy_async(step_d, step_host.data(), step_host.size() * sizeof(int32_t),
                                     strata::rt::CopyHostToDevice, s) != strata::rt::Ok) break;
        for (int r = 0; r < n_tokens; ++r) {
            const float* src = logits + (size_t) r * (size_t) n_vocab;
            if (strata::rt::memcpy_async(logits_d, src, (size_t) n_vocab * sizeof(float),
                                         strata::rt::CopyDeviceToDevice, s) != strata::rt::Ok) break;
            coupled_draft_sample(logits_d, n_vocab, nullptr, nullptr, n_vocab, (const SamplerParams*) params_d,
                                 ring_d, cap, r, step_d + r, scratch_d, out_id_d + r, out_prob_d + r, stream);
        }
        if (strata::rt::memcpy_async(out, out_id_d, (size_t) n_tokens * sizeof(int32_t),
                                     strata::rt::CopyDeviceToDevice, s) != strata::rt::Ok) break;
        if (s == nullptr) strata::rt::device_sync();
        else strata::rt::stream_sync(s);
        ok = strata::rt::last_error() == strata::rt::Ok;
    } while (false);
    if (logits_d) strata::rt::free(logits_d);
    if (params_d) strata::rt::free(params_d);
    if (ring_d) strata::rt::free(ring_d);
    if (step_d) strata::rt::free(step_d);
    if (out_id_d) strata::rt::free(out_id_d);
    if (out_prob_d) strata::rt::free(out_prob_d);
    if (scratch_d) strata::rt::free(scratch_d);
    return ok;
}

void spec_draft_sample(float* logits, int nv, const int32_t* sub_to_id, const int32_t* id_to_sub, int id_vocab,
                       const SamplerParams* params, int32_t* ring, int cap, int j, const int32_t* step_rec,
                       void* scratch, int32_t* out_id, float* out_prob, int32_t* qrows, int gate_pick, float tscale, void* stream) {
    const strata::rt::Stream s = (strata::rt::Stream) stream;
    const int n_blocks = coupled_blocks(nv), kpart = coupled_kpart(nv);
    if (nv <= 0 || n_blocks > kSplitMaxBlocks || scratch == nullptr) {
        std::fprintf(stderr, "spec_draft_sample: %d logits need scratch and at most %d blocks\n", nv, kSplitMaxBlocks);
        std::exit(1);
    }
    const SamplerDevShape sd = sampler_dev_shape();
    if (sd.wave < 32 || sd.wave > sd.max_threads) {
        std::fprintf(stderr, "spec_draft_sample: unsupported wave %d max_threads %d\n", sd.wave, sd.max_threads);
        std::exit(1);
    }
    int pblock = sd.max_threads >= 512 ? 512 : (sd.max_threads > 0 ? sd.max_threads : 256);
    if (pblock > 1024) pblock = 1024;
    ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_sampler_coupled_penalize_kernel_v0),
                                ::strata::rt::to_dim3((1)), ::strata::rt::to_dim3((unsigned) pblock), (size_t)(0), s,
                                logits, nv, id_to_sub, id_vocab, (const int*) params, ring, cap, j);
    coupled_check("spec_penalize");
    SamplerParams empty{};
    ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_sampler_split_part_kernel_v0),
                                ::strata::rt::to_dim3((strata::rt::Dim3((unsigned) n_blocks, 1u))),
                                ::strata::rt::to_dim3((unsigned) kSplitPartThreads), (size_t)(0), s, logits, nv,
                                (const int*) nullptr, 0, empty, kpart, n_blocks, (int2*) scratch);
    coupled_check("spec_draft split part");
    ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_sampler_coupled_merge_kernel_v0),
                                ::strata::rt::to_dim3((1)), ::strata::rt::to_dim3((unsigned) sd.wave), (size_t)(0), s,
                                (const int*) scratch, n_blocks, nv, kpart, (const int*) params, step_rec, sub_to_id,
                                ring, cap, j, out_id, out_prob, 1, gate_pick, tscale,
                                qrows + (size_t) j * strata::core::kSpecQStride);
    coupled_check("spec_draft merge");
}


bool spec_draft_sample_select(const float* logits, int nv, const int32_t* sub_to_id, const int32_t* id_to_sub,
                              int id_vocab, const SamplerParams* params, int32_t* ring, int cap, int j,
                              const int32_t* step_rec, void* scratch, const float* R_src, int64_t R_stride,
                              const int32_t* row_dev, float* R_dst, int32_t* tok_dst, int32_t* out_id,
                              float* out_prob, int32_t* qrows, int32_t* m_out, float* m_prob, int gate_pick,
                              float tscale, void* stream, const MtpCondTail* cond) {
    (void) logits; (void) nv; (void) sub_to_id; (void) id_to_sub; (void) id_vocab;
    (void) params; (void) ring; (void) cap; (void) j; (void) step_rec; (void) scratch;
    (void) R_src; (void) R_stride; (void) row_dev; (void) R_dst; (void) tok_dst;
    (void) out_id; (void) out_prob; (void) qrows; (void) m_out; (void) m_prob;
    (void) gate_pick; (void) tscale; (void) stream; (void) cond;
    return false;
}

bool mtp_greedy_select_prob_cond(const float* logits, int n_vocab, const int32_t* dvocab,
                                 const float* R_src, int64_t R_stride, const int32_t* row_dev,
                                 float* R_dst, int32_t* out_ids, float* out_probs,
                                 int32_t* tok_dst, int32_t* m_out, int j, float* m_prob,
                                 void* scratch, const MtpCondTail* cond, void* stream) {
    (void) logits; (void) n_vocab; (void) dvocab; (void) R_src; (void) R_stride; (void) row_dev;
    (void) R_dst; (void) out_ids; (void) out_probs; (void) tok_dst; (void) m_out; (void) j; (void) m_prob;
    (void) scratch; (void) cond; (void) stream;
    return false;
}

int mtp_cond_add_gate_node(void* graph, void* dep_node, void** out_node, const float* probs_dev, float* cum_dev,
                           const float* m_gate, int32_t* m_out, int next_j, int is_init,
                           unsigned long long handle_bits) {
    (void) graph; (void) dep_node; (void) out_node; (void) probs_dev; (void) cum_dev;
    (void) m_gate; (void) m_out; (void) next_j; (void) is_init; (void) handle_bits;
    return -1;
}

void mtp_cond_launch_gate(const float* probs_dev, float* cum_dev, const float* m_gate, int32_t* m_out,
                          int next_j, int is_init, unsigned long long handle_bits, void* stream) {
    (void) probs_dev; (void) cum_dev; (void) m_gate; (void) m_out;
    (void) next_j; (void) is_init; (void) handle_bits; (void) stream;
}

}  // namespace strata::kernels
