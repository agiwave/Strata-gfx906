// src/prefill/prefill_lm.cpp - Prefill 的 layer-major / suffix-batch 路径（从 prefill.cpp 拆出）。
#include "strata/module/module.hpp"
#include "prefill_internal.hpp"

namespace strata::prefill {


// ============================================================================================================
// Layer-major prefill (STRATA_PREFILL_LAYER_MAJOR=1).
//
// The default prompt path reads a chunk (here 512 tokens) through all 48 layers, so every chunk streams every routed
// expert of every layer to the GPU again - ~25-34 GB of expert blobs per chunk on Q2_0, which is what bounds a prompt
// on a small card (PCIe / NVMe).  This path reads a SUPER-CHUNK of S tokens layer by layer instead: for layer l it
// runs each sub-chunk's attention half, the FFN half's hyper-connection read, the router and the shared expert
// (in order, so the GDN / QSA / PLE state advance exactly as in the default path), parks what the experts need
// (the FFN input rows, the routing, the shared expert's part of the output) and then runs the layer's experts ONCE
// for all S tokens: each routed expert is staged once, its rows of every sub-chunk computed in one MMQ group, and
// the results added per token into the super-chunk's accumulator.  The FFN half's hyper-connection write of layer l
// runs at the start of the sub-chunk's layer l + 1 (or in the final pass).  Expert traffic drops by ~S / 512.
//
// The residual rows of the super-chunk live in VRAM when they fit (STRATA_PREFILL_LM_R=vram) or in pinned host
// memory, copied in and out per sub-chunk and layer (host).  Only the experts' sum differs from the default path:
// it is added per expert group in id order, not in the router's k order (FP32 rounding), and the MMQ products run on
// other row groupings.  on_chunk reports every sub-chunk in order from the final pass; while it reports one before
// the super-chunk's end, layer_major_mid() is true (the session state is the super-chunk's end: no checkpoint).
void Prefill::lm_release() {
    Impl& m = *impl_;
    const core::OnDevice on_device(m.device);
    if (m.lm.dev) {
        strata::rt::stream_sync(m.cs);
        if (!m.lm.dev_borrowed) strata::rt::free(m.lm.dev);
    }
    m.lm.dev = nullptr;
    m.lm.dev_borrowed = false;
    m.lm.mixed = m.lm.acc = m.lm.inj = m.lm.R = m.lm.w = m.lm.R2 = nullptr;
    m.lm.mixed_h = nullptr;
    m.lm.xa = nullptr;
    m.lm.xr = nullptr;
    m.lm.ids = m.lm.tab = nullptr;
    m.lm.S = 0;
}

int64_t Prefill::lm_prepare(int64_t n, std::string& why, bool has_img, int64_t cap) {
    Impl& m = *impl_;
    if (m.g == nullptr) { why = "not initialized"; return 0; }
    // Wave 3C: layer-major pp-pool prefill is enabled on AMD HIP too (STRATA_LM_HIP=0 opts out).
    {
        static const bool lm_hip = [] { const char* v = std::getenv("STRATA_LM_HIP"); return v == nullptr || v[0] != '0'; }();
        if (!lm_hip) {
            why = "STRATA_LM_HIP=0";
            return 0;
        }
    }
    const core::ModelGeometry& g = *m.g;
    const core::OnDevice on_device(m.device);   // a layer split's later stage is sized on its own GPU
    // layer split (2026-10-24): each stage runs its own layers layer-major over the same super-chunk and hands the
    // super-chunk's rows to the next one (lm_prepare_chain); the peer GPU's expert share and the stage helper have
    // no layer-major form
    const bool split = stage_lb_ != 0 || stage_le_ != g.n_layers || next_ != nullptr;
    if (hand_in_ != nullptr) { why = "a layer split's chunk hand-off is in use"; return 0; }
    if (m.pp || helper_ != nullptr || strata::mixture_of_experts::peer_portable()) { why = "a peer GPU"; return 0; }
    // the PLE block (layer 1) reads the token history: on a split it runs in a first stage that holds layers 0 and 1
    // (a later stage never reaches it)
    if (split && m.ss->ple.ready() && stage_lb_ <= 1 && !(stage_lb_ == 0 && stage_le_ >= 2)) {
        why = "a layer split whose PLE layer is not in the first stage";
        return 0;
    }
    if (embd_rows != nullptr && (split || has_img)) { why = "an image prompt"; return 0; }
    // features of run_impl this walk does not carry: KVA's approximate late layers (a prompt that wants them takes the chunk-major path, which has it).
    // The DFlash2 drafter's prompt taps it carries for one stage and one prompt (DF-08: lm_run taps a layer's completed output when the next layer starts)
    if (!tap_layers_.empty() && (split || !on_taps || tap_cap_ <= 0)) { why = "the DFlash2 drafter's prompt taps on a layer split"; return 0; }
    if (kva_config().on) { why = "STRATA_KVA is on"; return 0; }
    if (stop_at_chunk) { why = "a batch read that yields at chunk boundaries"; return 0; }
    if (force_chunk_ > 0) { why = "a --prefill-pipe plan sets the chunks of this read"; return 0; }   // (left set for run_impl)
    // run_impl's debug hooks on the routing and the rows have no layer-major form
    if (std::getenv("STRATA_DBG_FEAT") || std::getenv("STRATA_DBG_ROUTE_OVERRIDE") || std::getenv("STRATA_PREFILL_DUMP_R_ALL")) {
        why = "a routing or row debug dump";
        return 0;
    }
    const MmqPlan& mp = mmq_plan();
    if ((int64_t) mp.layer.size() < g.n_layers) { why = "the expert plan has fewer layers than the model"; return 0; }
    // Classify each layer: Q4S (.strata), fused native, MMQ, or FP16 dequant, and validate required scratch buffers.
    const strata::kernels::cpu::ExpertLayout& lay = strata::kernels::cpu::expert_layout();
    int64_t n_q4s = 0, n_fz = 0, n_mmq = 0, n_fp16 = 0;
    for (int64_t l = 0; l < g.n_layers; ++l) {
        if (l < (int64_t) mp.wmma_only.size() && mp.wmma_only[(size_t) l]) { why = "a layer needs the WMMA tiles"; return 0; }
        bool is_q4s = false;
        if (lay.native && l < (int64_t) lay.fmt.size()) {
            const auto& f = lay.fmt[(size_t) l];
            {
                if (f.had_gu || f.had_d) { why = "an APR (Hadamard-folded) layer"; return 0; }
                if (f.tail_off || mmq::fp4_activations(f.gu_type)) { why = "an NVFP4 layer"; return 0; }
            }
        }
        if (is_q4s) {
            ++n_q4s;
        } else if (lm_fused_layer(l, m.group_cap > 0)) {
            ++n_fz;
        } else if (mp.layer[(size_t) l]) {
            ++n_mmq;
        } else {
            ++n_fp16;
        }
    }
    if (m.fused_bufs && (n_mmq > 0 || n_fp16 > 0 || n_q4s > 0)) { why = "the fused expert layout with non-fused layers"; return 0; }
    if (n_mmq > 0 && (!m.grp_gu || !m.grp_d || !m.Xq || !m.H || !m.Hq || !m.ids_identity)) { why = "the MMQ buffers are missing"; return 0; }
    if (n_fp16 > 0) {
        bool dq_ok = true;
        for (int i = 0; i < DQ; ++i) dq_ok = dq_ok && m.dq_gu[i] && m.dq_d[i];
        if (!m.Xs || !m.Hh || !dq_ok) { why = "the FP16 expert path's buffers are missing"; return 0; }
    }
    if (!m.GU || !m.Dm || ((n_q4s > 0 || n_fz > 0) && !m.H)) { why = "the MoE buffers are missing"; return 0; }
    // (an explicit STRATA_PREFILL_LM_TOKENS may be one chunk: the A/B against the default path, experts aside)
    const int64_t min_s = (lm_force_ || lm_force_env()) ? 1 : (lm_tokens_env() > 0 ? m.T : 2 * m.T);   // (lm_force_: run_multi - several prompts, however short)
    if (n < min_s) { why = "a short prompt"; return 0; }
    const bool rtx30_lm = false;
    const int64_t want = lm_tokens_env() > 0 ? lm_tokens_env() : (lm_by_default_ ? kLmDefaultOnTokens : kLmDefaultTokens);
    int64_t S = std::max<int64_t>(min_s, want / m.T * m.T);
    S = std::min<int64_t>(S, (n + m.T - 1) / m.T * m.T);
    if (cap > 0) {
        if ((!lm_force_ && cap % m.T != 0) || cap < min_s) { why = "the layer split's stages read different chunks"; return 0; }
        S = std::min(S, cap);
    }
    // the MoE scratch caps a group's rows (STRATA_PF_GROUP_SCRATCH: GU/H/Hq hold group_cap rows, not T*K)
    const int64_t G = m.group_cap > 0 ? std::min(m.T * K, m.group_cap) : m.T * K;
    const bool fz = n_fz > 0;
    const bool q4s = n_q4s > 0;
    const bool q4s_tc_prep = false;
    const auto q4s_prep_bytes = [&](int64_t s) -> uint64_t {
        return q4s_tc_prep ? (uint64_t) s * (uint64_t) N * 4u + (4ULL << 20) : 0ULL;
    };
    const auto dev_bytes = [&](int64_t s, bool r_dev) {
        return lm_dev_bytes_calc(s, m.T, G, r_dev, fz, q4s);
    };
    size_t free_b = 0, total_b = 0;
    strata::rt::memory_info(&free_b, &total_b);
    const int64_t margin_use = lm_margin_bytes(lm_by_default_ && !rtx30_lm);
    const int64_t room = (int64_t) free_b - margin_use;
    m.lm.free_mib = (int64_t) (free_b >> 20);
    auto fit = [&](bool r_dev) {   // the largest super-chunk (a multiple of the chunk) that fits `room`
        int64_t s = S;
        while (s >= min_s && (int64_t) (dev_bytes(s, r_dev) + q4s_prep_bytes(s)) > room) s -= m.T;
        return s >= min_s ? s : (int64_t) 0;
    };
    // a stage after the first: its rows arrive in R_host (the previous stage writes them there), so they stay there
    const int mode = stage_lb_ > 0 ? 2 : lm_r_env();
    bool r_dev = false;
    bool use_borrow_tail = false;
    uint64_t borrow_off = 0;
    int64_t s_use = 0;
    // Prefer R in VRAM (zero residual-row PCIe traffic: 2*L*S*D*4 = 85+ GB at 32K!).
    // Order: (1) free VRAM with R in VRAM; (2) borrow-tail with R in VRAM if it fits a strictly larger super-chunk;
    // (3) only if R in VRAM cannot fit even min_s, fall back to R in pinned RAM (and in auto mode only if saved expert
    // bytes strictly outweigh the extra R_host H2D+D2H PCIe traffic).
    const int64_t sv = mode == 2 ? (int64_t) 0 : fit(true);
    if (mode == 1) {
        s_use = sv;
        r_dev = sv > 0;
    } else if (mode == 2) {
        s_use = fit(false);
    } else if (sv >= min_s) {
        s_use = sv;
        r_dev = true;
    }
    if (s_use < S && m.borrowed && m.borrow_base != nullptr) {
        borrow_off = (m.borrow_used + 255u) & ~uint64_t(255u);
        const uint64_t btail = m.borrow_cap > borrow_off ? (m.borrow_cap - borrow_off) : 0;
        if (mode != 2) {
            int64_t sb = S;
            while (sb >= min_s && (dev_bytes(sb, true) > btail || (int64_t) q4s_prep_bytes(sb) > room)) sb -= m.T;
            if (sb >= min_s && (sb > s_use || (rtx30_lm && sb == S && s_use < S))) {
                s_use = sb;
                r_dev = true;
                use_borrow_tail = true;
            }
        }
        if (s_use <= 0 && mode != 1) {
            // Tight GPU fallback: carve mixed/acc/xr/tab from borrow tail and keep R in pinned host RAM.
            int64_t sb = S;
            while (sb >= min_s && (dev_bytes(sb, false) > btail || (int64_t) q4s_prep_bytes(sb) > room)) sb -= m.T;
            if (sb >= min_s) {
                s_use = sb;
                r_dev = false;
                use_borrow_tail = true;
            }
        }
    }
    if (s_use <= 0 && mode == 0) {
        const int64_t sh = fit(false);
        if (sh >= min_s) { s_use = sh; r_dev = false; }
    }
    if (!r_dev && s_use > 0 && lm_by_default_ && stage_lb_ == 0) {
        // Guard against R-in-RAM PCIe ping-pong costing more bandwidth than streaming experts chunk-by-chunk.
        const auto& lay_b = strata::kernels::cpu::expert_layout();
        const int64_t NE_b = m.g->n_expert;
        uint64_t spilled_b = 0;
        for (int64_t l = stage_lb_; l < stage_le_; ++l)
            for (int64_t e = 0; e < NE_b; ++e)
                if (m.host_res[(size_t) (l * NE_b + e)] < 0)
                    spilled_b += (uint64_t) lay_b.blob_bytes(l);
        const int64_t chunks = std::max<int64_t>(1, (s_use + m.T - 1) / m.T);
        const uint64_t saved_exp_b = (uint64_t) (chunks - 1) * spilled_b;
        const uint64_t r_pcie_b = (uint64_t) (stage_le_ - stage_lb_) * (uint64_t) s_use * (uint64_t) D * 8u;
        if (saved_exp_b * 4u < r_pcie_b * 5u) {
            why = "R in pinned RAM would cost more PCIe bandwidth than chunked prefill";
            return 0;
        }
    }
    if (s_use <= 0) {
        // the need side too, so a user can see how far off it is and free that much (--vram-reserve-mib,
        // --vram-reserve-later-mib, a smaller --max-context): the smallest super-chunk fit() tried, in the cheaper of
        // the row placements this mode allows, plus the margin kept free
        const int64_t s_min = S - (S - min_s) / m.T * m.T;
        const int64_t margin = margin_use;
        const int64_t need_mib = ((int64_t) (dev_bytes(s_min, mode == 1) + q4s_prep_bytes(s_min)) + margin + (1 << 20) - 1) >> 20;
        int dev = -1;
        if (strata::rt::get_device(&dev) != strata::rt::Ok) { (void) strata::rt::last_error(); dev = -1; }
        why = "no VRAM for a super-chunk on GPU" + std::to_string(dev) + " (" + std::to_string(free_b >> 20) +
              " MiB free; the smallest, " + std::to_string(s_min) + " tokens, needs " + std::to_string(need_mib) +
              " MiB with the " + std::to_string(margin >> 20) + " MiB margin)";
        return 0;
    }
    Impl::LmBufs& lb = m.lm;
    // pinned host: the routing's copy, the tables, and (host mode) the residual rows
    const size_t idsw = (size_t) (2 * s_use * K), tab = (size_t) lm_table_ints(s_use * K, G);
    auto host_grow = [](int32_t*& p, size_t& have, size_t want_n) -> bool {
        if (have >= want_n) return true;
        if (p) strata::rt::free_host(p);
        p = nullptr;
        have = 0;
        if (strata::rt::host_alloc((void**) &p, want_n * 4, strata::rt::HostAllocDefault) != strata::rt::Ok) { strata::rt::last_error(); p = nullptr; return false; }
        have = want_n;
        return true;
    };
    if (!host_grow(lb.idsw_host, lb.idsw_host_n, idsw) || !host_grow(lb.tab_host, lb.tab_host_n, tab)) {
        why = "no pinned RAM for the routing tables"; return 0;
    }
    if (!r_dev) {
        int32_t* rh = (int32_t*) lb.R_host;
        if (!host_grow(rh, lb.R_host_n, (size_t) s_use * D)) { why = "no pinned RAM for the residual rows"; lb.R_host = nullptr; return 0; }
        lb.R_host = (float*) rh;
    }
    const uint64_t bytes = dev_bytes(s_use, r_dev);
    void* d = nullptr;
    if (use_borrow_tail) {
        d = (void*) (m.borrow_base + borrow_off);
        m.pp_tracker.note_extra_range(borrow_off, borrow_off + bytes);
    } else if (strata::rt::malloc(&d, bytes) != strata::rt::Ok) {
        strata::rt::last_error();
        why = "the super-chunk's buffers (" + std::to_string(bytes >> 20) + " MiB) do not fit";
        return 0;
    }
    lb.dev = d;
    lb.dev_borrowed = use_borrow_tail;
    uint8_t* q = (uint8_t*) d;
    auto carve_b = [&](size_t b) { uint8_t* p = q; q += (b + 255) & ~(size_t) 255; return p; };
    lb.mixed = (float*) carve_b((size_t) s_use * N * 4);
    lb.acc = (float*) carve_b((size_t) s_use * N * 4);
    lb.mixed_h = (uint16_t*) carve_b((size_t) s_use * N * 2);
    lb.inj = (float*) carve_b((size_t) s_use * HC * 4);
    lb.ids = (int32_t*) carve_b((size_t) s_use * K * 4);
    lb.w = (float*) carve_b((size_t) s_use * K * 4);
    lb.R = r_dev ? (float*) carve_b((size_t) s_use * D * 4) : nullptr;
    lb.tab = (int32_t*) carve_b(tab * 4);
    lb.tab_n = tab;
    lb.R2 = r_dev ? nullptr : (float*) carve_b((size_t) m.T * D * 4);
    lb.xa = fz ? carve_b(fused::act_bytes(s_use, N)) : nullptr;
    lb.xr = q4s ? (float*) carve_b((size_t) s_use * N * 4) : nullptr;
    for (int b = 0; b < 2; ++b)
        for (strata::rt::Event* e : {&lb.ev_in[b], &lb.ev_done[b], &lb.ev_out[b]})
            if (*e == nullptr && strata::rt::event_create_with_flags(e, strata::rt::EventDisableTiming) != strata::rt::Ok) {
                strata::rt::last_error();
                *e = nullptr;
                why = "the copy events";
                lm_release();
                return 0;
            }
    lb.r_dev = r_dev;
    lb.S = s_use;
    return s_use;
}

// A layer split: every stage gets the same super-chunk (the smallest any of them fits), re-sized until they agree.
int64_t Prefill::lm_prepare_chain(int64_t n, std::string& why, bool has_img) {
    // a later stage's hand_in_ still points at the last chunk a chunk-major prompt handed it (run_impl never clears it):
    // with no hand-off in flight that is stale, not in use (a short prompt first would otherwise turn layer-major off
    // for every later prompt)
    for (Prefill* p = this; p->next_ != nullptr; p = p->next_)
        if (p->next_run_.valid()) { why = "a layer split's chunk hand-off is in flight"; return 0; }
    for (Prefill* p = next_; p != nullptr; p = p->next_) {
        p->hand_in_ = nullptr;
        p->hand_ev_ = nullptr;
        p->hand_pieces_ = 0;
    }
    int64_t cap = 0;
    for (int round = 0; round < 4; ++round) {
        bool same = true;
        for (Prefill* p = this; p != nullptr; p = p->next_) {
            Impl::LmBufs& lb = p->impl_->lm;
            if (lb.S > 0 && lb.S == cap) continue;
            if (lb.S > 0) p->lm_release();
            const int64_t s = p->lm_prepare(n, why, has_img, cap);
            if (s <= 0) {
                if (p != this)
                    why = "layers " + std::to_string(p->stage_lb_) + ".." + std::to_string(p->stage_le_) + ": " + why;
                lm_release_chain();
                return 0;
            }
            if (cap > 0 && s != cap) same = false;
            cap = s;
        }
        if (same) {
            // even super-chunks (STRATA_PREFILL_LM_EVEN, default on): n split into the same number of super-chunks
            // of near-equal size (32K at a 28K fit: 2 x 16K, not 28K + 4K), so a stage's residual rows fit VRAM
            // and a layer split's stages overlap on every super-chunk
            const int64_t T = impl_->T;
            const int64_t k = (n + cap - 1) / cap;
            const int64_t even = ((n + k - 1) / k + T - 1) / T * T;
            if (k < 2 || even >= cap || !lm_even_env()) return cap;
            for (Prefill* p = this; p != nullptr; p = p->next_) {
                p->lm_release();
                if (p->lm_prepare(n, why, has_img, even) != even) {
                    if (p != this)
                        why = "layers " + std::to_string(p->stage_lb_) + ".." + std::to_string(p->stage_le_) + ": " + why;
                    lm_release_chain();
                    return 0;
                }
            }
            return even;
        }
    }
    why = "the layer split's stages found no common super-chunk";
    lm_release_chain();
    return 0;
}

void Prefill::lm_release_chain() {
    for (Prefill* p = this; p != nullptr; p = p->next_)
        if (p->impl_) p->lm_release();
}

bool Prefill::run_layer_major(const int64_t* tokens, int64_t n, int64_t pos0, std::string& err) {
    Seg one;
    one.tokens = tokens;
    one.n = n;
    one.pos0 = pos0;
    return lm_run(std::vector<Seg>{one}, 0, nullptr, err);
}

// Several prompts in ONE layer-major pass (PAR-H, 2026-10-30): the super-chunk is a list of sub-chunks, each from one
// prompt ("segment") with its own sessions; a layer's attention halves run per sub-chunk against that segment's
// session (GDN / QSA / PLE state), and the layer's experts are staged ONCE for every sub-chunk of the super-chunk -
// the streamed experts cost is shared by the prompts.  A single segment with no sessions given is exactly the usual run.
bool Prefill::run_multi(const std::vector<Seg>& segs, std::string& err) {
    err.clear();
    if (segs.empty()) { err = "prefill: no prompt"; return false; }
    int64_t total = 0;
    for (const Seg& sg : segs) total += sg.n;
    std::string why;
    if (hand_in_ != nullptr || !impl_) { err = "prefill: multi-prompt read declined (chunk hand-off in use)"; return false; }
    if (impl_->ss == nullptr || impl_->ss->meta_only) { err = "prefill: cannot run on a metadata-only session"; return false; }
    if (cyc_ != nullptr) { err = "prefill: multi-prompt read declined (a cyclic layer split)"; return false; }
    if (!tap_layers_.empty()) { err = "prefill: multi-prompt read declined (the DFlash2 prompt taps are for one prompt)"; return false; }
    for (size_t stage_i = 0; ; ++stage_i) {
        Prefill* q = this;
        for (size_t k = 0; k < stage_i && q != nullptr; ++k) q = q->next_;
        if (q == nullptr) break;
        for (const Seg& sg : segs) {
            core::SessionState* target = (stage_i < sg.stage_ss.size() && sg.stage_ss[stage_i]) ? sg.stage_ss[stage_i] : (q->impl_ ? q->impl_->ss : nullptr);
            if (target && target->shared_kv && !core::shared_kv_prepare_write(*target, sg.pos0, sg.n, (void*) q->impl_->cs, err)) return false;
        }
    }
    for (Prefill* q = this; q != nullptr; q = q->next_) q->lm_force_ = true;
    struct ForceOff { Prefill* h; ~ForceOff() { for (Prefill* q = h; q != nullptr; q = q->next_) q->lm_force_ = false; } } force_off{this};
    if (lm_prepare_chain(total, why, embd_rows != nullptr) <= 0) { err = "prefill: multi-prompt read declined: " + why; return false; }
    bool ok = lm_run(segs, 0, nullptr, err);
    std::string drain_err;
    if (!drain_pipeline(drain_err) && ok) {
        ok = false;
        err = drain_err;
    }
    for (Prefill* q = this; q != nullptr; q = q->next_) q->lm_mid_ = false;
    lm_release_chain();
    return ok;
}

bool Prefill::suffix_batch_can_run(const std::vector<Seg>& segs, std::string* why) const {
    auto decline = [&](const char* msg) {
        if (why != nullptr) *why = msg;
        return false;
    };
    if (!suffix_batch_enabled()) return decline("STRATA_SUFFIX_BATCH_PREFILL is off");
    if (!impl_ || impl_->g == nullptr || impl_->wt == nullptr || impl_->ss == nullptr) return decline("prefill not initialized");
    const Impl& m = *impl_;
    const core::ModelGeometry& g = *m.g;
    if (segs.size() < 2) return decline("fewer than 2 segments");
    if (next_ != nullptr || stage_lb_ != 0 || stage_le_ != g.n_layers) return decline("single-stage full-model only");
    if (hand_in_ != nullptr) return decline("chunk hand-off in use");
    if (cyc_ != nullptr || strata::kernels::loop_adapter().loaded()) return decline("loop adapter active");
    if (embd_rows != nullptr) return decline("image prompt");
    if (!tap_layers_.empty()) return decline("DFlash2 taps active");
    if (kva_config().on) return decline("STRATA_KVA active");
    if (m.pp || helper_ != nullptr || strata::mixture_of_experts::peer_portable()) return decline("peer GPU active");
    if (pf_r16() || pf_dm16() || strata::kernels::cvec().n_embd != 0) return decline("r16/dm16/cvec active");
    if (!staged_group_entry_on() || !staged_group_gather() || pf_wmma() || cpu_pool_ != nullptr ||
        ws::mode() != 0 || fused::p1a_wanted() || fused::h11p_wanted())
        return decline("non-fused expert mode active");
    if (strata::kernels::pattn_mode() != 0) return decline("STRATA_PATTN_SM60 active");
    if (std::getenv("STRATA_DBG_FEAT") || std::getenv("STRATA_DBG_ROUTE_OVERRIDE") ||
        std::getenv("STRATA_PREFILL_DUMP_R_ALL") || std::getenv("STRATA_DBG_NAN")) {
        return decline("debug dump hook active");
    }
    if (m.T <= 0 || m.group_cap != 0 || !m.GU || !m.H || !m.Xq || !m.Dm || !m.slot_dev || !m.src_dev ||
        !m.cache || !m.host_res || !m.mixed || !m.mixed_h || !m.mixed_bf || !m.bo || !m.inj || !m.R) {
        return decline("fused chunk buffers unavailable");
    }
    if (!m.fused_bufs) {
        const MoeBufs mb = moe_bufs((size_t) m.T, g.n_expert, false, m.tail_req);
        if (mb.gu * sizeof(float) < fused::group_bytes(m.T * K, (int) g.n_expert) ||
            mb.h * sizeof(float) < fused::act_bytes(m.T * K, kFF) ||
            mb.xq < fused::act_bytes(m.T, N)) {
            return decline("MoE scratch buffers smaller than fused layout");
        }
    }
    const strata::kernels::QsaShapes s_chk = core::qsa_shapes(g);
    const bool ple_needed = m.ss->ple.ready();
    for (const Seg& sg : segs) {
        if (sg.tokens == nullptr || sg.n <= 0 || sg.pos0 < 0) return decline("invalid segment bounds");
        core::SessionState* target = (!sg.stage_ss.empty() && sg.stage_ss[0] != nullptr) ? sg.stage_ss[0] : m.ss;
        if (target == nullptr) return decline("missing session state");
        if (ple_needed && target->ple_hist == nullptr) return decline("missing follower PLE history");
        if ((sg.pos0 + sg.n) / s_chk.idx_block + 2 > m.max_blocks) return decline("segment exceeds QSA score buffer");
        for (int64_t j = 0; j < target->qsa_alloc; ++j) {
            const core::QsaState& st = target->qsa_states[target->qsa_ord0 + j];
            if (st.idx_pooled_shared) return decline("STRATA_SHARED_IDX_POOL active");
            if (sg.pos0 + sg.n > st.max_cells) return decline("segment exceeds follower max_cells");
        }
    }
    const strata::kernels::cpu::ExpertLayout& lay = strata::kernels::cpu::expert_layout();
    if (!lay.native || (int64_t) lay.fmt.size() < g.n_layers) return decline("non-native expert layout");
    const MmqPlan& mp_chk = mmq_plan();
    bool need_stream = false;
    for (int64_t l = 0; l < g.n_layers; ++l) {
        if (m.cache && (size_t) l < mp_chk.direct.size() && mp_chk.direct[(size_t) l])
            return decline("MMQ direct layer active");
        const auto& f = lay.fmt[(size_t) l];
        if (f.had_gu || f.had_d) return decline("Hadamard-folded layer");
        const bool fp4_ok = !f.tail_off && f.gu_type == (int) strata::quant::Type::NVFP4 &&
                            f.d_type == (int) strata::quant::Type::NVFP4 && fp4_tc::wanted();
        const bool fp8_ok = !f.tail_off && fp8_mxf_prefill_wanted(f.gu_type, f.d_type);
        const bool nat_ok = fused::native_supported(f.gu_type, f.d_type);
        if (!fp4_ok && !fp8_ok && !nat_ok) return decline("layer unsupported by fused experts");
        for (int32_t e = 0; e < g.n_expert; ++e) {
            if (m.host_res[(size_t) l * (size_t) g.n_expert + (size_t) e] < 0) {
                need_stream = true;
                if (m.src == nullptr || m.ring < 2 || m.copy == nullptr || m.src->transient(l, e) ||
                    m.src->blob_stable(l, e) == nullptr)
                    return decline("non-resident expert requires transient stager");
            }
        }
    }
    (void) need_stream;
    SuffixBatchEligibility el{};
    el.enabled = true;
    el.single_stage = true;
    el.no_special_modes = true;
    el.native_fused_all = true;
    el.buffers_ready = true;
    el.experts_accessible = true;
    el.seg_count = segs.size();
    return suffix_batch_eligible(el);
}

bool Prefill::run_suffix_batch(const std::vector<Seg>& segs, std::string& err) {
    err.clear();
    std::string why;
    if (!suffix_batch_can_run(segs, &why)) {
        err = "prefill: suffix batch declined: " + why;
        return false;
    }
    Impl& m = *impl_;
    const core::OnDevice on_device(m.device);
    const core::ModelGeometry& g = *m.g;
    if (m.borrowed) m.pp_tracker.note_workspace_active();
    const strata::rt::Stream cs = m.cs;
    const int64_t L = g.n_layers;
    const int64_t NE = g.n_expert;
    const strata::kernels::QsaShapes s = core::qsa_shapes(g);
    const uint64_t gdn_floats = (uint64_t) strata::model::state_schema_from_geometry(g).recurrent_layer_floats();

    auto ss_of = [&](size_t si) -> core::SessionState* {
        return (!segs[si].stage_ss.empty() && segs[si].stage_ss[0] != nullptr) ? segs[si].stage_ss[0] : m.ss;
    };

    // Prepare all shared KV ranges BEFORE mutating any session state (OOM declines cleanly).
    for (size_t si = 0; si < segs.size(); ++si) {
        core::SessionState* target = ss_of(si);
        if (target && target->shared_kv && !core::shared_kv_prepare_write(*target, segs[si].pos0, segs[si].n, (void*) cs, err))
            return false;
    }

    suffix_batch_log_once(m.T, true);
    if (m.borrowed) m.pp_tracker.mark_all_dirty();

    std::vector<int64_t> seg_lens(segs.size()), seg_pos0(segs.size());
    std::vector<std::array<int32_t, 2>> seg_prev(segs.size());
    for (size_t si = 0; si < segs.size(); ++si) {
        seg_lens[si] = segs[si].n;
        seg_pos0[si] = segs[si].pos0;
        const core::SessionState* tss = ss_of(si);
        seg_prev[si] = {tss->ple_prev[0], tss->ple_prev[1]};
    }

    const std::vector<SuffixSuperBatch> batches = suffix_batch_pack_groups(seg_lens, seg_pos0, m.T);
    for (const auto& group : batches)
        std::fprintf(stderr, "joint admission: segments=%zu rows=%lld cap=%lld\n",
                     group.slices.size(), (long long)group.total_tokens, (long long)m.T);
    if (batches.empty()) {
        err = "prefill: suffix batch declined: empty plan";
        return false;
    }

    // Drain m.copy + cs on any early failure so staged H2D copies never dangle on error exit.
    bool copy_used = false;
    bool completed_ok = false;
    struct DrainOnFail {
        strata::rt::Stream cs;
        strata::rt::Stream copy;
        const bool& copy_used;
        const bool& completed_ok;
        ~DrainOnFail() {
            if (!completed_ok) {
                if (copy_used && copy != nullptr) (void) strata::rt::stream_sync(copy);
                if (cs != nullptr) (void) strata::rt::stream_sync(cs);
            }
        }
    } drain_on_fail{cs, m.copy, copy_used, completed_ok};

    const bool ple_on = m.ss->ple.ready();
    const bool ple_batch = ple_on && ple_batch_enabled() && strata::kernels::ple_native_postops_enabled() &&
                           (m.ss->ple.w.key_bf16 != nullptr || m.ss->ple.w.key_native_data != nullptr) &&
                           m.region_bytes / ((uint64_t) (3 * strata::kernels::NG_HC_DIM + N + 4) * 4 + (uint64_t) N * 2 + 4096) >= 64;
    const strata::kernels::cpu::ExpertLayout& lay = strata::kernels::cpu::expert_layout();
    static const int pf_batch = [] {
        const char* v = std::getenv("STRATA_PF_BATCH");
        const int n = v ? std::atoi(v) : 0;
        return n > 0 ? std::min(n, fused::kBatchRoom) : fused::kMaxBatch;
    }();
    static const bool old_sel = std::getenv("STRATA_SELECT_OLD") != nullptr;
    static const bool old_attn = std::getenv("STRATA_PROMPT_ATTN_OLD") != nullptr;
    static const bool per_token_idx = std::getenv("STRATA_INDEXER_PER_TOKEN") != nullptr;
    static const bool kv_host_dma = core::kv_host_dma_on(std::getenv("STRATA_KV_HOST_DMA"), true);

    // Helper: run exact run_impl HC read for a single slice of length `T_s` starting at residual `R_s`,
    // writing to `mixed_out` (nullable when half == 0), `mixed_h_out`, `mixed_bf_out`, `mixed_bf_lo_out`, `inj_out`.
    auto run_hc_read = [&](int64_t l, int half, const core::LayerView& v, const float* R_s, int64_t T_s,
                           float* mixed_out, uint16_t* mixed_h_out, uint16_t* mixed_bf_out,
                           uint16_t* mixed_bf_lo_out, float* inj_out) -> bool {
        (void) l;
        HcReadArgs ha{m.gemm, v};
        ha.half = half;
        ha.R = R_s;
        ha.T = T_s;
        ha.mixed = mixed_out;
        ha.mixed_h = mixed_h_out;
        ha.mixed_bf = mixed_bf_out;
        ha.mixed_bf_lo = mixed_bf_lo_out;
        ha.inj = inj_out;
        ha.xn = m.xn;
        ha.xn16 = m.xn16;
        ha.xn16_lo = m.xn16_lo;
        ha.rs = m.grs;
        ha.lo = m.lo;
        ha.lo16 = m.lo16;
        ha.lo16_lo = m.lo16_lo;
        ha.gated = m.gated;
        ha.xn_f16 = m.xn_f16;
        ha.gr_unfused = gr_unfused();
        ha.hc_pad = hc_pad();
        ha.pf_hcdown = pf_hcdown();
        ha.hc_upmix = hc_upmix();
        ha.switch_min_t = pf_switch_min_t();
        ha.hc_upmix_min_t = hc_upmix_min_t();
        ha.stream = cs;
        ha.err = &err;
        return strata::module::invoke("hyper_connection", "prefill_read", &ha) == strata::module::kOk;
    };

    for (const SuffixSuperBatch& sb : batches) {
        if (should_stop && should_stop()) { err = "cancelled"; return false; }
        const int64_t T_tot = sb.total_tokens;

        // 1. Embeddings for all packed tokens -> m.R [T_tot, D] (row-independent, 0-ULP).
        bool emb_batched = m.tok_dev != nullptr;
        const core::NativeEmbed* nemb = core::native_embed();
        const core::WeightRef* wemb = nemb ? nullptr : m.wt->find("token_embd.weight");
        if (emb_batched && nemb == nullptr &&
            (wemb == nullptr || wemb->codebook_iq4nl || wemb->ne0 != g.n_embd || wemb->group_elems <= 0 ||
             (wemb->code_bits != 2 && wemb->code_bits != 4 && wemb->code_bits != 8))) {
            emb_batched = false;
        }
        for (const SuffixSlice& sl : sb.slices) {
            const int64_t* toks = segs[sl.seg_idx].tokens + sl.seg_c0;
            for (int64_t t = 0; emb_batched && t < sl.n; ++t) {
                const int64_t tok = toks[t];
                if (tok < 0 || (wemb && tok >= wemb->ne1)) emb_batched = false;
                else m.tok_host[(size_t) (sl.off + t)] = (int32_t) tok;
            }
        }
        if (emb_batched) {
            if (!m.tok_up.upload(m.tok_dev, m.tok_host.data(), (size_t) T_tot, cs)) {
                err = "prefill (suffix batch): token id upload failed";
                return false;
            }
            if (nemb) {
                nemb->gather_dev(m.tok_dev, T_tot, m.emb, cs);
            } else {
                const auto* codes = (const uint8_t*) wemb->data;
                const auto* scales = (const float*) (codes + wemb->codes_bytes);
                const auto* offsets = wemb->has_offset ? (const float*) (codes + wemb->codes_bytes + wemb->scales_bytes) : nullptr;
                strata::kernels::embedding_gather_dev(codes, scales, offsets, m.tok_dev, (int) T_tot, wemb->ne0,
                                                      wemb->code_bits, wemb->code_bias, wemb->group_elems,
                                                      (uint64_t) (wemb->ne0 / (8 / wemb->code_bits)),
                                                      (uint64_t) (wemb->ne0 / wemb->group_elems), m.emb, cs);
            }
        } else {
            for (const SuffixSlice& sl : sb.slices) {
                const int64_t* toks = segs[sl.seg_idx].tokens + sl.seg_c0;
                for (int64_t t = 0; t < sl.n; ++t) {
                    if (!core::embed_row(*m.wt, g, toks[t], m.emb + (sl.off + t) * N, cs, err)) return false;
                }
            }
        }
        gr_broadcast(m.emb, m.R, T_tot, cs);

        // 2. Gather PLE rows for all slices in order using each segment's own ple_prev[0..1].
        if (ple_on) {
            if (strata::rt::event_sync(m.ple_copied[0]) != strata::rt::Ok) {
                err = "prefill (suffix batch): PLE buffer sync failed";
                return false;
            }
            for (const SuffixSlice& sl : sb.slices) {
                const int64_t* toks = segs[sl.seg_idx].tokens + sl.seg_c0;
                int32_t pv[2] = {seg_prev[sl.seg_idx][0], seg_prev[sl.seg_idx][1]};
                for (int64_t t = 0; t < sl.n; ++t) {
                    const int32_t tok = (int32_t) toks[t];
                    strata::kernels::ngram_rows(&tok, pv, 1, m.ss->ple.consts,
                                                m.ple_rows[0].data() + (sl.off + t) * strata::kernels::PLE_N_HEADS);
                    pv[0] = pv[1];
                    pv[1] = tok;
                }
                seg_prev[sl.seg_idx] = {pv[0], pv[1]};
            }
            int compact_fmt = 0;
            if (ple_compact_on() && m.ple_pageable[0].empty() && m.ple_raw_dev != nullptr) {
                if (m.ss->ple.table->gather_raw_iq4nl(m.ple_rows[0].data(), (size_t) T_tot, (uint8_t*) m.ple_emb_host[0]))
                    compact_fmt = 1;
                else if (m.ss->ple.table->gather_raw_q8_0(m.ple_rows[0].data(), (size_t) T_tot, (uint8_t*) m.ple_emb_host[0]))
                    compact_fmt = 2;
            }
            if (compact_fmt == 0 && !m.ss->ple.table->gather_batch(m.ple_rows[0].data(), (size_t) T_tot, m.ple_emb_host[0], err))
                return false;
            const size_t raw_row_b = compact_fmt == 2 ? (size_t) strata::kernels::PLE_ROW_BYTES_Q8_0
                                                      : (size_t) strata::kernels::PLE_ROW_BYTES;
            const size_t raw_bytes = (size_t) T_tot * strata::kernels::PLE_N_HEADS * raw_row_b;
            const strata::rt::Error uerr =
                compact_fmt != 0
                    ? strata::rt::memcpy_async(m.ple_raw_dev, m.ple_emb_host[0], raw_bytes, strata::rt::CopyHostToDevice, cs)
                    : (m.ple_pageable[0].empty()
                           ? strata::rt::memcpy_async(m.ple_emb, m.ple_emb_host[0], (size_t) T_tot * N * 4, strata::rt::CopyHostToDevice, cs)
                           : m.up_ring.h2d(m.ple_emb, m.ple_emb_host[0], (size_t) T_tot * N * 4, cs));
            if (uerr != strata::rt::Ok || strata::rt::event_record(m.ple_copied[0], cs) != strata::rt::Ok) {
                err = "prefill (suffix batch): PLE upload failed";
                return false;
            }
            if (compact_fmt == 2) strata::kernels::ple_q8_0_dequant(m.ple_raw_dev, T_tot * strata::kernels::PLE_N_HEADS, m.ple_emb, cs);
            else if (compact_fmt == 1) strata::kernels::ple_iq4nl_dequant(m.ple_raw_dev, T_tot * strata::kernels::PLE_N_HEADS, m.ple_emb, cs);
        }

        // 2b. Upload QSA step records ONCE for the whole super-batch (eliminates per-layer/per-slice host syncs!).
        for (const SuffixSlice& sl : sb.slices) {
            for (int64_t t = 0; t < sl.n; ++t) {
                strata::kernels::qsa_step_fill(m.steps_host.data() + (sl.off + t) * strata::kernels::kStepCount, sl.pos0 + t, s);
            }
        }
        if (!m.steps_up.upload(m.steps_dev, m.steps_host.data(), (size_t) T_tot * strata::kernels::kStepCount, cs)) {
            err = "prefill (suffix batch): QSA step upload failed";
            return false;
        }

        // 3. Layer loop: per-segment PLE + half 0 (GDN/QSA) at exact M=S_i; half 1 batches routed MoE across T_tot!
        int64_t gdn_index = 0, qsa_index = 0;
        int ring_cursor = 0;
        for (int64_t l = 0; l < L; ++l) {
            if (should_stop && should_stop()) { err = "cancelled"; return false; }
            core::progress_beat();
            const core::LayerView v(*m.wt, l);

            // Layer 1 PLE: per-segment at exact M=S_i against each segment's own ple_hist (shared weights on m.ss->ple, matching lm_run).
            if (l == 1 && ple_on) {
                for (const SuffixSlice& sl : sb.slices) {
                    core::SessionState& ss_cur = *ss_of(sl.seg_idx);
                    float* R_s = m.R + sl.off * D;
                    const float* emb_s = m.ple_emb + sl.off * N;
                    if (ple_batch) {
                        const strata::kernels::PleWeights& pw = m.ss->ple.w;
                        constexpr int64_t HD = strata::kernels::NG_HC_DIM;
                        const uint64_t per_token = (uint64_t) (3 * HD + N + 4) * 4 + (uint64_t) N * (bf16x2(m.f16_io) ? 4 : 2) + 4096;
                        const int64_t SB = std::min<int64_t>(sl.n, (int64_t) (m.region_bytes / per_token));
                        {
                            strata::per_layer_embedding::PlePrefillBatchArgs pa{&m.gemm, m.region, &pw, emb_s, R_s,
                                                                    ss_cur.ple_hist, sl.n, SB, bf16x2(m.f16_io),
                                                                    N, D, cs, &err, "prefill PLE (suffix batch)"};
                            if (strata::module::invoke("per_layer_embedding", "prefill_batch", &pa) !=
                                strata::module::kOk)
                                return false;
                        }
                    } else {
                        for (int64_t t = 0; t < sl.n; ++t) {
                            strata::kernels::PleOut po;
                            po.normalized = m.ple_norm;
                            po.result = R_s + t * D;
                            try {
                                strata::kernels::ple_block(emb_s + t * N, R_s + t * D, ss_cur.ple_hist, m.ss->ple.w, po,
                                                           m.ss->ple.scratch, cs);
                            } catch (const std::exception& e) { err = std::string("prefill PLE (suffix batch): ") + e.what(); return false; }
                            strata::kernels::ple_history_advance(ss_cur.ple_hist, m.ple_norm, cs);
                        }
                    }
                }
            }

            // ---- Half 0: Attention (GDN or QSA) per segment at exact M=S_i against seg's SessionState (0-ULP).
            if (!m.topology.is_qsa(l)) {
                for (const SuffixSlice& sl : sb.slices) {
                    core::SessionState& ss_cur = *ss_of(sl.seg_idx);
                    float* R_s = m.R + sl.off * D;
                    if (!run_hc_read(l, 0, v, R_s, sl.n, nullptr, m.mixed_h, m.mixed_bf, m.mixed_bf_lo, m.inj)) return false;
                    ss_cur.flush_gdn_deferred_layer(gdn_index, cs);
                    float* state = ss_cur.gdn_state + (size_t) (gdn_index - ss_cur.gdn_ord0) * gdn_floats;
                    float* conv = state + strata::model::state_schema_from_geometry(g).recurrent_floats;
                    GdnMixerArgs ga{m.gemm, g, v};
                    ga.mixed_h = m.mixed_h;
                    ga.mixed_bf = m.mixed_bf;
                    ga.mixed_bf_lo = m.mixed_bf_lo;
                    ga.qkv = m.qkv; ga.z = m.z; ga.ab = m.ab; ga.gate = m.gate; ga.beta = m.beta;
                    ga.hbuf = m.hbuf; ga.y = m.y; ga.y_h = m.y_h; ga.bo = m.bo;
                    ga.state = state; ga.conv = conv; ga.n = sl.n;
                    ga.ld_y = pf_pad() && sl.n >= std::max<int64_t>(pf_switch_min_t(), 64) ? ZV + ZV_PAD : 0;
                    ga.allow_fused = false;
                    ga.proj_x_bf16 = false;
                    ga.stream = cs;
                    ga.err = &err;
                    if (strata::module::invoke("gated_deltanet", "prefill_mixer", &ga) != strata::module::kOk) return false;
                    gr_write(R_s, m.bo, m.inj, HC, sl.n, cs);
                }
                ++gdn_index;
            } else {
                for (const SuffixSlice& sl : sb.slices) {
                    core::SessionState& ss_cur = *ss_of(sl.seg_idx);
                    const core::QsaState& st = ss_cur.qsa_states[qsa_index];
                    float* R_s = m.R + sl.off * D;
                    const int32_t* steps_s_dev = m.steps_dev + sl.off * strata::kernels::kStepCount;
                    const int32_t* steps_s_host = m.steps_host.data() + sl.off * strata::kernels::kStepCount;
                    if (!run_hc_read(l, 0, v, R_s, sl.n, nullptr, m.mixed_h, m.mixed_bf, m.mixed_bf_lo, m.inj)) return false;
                    QsaMixerArgs qa{m.gemm, g, v, st, s};
                    qa.mixed_h = m.mixed_h; qa.mixed_bf = m.mixed_bf; qa.mixed_bf_lo = m.mixed_bf_lo;
                    qa.Kc = m.Kc; qa.Vc = m.Vc; qa.Qf = m.Qf; qa.q_idx = m.q_idx; qa.idx_raw = m.idx_raw;
                    qa.q = m.q; qa.attn = m.attn; qa.attn_h = m.attn_h; qa.attn_scratch = m.attn_scratch;
                    qa.bo = m.bo; qa.sel_scores = m.sel_scores; qa.sel_ids = m.sel_ids;
                    qa.steps_dev = steps_s_dev; qa.steps_host = steps_s_host;
                    qa.stage = &m.stage; qa.ident_table = m.ident_table;
                    qa.n = sl.n; qa.p0 = sl.pos0;
                    qa.ld_a = pf_pad() && sl.n >= std::max<int64_t>(pf_switch_min_t(), 64) ? ZV + ZV_PAD : 0;
                    qa.max_cells = st.max_cells; qa.sel_batch = m.sel_batch; qa.max_blocks = m.max_blocks;
                    qa.attn_batch = m.attn_batch; qa.cap = m.cap; qa.max_rows = m.T;
                    qa.selector_op = m.selector_op;
                    qa.allow_shared_index = false;
                    qa.unstage_hybrid = true;
                    qa.mirror_exclude_dma = true;
                    qa.per_token_idx = per_token_idx;
                    qa.old_sel = old_sel;
                    qa.old_attn = old_attn;
                    qa.kv_host_dma = kv_host_dma;
                    qa.allow_o_bf16 = false;
                    qa.stream = cs;
                    qa.err = &err;
                    if (strata::module::invoke("sparse_attention", "prefill_mixer", &qa) != strata::module::kOk) return false;
                    gr_write(R_s, m.bo, m.inj, HC, sl.n, cs);
                }
                ++qsa_index;
            }

            // ---- Half 1: MoE.
            // Phase 1a: HC read for EVERY slice first (disjoint from m.region so STRATA_PF_HC_REGION never aliases m.ids/m.w).
            for (const SuffixSlice& sl : sb.slices) {
                if (!run_hc_read(l, 1, v, m.R + sl.off * D, sl.n,
                                 m.mixed + sl.off * N, m.mixed_h + sl.off * N, m.mixed_bf + sl.off * N,
                                 m.mixed_bf_lo ? m.mixed_bf_lo + sl.off * N : nullptr,
                                 m.inj + sl.off * HC))
                    return false;
            }
            // Phase 1b: Router + Shared Expert per slice at exact M=S_i (0-ULP cuBLAS parity).
            for (const SuffixSlice& sl : sb.slices) {
                const uint16_t* mbf_s = m.mixed_bf + sl.off * N;
                const uint16_t* mbf_lo_s = m.mixed_bf_lo ? (m.mixed_bf_lo + sl.off * N) : nullptr;
                const uint16_t* mh_s = m.mixed_h + sl.off * N;
                MoeRouterArgs ra{m.gemm, v};
                ra.mixed_bf = mbf_s; ra.mixed_bf_lo = mbf_lo_s; ra.logits = m.logits;
                ra.ids = m.ids + sl.off * K; ra.weights = m.w + sl.off * K;
                ra.T = sl.n; ra.n_expert = NE; ra.stream = cs; ra.err = &err;
                if (strata::module::invoke("mixture_of_experts", "router_prefill", &ra) != strata::module::kOk) return false;
                SharedExpertGateArgs sga{m.gemm, v};
                sga.mixed_bf = mbf_s; sga.mixed_bf_lo = mbf_lo_s; sga.sg = m.sg + sl.off; sga.temp = m.logits;
                sga.T = sl.n; sga.where = "prefill (suffix batch): shared gate"; sga.stream = cs; sga.err = &err;
                if (strata::module::invoke("shared_expert", "gate_prefill", &sga) != strata::module::kOk) return false;
                SharedExpertArgs sa{m.gemm, v};
                sa.mixed_h = mh_s; sa.mixed_bf = mbf_s; sa.gate = m.sgate; sa.up = m.sup; sa.h16 = m.sh_h;
                sa.shared = m.shared + sl.off * N; sa.T = sl.n;
                sa.proj_x_bf16 = false; sa.allow_h16_bf16 = false; sa.stream = cs; sa.err = &err;
                if (strata::module::invoke("shared_expert", "prefill", &sa) != strata::module::kOk) return false;
            }
            // Phase 1c: ONE batched routed-MoE pass across ALL T_tot tokens (reads all 256 experts ONCE!).
            const auto& f = lay.fmt[(size_t) l];
            strata::mixture_of_experts::MoeExpertsBatchArgs ea{l, T_tot, K, NE, N, pf_batch,
                                                  f.gu_type, f.d_type, f.gu_row, f.d_row, f.up_off, f.down_off,
                                                  f.tail_off, (size_t) lay.blob_bytes(l),
                                                  m.mixed, m.Xq, m.H, m.Dm, m.GU, m.ids, m.slot_dev, m.src_dev,
                                                  m.host_res + (size_t) l * (size_t) NE,
                                                  m.w, m.shared, m.sg, m.bo,
                                                  m.src, m.cache, m.stage_dev, m.copied, m.used, m.used_of,
                                                  m.stage_live, m.ring, ring_cursor, cs, m.copy, copy_used,
                                                  stats_.experts_resident, stats_.experts_streamed, err};
            if (strata::module::invoke("mixture_of_experts", "experts_batch", &ea) != strata::module::kOk) return false;
            // Phase 1d: HC write per slice back into m.R.
            for (const SuffixSlice& sl : sb.slices) {
                gr_write(m.R + sl.off * D, m.bo + sl.off * N, m.inj + sl.off * HC, HC, sl.n, cs);
            }
        }

        stats_.tokens += T_tot;
        ++stats_.chunks;
        strata::dispatch::note("suffix_batch_prefill");

        if (on_chunk || on_stage_chunk || on_multi_chunk) {
            if (strata::rt::stream_sync(cs) != strata::rt::Ok) {
                err = std::string("prefill (suffix batch): ") + strata::rt::error_string(strata::rt::last_error());
                return false;
            }
            for (const SuffixSlice& sl : sb.slices) {
                if (sl.seg_idx == 0) {
                    if (on_stage_chunk && !on_stage_chunk(sl.pos0 + sl.n, err)) return false;
                    if (on_chunk && !on_chunk(m.R + sl.off * D, sl.n, sl.pos0, err)) return false;
                }
                if (on_multi_chunk && !on_multi_chunk(sl.seg_idx, m.R + sl.off * D, sl.n, sl.pos0, err)) return false;
            }
        }
    }

    if (strata::rt::stream_sync(cs) != strata::rt::Ok) {
        err = std::string("prefill (suffix batch): ") + strata::rt::error_string(strata::rt::last_error());
        return false;
    }
    completed_ok = true;
    for (size_t si = 0; si < segs.size(); ++si) {
        core::SessionState* tss = ss_of(si);
        tss->ple_prev[0] = seg_prev[si][0];
        tss->ple_prev[1] = seg_prev[si][1];
    }
    return true;
}

bool Prefill::lm_run(const std::vector<Seg>& segs, int depth, const std::vector<LmSub>* given_super, std::string& err) {
    err.clear();
    Impl& m = *impl_;
    const core::OnDevice on_device(m.device);
    const core::ModelGeometry& g = *m.g;
    if (m.borrowed) m.pp_tracker.note_workspace_active();
    // the session of segment i on THIS stage: the segment's own (stage depth `depth`), else this stage's main session
    auto ss_of = [&](size_t i) -> core::SessionState* {
        const Seg& sg = segs[i];
        return (size_t) depth < sg.stage_ss.size() && sg.stage_ss[(size_t) depth] != nullptr ? sg.stage_ss[(size_t) depth] : m.ss;
    };
    core::SessionState* ssp = ss_of(0);
    const bool multi = segs.size() > 1;
    int64_t n = 0;                       // all the prompts' tokens
    for (const Seg& sg : segs) n += sg.n;
    const int64_t pos0 = segs[0].pos0;   // (only the progress line's)
    const auto t_start = Clock::now();
    const strata::rt::Stream cs = (strata::rt::Stream) m.cs;
    Impl::LmBufs& lb = m.lm;
    const int64_t L = g.n_layers;
    static const bool per_token_idx = std::getenv("STRATA_INDEXER_PER_TOKEN") != nullptr;
    static const bool old_sel = std::getenv("STRATA_SELECT_OLD") != nullptr;
    static const bool old_attn = std::getenv("STRATA_PROMPT_ATTN_OLD") != nullptr;
    static const bool kv_host_dma = core::kv_host_dma_on(std::getenv("STRATA_KV_HOST_DMA"), true);
    // a layer split's stage (2026-10-24): its layers [LB, LE); a later stage's rows arrive in R_host, written by the
    // stage before it, and a stage before the last writes its final rows into the next stage's R_host, then runs
    // the next stage on that super-chunk on a thread while it reads its own next super-chunk (one hand-off buffer:
    // its final pass waits until the next stage has finished the previous one)
    const int64_t LB = stage_lb_, LE = stage_le_;
    if (hand_in_ == nullptr) stopped_at_ = -1;   // (stop_at_chunk is declined: this run reads every token)
    strata::kernels::QsaShapes s = core::qsa_shapes(g);   // as 0.2.2's run_impl
    const uint64_t gdn_floats = (uint64_t) strata::model::state_schema_from_geometry(g).recurrent_layer_floats();
    std::vector<std::array<int32_t, 2>> prevs(segs.size());
    for (size_t i = 0; i < segs.size(); ++i) prevs[i] = {ss_of(i)->ple_prev[0], ss_of(i)->ple_prev[1]};
    PfTimer pt;
    // the MMQ row table lives in the borrowed cache slots when the prompt path borrows: written for every prompt
    // (none without an MMQ layer: the FP16 path has no such table)
    if (m.ids_identity) mmq::iota(m.ids_identity, (int64_t) mmq_ids_rows((size_t) m.T), m.cs);
    // ---- the PLE rows, read per chunk on a thread as run_impl does (the same state machine, in chunk order)
    const bool ple_on = m.ss->ple.ready();
    const bool ple_batch_env = ple_batch_enabled();
    const bool ple_batch = ple_on && ple_batch_env && strata::kernels::ple_native_postops_enabled() &&
                           (m.ss->ple.w.key_bf16 != nullptr || m.ss->ple.w.key_native_data != nullptr) &&
                           m.region_bytes / ((uint64_t) (3 * strata::kernels::NG_HC_DIM + N + 4) * 4 + (uint64_t) N * 2 + 4096) >= 64;
    // ---- the plan.  A segment is cut into pieces of at most S tokens (the usual super-chunks), each piece into
    // sub-chunks of m.T tokens from the piece's start; pieces of several segments are packed into one super-chunk while
    // their rows fit S.  One segment: exactly the usual super-chunks.
    const int64_t S = m.lm.S;
    // the sub-chunk size of a multi-prompt read: what every stage of the chain can take (the stages' chunks may differ)
    int64_t tsub = m.T;
    if (lm_force_)
        for (const Prefill* q = this; q != nullptr; q = q->next_) tsub = std::min(tsub, q->impl_->T);
    std::vector<std::vector<LmSub>> supers_own;
    const std::vector<std::vector<LmSub>>* supers_p = &supers_own;
    std::vector<std::vector<LmSub>> one_given;
    if (given_super != nullptr) {
        one_given.push_back(*given_super);
        supers_p = &one_given;
    } else {
        std::vector<LmSub> cur;
        int64_t cur_rows = 0;
        for (size_t si = 0; si < segs.size(); ++si)
            for (int64_t p0s = 0; p0s < segs[si].n; p0s += S) {
                const int64_t piece = std::min(S, segs[si].n - p0s);
                if (!cur.empty() && cur_rows + piece > S) {
                    supers_own.push_back(std::move(cur));
                    cur.clear();
                    cur_rows = 0;
                }
                for (int64_t c0s = 0; c0s < piece; c0s += tsub) {
                    LmSub sb;
                    sb.seg = (int) si;
                    sb.c0 = p0s + c0s;
                    sb.T = std::min(tsub, piece - c0s);
                    sb.t0 = cur_rows + c0s;
                    cur.push_back(sb);
                }
                cur_rows += piece;
            }
        if (!cur.empty()) supers_own.push_back(std::move(cur));
    }
    const std::vector<std::vector<LmSub>>& supers = *supers_p;
    std::vector<std::pair<int, int>> flat;   // every sub-chunk in order: (super-chunk, sub-chunk)
    for (size_t si = 0; si < supers.size(); ++si)
        for (size_t c = 0; c < supers[si].size(); ++c) flat.push_back({(int) si, (int) c});
    std::vector<int64_t> flat_base(supers.size(), 0);
    for (size_t si = 1; si < supers.size(); ++si) flat_base[si] = flat_base[si - 1] + (int64_t) supers[si - 1].size();
    auto sub_at = [&](int64_t gi) -> const LmSub& { return supers[(size_t) flat[(size_t) gi].first][(size_t) flat[(size_t) gi].second]; };
    const std::array<int32_t, 2> prev_none{-1, -1};
    (void) prev_none;
    std::vector<std::array<int32_t, 2>> prev0s = prevs;
    auto ple_gather = [&m, &segs, &ss_of, &prev0s, &sub_at](int64_t gi, int buf, std::string& e) -> bool {
        const LmSub& sb = sub_at(gi);
        const int64_t* tokens = segs[(size_t) sb.seg].tokens;
        core::SessionState* ssq = ss_of((size_t) sb.seg);
        const int64_t c0 = sb.c0, T = sb.T;
        const std::array<int32_t, 2>& prev0 = prev0s[(size_t) sb.seg];
        auto at = [&](int64_t i) { return i < 2 ? prev0[(size_t) i] : (int32_t) tokens[i - 2]; };
        int32_t pv[2] = {at(c0), at(c0 + 1)};
        for (int64_t t = 0; t < T; ++t) {
            const int32_t tok = (int32_t) tokens[c0 + t];
            strata::kernels::ngram_rows(&tok, pv, 1, m.ss->ple.consts,
                                        m.ple_rows[buf].data() + t * strata::kernels::PLE_N_HEADS);
            pv[0] = pv[1];
            pv[1] = tok;
        }
        return m.ss->ple.table->gather_batch(m.ple_rows[buf].data(), (size_t) T, m.ple_emb_host[buf], e);
    };
    std::string ple_next_err;
    std::future<bool> ple_next;
    int ple_buf = 0;
    auto ple_land = [&](int64_t gi, int64_t T) -> bool {
        const auto tp = Clock::now();
        if (!ple_next.get()) { err = ple_next_err; return false; }
        // #1996: the pageable fallback (no RAM to pin) goes up through a pinned slot; the pinned buffers as before
        if ((m.ple_pageable[ple_buf].empty()
                 ? strata::rt::memcpy_async(m.ple_emb, m.ple_emb_host[ple_buf], (size_t) T * N * 4, strata::rt::CopyHostToDevice, cs)
                 : m.up_ring.h2d(m.ple_emb, m.ple_emb_host[ple_buf], (size_t) T * N * 4, cs)) != strata::rt::Ok ||
            strata::rt::event_record(m.ple_copied[ple_buf], cs) != strata::rt::Ok) {
            err = std::string("prefill: the PLE rows' upload failed: ") + strata::rt::error_string(strata::rt::last_error());
            return false;
        }
        if (gi + 1 < (int64_t) flat.size()) {
            if (strata::rt::event_sync(m.ple_copied[ple_buf ^ 1]) != strata::rt::Ok) {
                err = std::string("prefill: the PLE rows' upload failed: ") + strata::rt::error_string(strata::rt::last_error());
                return false;
            }
            ple_next = std::async(std::launch::async, [&ple_gather, &ple_next_err, c1 = gi + 1, b = ple_buf ^ 1] {
                strata::aux_cpus::pin_current_thread();
                return ple_gather(c1, b, ple_next_err);
            });
        }
        ple_buf ^= 1;
        stats_.ms_ple += ms_since(tp);
        return true;
    };
    // the chunk buffers this path points into the super-chunk (restored on every return)
    struct Restore {
        Impl& m;
        float *R, *mixed, *inj;
        uint16_t* mixed_h;
        ~Restore() { m.R = R; m.mixed = mixed; m.inj = inj; m.mixed_h = mixed_h; }
    } restore{m, m.R, m.mixed, m.inj, m.mixed_h};
    float* const R_chunk = m.R;
    const strata::kernels::cpu::ExpertLayout& lay = strata::kernels::cpu::expert_layout();
    double ms_attn = 0, ms_experts = 0, ms_host_tables = 0, ms_wait_a = 0;
    // the layer-major walk counts the MODEL's experts (g.n_expert, 256 in a GSQ-RCO Coder pack), not the compiled shape's NE: a phantom expert 256.. asked the stager for a blob the pack does not have (#5104, #6018)
    const int32_t NEr = strata::prefill::lm_expert_count(g.n_expert, NE);
    std::vector<int> pf_job((size_t) NEr, -1);   // the layer's prefetch: expert -> stager job (-1: not streamed)
    // every streamed expert of layer l, in id order, to the stager - started with the layer's attention halves, so
    // the NVMe / page-cache reads overlap them (at a super-chunk's size nearly every expert is routed)
    static const bool pf_on = [] { const char* e = std::getenv("STRATA_LM_PREFETCH"); return e == nullptr || e[0] != '0'; }();
    auto expert_blob_bytes = [&](int64_t ll, int32_t ee) -> size_t {
        (void) ee;
        return (size_t) lay.blob_bytes(ll);
    };
    auto lm_prefetch = [&](int64_t l) -> bool {
        std::fill(pf_job.begin(), pf_job.end(), -1);
        if (m.src == nullptr || !pf_on) return true;
        std::vector<Stager::Job> js;
        const bool pdirect = false;   // (STRATA_PREFILL_DIRECT, #1670's other commit, is not ported)
        for (const int32_t e : strata::prefill::lm_streamed_experts(l, NEr, m.cache ? m.host_res : nullptr, [&](int64_t ll, int32_t ee) { return m.src->pinned(ll, ee); })) {
            const size_t bb = expert_blob_bytes(l, e);
            pf_job[(size_t) e] = (int) js.size();
            if (pdirect || m.src->transient(l, e)) {
                js.push_back({nullptr, bb, m.src, (int32_t) l, e});
                continue;
            }
            const uint8_t* b = m.src->blob_stable(l, e);
            if (!b) {   // #4695: no contiguous mapped blob (Windows, the mapping dropped for unbuffered reads): the source copies it itself
                js.push_back({nullptr, bb, m.src, (int32_t) l, e});
                continue;
            }
            js.push_back({b, bb});
        }
        m.stager->start(std::move(js));
        return true;
    };
    struct StagerStop {
        Stager* st;
        ~StagerStop() { if (st) st->finish(); }   // an early return in a layer's attention halves
    } stager_stop{m.stager.get()};
    int64_t lm_streamed = 0, lm_resident = 0, lm_groups = 0, lm_supers = 0, lm_groups_f16 = 0, lm_groups_fz = 0;
    uint64_t lm_bytes = 0;
    // the MoE buffers' rows (Xq, GU, H, Hq, Dm): a group's most (STRATA_PF_GROUP_SCRATCH: the scratch's cap)
    const int64_t G = m.group_cap > 0 ? std::min(m.T * K, m.group_cap) : m.T * K;

    // ---- one layer's experts over the super-chunk's Sn tokens
    auto lm_experts = [&](int64_t l, int64_t Sn) -> bool {
        const auto th0 = Clock::now();
        const int64_t rows = Sn * K;
        int32_t* idsw = lb.idsw_host;
        strata::rt::memcpy_async(idsw, lb.ids, (size_t) rows * 4, strata::rt::CopyDeviceToHost, cs);
        strata::rt::memcpy_async(idsw + rows, lb.w, (size_t) rows * 4, strata::rt::CopyDeviceToHost, cs);
        core::progress_at("reading the prompt (layer-major): waiting for the GPU (attention, router) at layer", l, pos0);
        if (strata::rt::stream_sync(cs) != strata::rt::Ok) {
            err = std::string("prefill (layer-major): ") + strata::rt::error_string(strata::rt::last_error());
            return false;
        }
        core::progress_at("reading the prompt (layer-major): the experts of layer", l, pos0);
        pt.fold();
        ms_wait_a += ms_since(th0);
        const auto th1 = Clock::now();
        const int32_t* ids_h = idsw;
        const float* w_h = (const float*) (idsw + rows);
        std::vector<int32_t> cnt((size_t) NEr, 0), off((size_t) NEr + 1, 0);
        for (int64_t i = 0; i < rows; ++i) {
            const int32_t e = ids_h[(size_t) i];
            if (e < 0 || e >= NEr) { err = "prefill (layer-major): routed id out of range"; return false; }
            ++cnt[(size_t) e];
        }
        if (on_routes) on_routes(l, ids_h, rows);
        const int mmq_gt = lay.native ? lay.fmt[(size_t) l].gu_type : 42;
        const int mmq_dt = lay.native ? lay.fmt[(size_t) l].d_type : 42;
        const bool q4s_l = false;
        const bool fz_l = !q4s_l && lb.xa != nullptr && lm_fused_layer(l, m.group_cap > 0);
        // a layer MMQ does not take runs run_impl's FP16 path (port, 2026-10-24): each expert dequantized to FP16 once
        // per super-chunk, then per entry its rows' FP16 inputs (lb.mixed_h, the bits run_impl's gather reads) through
        // two FP16 GEMMs into the group's Dm rows; the group's rows are added per token as on the MMQ path
        const bool fp16_l = !q4s_l && !mmq_plan().layer[(size_t) l] && !fz_l;   // (fz_l without an MMQ layer: a build without MMQ, a layer of the plan's `fo` set)
        for (int32_t e = 0; e < NEr; ++e) off[(size_t) e + 1] = off[(size_t) e] + cnt[(size_t) e];
        // ---- the routed experts: partition by readiness tier (Tier 0 VRAM resident -> Tier 1 pinned host RAM ->
        // Tier 2 unpinned/file stager) so all VRAM-resident experts compute immediately while `m.copy` double-buffers
        // Tier 1/2 experts in parallel (and Tier 2 keeps ascending ID order so prefetched Stager indices stay monotonic).
        std::vector<int32_t> uniq;
        for (int32_t e = 0; e < NEr; ++e)
            if (cnt[(size_t) e] > 0) uniq.push_back(e);
        auto resident = [&](int32_t e) { return m.host_res && m.cache && m.host_res[(size_t) l * NEr + e] >= 0; };
        const int32_t* layer_res = m.host_res && m.cache ? m.host_res + (size_t) l * NEr : nullptr;
        if (!fp16_l && !fz_l && !q4s_l && detail::mmq_tier_sort_requested()) {
            std::vector<char> layer_pin;
            if (m.src != nullptr) {
                layer_pin.assign((size_t) NEr, 0);
                for (int32_t e : uniq)
                    if (!layer_res || layer_res[(size_t) e] < 0)
                        layer_pin[(size_t) e] = m.src->pinned(l, e) ? 1 : 0;
            }
            detail::mmq_lm_sort_uniq(cnt, off, uniq, layer_res, layer_pin.empty() ? nullptr : layer_pin.data(), pf_on);
        } else if (layer_res != nullptr && m.src != nullptr && !uniq.empty()) {
            bool has_res = false, has_miss = false;
            for (int32_t e : uniq) {
                if (layer_res[(size_t) e] >= 0) has_res = true;
                else has_miss = true;
                if (has_res && has_miss) break;
            }
            if (has_res && has_miss) {
                std::vector<char> layer_pin((size_t) NEr, 0);
                for (int32_t e : uniq)
                    if (layer_res[(size_t) e] < 0)
                        layer_pin[(size_t) e] = m.src->pinned(l, e) ? 1 : 0;
                std::stable_sort(uniq.begin(), uniq.end(), [&](int32_t a, int32_t b) {
                    const int ta = detail::mmq_expert_tier(a, layer_res, layer_pin.data());
                    const int tb = detail::mmq_expert_tier(b, layer_res, layer_pin.data());
                    return ta != tb ? ta < tb : a < b;
                });
                for (size_t e = 0; e + 1 < off.size(); ++e)
                    if (cnt[e] == 0) off[e] = 0;
                int32_t cursor = 0;
                for (int32_t e : uniq) {
                    off[(size_t) e] = cursor;
                    cursor += cnt[(size_t) e];
                }
                if (!off.empty()) off.back() = cursor;
            }
        }
        // the stager was started with every streamed expert of the layer when its attention halves began (the
        // prefetch); an expert the routing skipped is never waited for (a later job's issue covers its buffer)
        std::vector<int> job_of(uniq.size(), -1), stage_of(uniq.size(), -1);
        for (size_t u = 0; u < uniq.size(); ++u) job_of[u] = pf_job[(size_t) uniq[u]];
        for (int32_t e = 0; e < NEr; ++e)   // prefetched but not routed: not read, if not started yet
            if (cnt[(size_t) e] == 0 && pf_job[(size_t) e] >= 0) m.stager->skip(pf_job[(size_t) e]);
        if (!pf_on && m.src != nullptr) {   // STRATA_LM_PREFETCH=0: the routed experts only, started now
            std::vector<Stager::Job> js;
            const bool pdirect = false;   // (STRATA_PREFILL_DIRECT, #1670's other commit, is not ported)
            for (size_t u = 0; u < uniq.size(); ++u) {
                const int32_t e = uniq[u];
                if (resident(e) || m.src->pinned(l, e)) continue;
                const size_t bb = expert_blob_bytes(l, e);
                job_of[u] = (int) js.size();
                if (pdirect || m.src->transient(l, e)) {
                    js.push_back({nullptr, bb, m.src, (int32_t) l, e});
                    continue;
                }
                const uint8_t* b = m.src->blob_stable(l, e);
                if (!b) {   // #4695: as in lm_prefetch
                    js.push_back({nullptr, bb, m.src, (int32_t) l, e});
                    continue;
                }
                js.push_back({b, bb});
            }
            m.stager->start(std::move(js));
        }
        struct StagerDone {
            Stager* st;
            ~StagerDone() { if (st) st->finish(); }
        } stager_done{m.stager.get()};
        // the tables: rows sorted by expert (token order within one), then per group its bounds and per-token CSR
        int32_t* th = lb.tab_host;
        int32_t* row_tok = th;
        std::vector<float> row_w((size_t) rows);
        {
            std::vector<int32_t> fill(off.begin(), off.end() - 1);
            for (int64_t i = 0; i < rows; ++i) {
                const int32_t e = ids_h[(size_t) i];
                const int32_t p = fill[(size_t) e]++;
                row_tok[p] = (int32_t) (i / K);
                row_w[(size_t) p] = w_h[(size_t) i];
            }
        }
        // P4-SMALL / Q4S / MMQ group gather: a fused, Q4S, or grouped-MMQ layer holds its open group's staged slots until
        // the group's launch, double-buffered on `m.copy` overlapped with `cs`.
        // For Q4S (.strata), allow up to 64 experts per launch (matching Q4sGroup::kMax) while capping staged
        // experts per group to stage_n/2 so Group k computes while m.copy prefetches Group k+1!
        static const bool lm_group_env = [] {
            const char* v = std::getenv("STRATA_PREFILL_GROUP_GATHER");
            return v == nullptr || std::atoi(v) != 0;
        }();
        constexpr int kQ4sLmGroupMax = 64;
        const bool group_lm = lm_group_env && !q4s_l && !fz_l && !fp16_l && lay.native && MMQ_GROUP <= mmq::kGatherGroupMax;
        const bool need_grp = q4s_l || fz_l || group_lm;
        const int want_stage = q4s_l ? std::max(stage_grp(), 128)
                                     : (need_grp ? std::max(stage_grp(), 64) : std::max(STAGE, 32));
        const int stage_n = m.ring > 0 ? std::min(m.ring, want_stage) : (need_grp ? STAGE_GRP : STAGE);
        const int max_grp_exps = q4s_l ? kQ4sLmGroupMax : MMQ_GROUP;
        const int max_grp_staged = strata::core::lm_max_grp_staged(max_grp_exps, stage_n);
        struct Entry { int32_t e, r0, nr; };
        std::vector<Entry> ents;
        for (int32_t e : uniq)
            for (int32_t r = off[(size_t) e]; r < off[(size_t) e] + cnt[(size_t) e]; r += (int32_t) G)
                ents.push_back({e, r, (int32_t) std::min<int64_t>(G, off[(size_t) e] + cnt[(size_t) e] - r)});
        struct Grp { size_t j0, j1; int32_t r0, nr, maxr; int64_t b_at, u_at, uo_at, nu; };
        std::vector<Grp> grps;
        for (size_t j = 0; j < ents.size();) {
            Grp gp{};
            gp.j0 = j;
            gp.r0 = ents[j].r0;
            int32_t nr = 0, maxr = 0;
            int n_staged = 0;
            while (j < ents.size() && j - gp.j0 < (size_t) max_grp_exps && nr + ents[j].nr <= G) {
                const bool is_stg = !resident(ents[j].e);
                if (is_stg && n_staged >= max_grp_staged) break;
                nr += ents[j].nr;
                maxr = std::max(maxr, ents[j].nr);
                if (is_stg) ++n_staged;
                ++j;
            }
            gp.j1 = j;
            gp.nr = nr;
            gp.maxr = maxr;
            grps.push_back(gp);
        }
        const int64_t E = (int64_t) ents.size();
        if (E > lm_entries_max(rows, G)) { err = "prefill (layer-major): more expert entries than the tables hold"; return false; }
        int64_t at = rows;
        int32_t* bounds = th + at;
        int64_t b_used = 0;
        at += 2 * lm_entries_max(rows, G);
        int32_t* u_tok = th + at;
        at += rows;
        int32_t* u_off = th + at;
        at += rows + lm_entries_max(rows, G);
        int32_t* u_rows = th + at;
        at += rows;
        float* u_w = (float*) (th + at);
        at += rows;
        if (at > (int64_t) lb.tab_n || at > (int64_t) lb.tab_host_n) { err = "prefill (layer-major): the tables overflow"; return false; }
        int64_t u_used = 0, uo_used = 0;
        // per group, the tokens in order of first appearance and each token's rows in row order (counting, O(rows));
        // `slot` maps a token to its place in the group (-1: not in it), reset through the group's own token list
        std::vector<int32_t> slot((size_t) Sn, -1), fillp;
        for (Grp& gp : grps) {
            gp.b_at = b_used;
            for (size_t j = gp.j0; j < gp.j1; ++j) bounds[b_used++] = ents[j].r0 - gp.r0;
            bounds[b_used++] = gp.nr;
            gp.u_at = u_used;
            gp.uo_at = uo_used;
            int32_t* ut = u_tok + u_used;
            int32_t* uo = u_off + uo_used;
            int64_t nu = 0;
            for (int32_t r = 0; r < gp.nr; ++r) {
                const int32_t t = row_tok[gp.r0 + r];
                if (slot[(size_t) t] < 0) { slot[(size_t) t] = (int32_t) nu; ut[nu] = t; uo[nu] = 0; ++nu; }
                ++uo[slot[(size_t) t]];
            }
            fillp.assign((size_t) nu, 0);
            for (int64_t i = 0, acc_n = 0; i < nu; ++i) { const int32_t c = uo[i]; uo[i] = (int32_t) acc_n; fillp[(size_t) i] = (int32_t) acc_n; acc_n += c; }
            uo[nu] = gp.nr;
            for (int32_t r = 0; r < gp.nr; ++r) {
                const int32_t p = fillp[(size_t) slot[(size_t) row_tok[gp.r0 + r]]]++;
                u_rows[gp.r0 + p] = r;
                u_w[gp.r0 + p] = row_w[(size_t) (gp.r0 + r)];
            }
            for (int64_t i = 0; i < nu; ++i) slot[(size_t) ut[i]] = -1;
            gp.nu = nu;
            u_used += nu;
            uo_used += nu + 1;
        }
        // (u_rows / u_w are indexed by the group's own row range [r0, r0 + nr) of the layer)
        strata::rt::memcpy_async(lb.tab, th, (size_t) at * 4, strata::rt::CopyHostToDevice, cs);
        const int32_t* d_row_tok = lb.tab;
        const int32_t* d_bounds = lb.tab + rows;
        const int32_t* d_u_tok = lb.tab + rows + 2 * lm_entries_max(rows, G);
        const int32_t* d_u_off = d_u_tok + rows;
        const int32_t* d_u_rows = d_u_off + rows + lm_entries_max(rows, G);
        const float* d_u_w = (const float*) (d_u_rows + rows);
        ms_host_tables += ms_since(th1);
        // (the entries' last index per expert, for releasing a staged blob's ring slot)
        std::vector<size_t> last_ent, ent_u(ents.size());
        for (size_t j = 0; j < ents.size(); ++j) {
            if (j == 0 || ents[j - 1].e != ents[j].e) last_ent.push_back(j);
            else last_ent.back() = j;
            ent_u[j] = last_ent.size() - 1;
        }
        int stage_next = 0;
        auto stage_one = [&](size_t u) -> bool {
            const int32_t e = uniq[u];
            if (resident(e)) return true;
            if (m.src == nullptr) { err = "prefill (layer-major): an expert is neither resident nor in a source"; return false; }
            const int sl = stage_next;
            stage_next = (stage_next + 1) % stage_n;
            const auto tq = Clock::now();
            const bool pinned = m.src->pinned(l, e);
            const uint8_t* b = pinned ? m.src->blob_stable(l, e) : nullptr;
            if (pinned && !b) { err = "prefill (layer-major): expert source has no blob"; return false; }
            const size_t bb = expert_blob_bytes(l, e);
            m.pp_tracker.note_stg_slot(sl);
            if (m.stage_live[sl]) strata::rt::stream_wait_event(m.copy, m.used[m.used_of[sl]], 0);
            if (pinned) {
                strata::rt::memcpy_async(m.stage_dev[sl], b, bb, strata::rt::CopyHostToDevice, m.copy);
                ++stats_.experts_dma;
            } else {
                if (job_of[u] < 0) { err = "prefill (layer-major): unpinned expert has no stager job"; return false; }
                m.stager->pass(job_of[u]);   // the prefetched jobs below it the routing skipped get no DMA
                const uint8_t* hb = m.stager->wait(job_of[u]);
                if (hb == nullptr) { err = "prefill (layer-major): stager wait returned null buffer"; return false; }
                strata::rt::memcpy_async(m.stage_dev[sl], hb, bb, strata::rt::CopyHostToDevice, m.copy);
                m.stager->issued_one(job_of[u], m.copy);
            }
            strata::rt::event_record(m.copied[sl], m.copy);
            m.stage_live[sl] = true;
            stage_of[u] = sl;
            stats_.ms_experts_host += ms_since(tq);
            ++stats_.experts_streamed;
            ++lm_streamed;
            lm_bytes += (uint64_t) bb;
            return true;
        };
        const size_t mmq_gub = (fp16_l || q4s_l) ? 0 : mmq::matrix_bytes(mmq_gt, kFF2, N);
        const size_t mmq_db = (fp16_l || q4s_l) ? 0 : mmq::matrix_bytes(mmq_dt, N, kFF);
        const bool stream_ahead = stream_ahead_enabled();
        const size_t lookahead = (size_t) strata::core::lm_lookahead(need_grp, stage_n, max_grp_staged);
        const size_t max_pending = (size_t) stage_n;
        size_t staged = 0, pending = 0, u = 0;
        const uint8_t* blob_dev = nullptr;
        size_t gi = 0;
        int dq = -1;   // FP16 path: the dequant slot of the current expert
        // Q4S (.strata): FWHT-128 + FP16 hi+lo activation split once per layer over all Sn tokens
        // fused: the open group's expert pointers and the staged slots its launch gives back; the super-chunk's rows to int8 once per layer
        const uint8_t* fz_blob[MMQ_GROUP] = {};
        int fz_rel[MMQ_GROUP] = {};
        int fz_nrel = 0, fz_wait = -1;
        fused::NativeGeom fz_geom{};
        bool lm_fp4 = false;
        bool lm_fp8 = false;
        if (fz_l) {
            const auto& f = lay.fmt[(size_t) l];
            fz_geom = fused::NativeGeom{f.gu_type, f.d_type, f.gu_row, f.d_row, f.up_off, f.down_off};
            constexpr int kTypeNvfp4Lm = (int) strata::quant::Type::NVFP4;
            lm_fp4 = !f.had_gu && !f.had_d && f.gu_type == kTypeNvfp4Lm && f.d_type == kTypeNvfp4Lm && fp4_tc::wanted();
            lm_fp8 = !lm_fp4 && !f.had_gu && !f.had_d && !f.tail_off && fp8_mxf_prefill_wanted(f.gu_type, f.d_type);
            if (lm_fp4) fp4_tc::quantize_act(lb.mixed, Sn, N, lb.xa, cs);
            else if (lm_fp8) fp8_mxf_tc::quantize_act(lb.mixed, Sn, N, lb.xa, cs);
            else fused::quantize_act_native(lb.mixed, Sn, N, lb.xa, cs);
        }
        mmq::GatherGroup gg;
        int gg_slots[MMQ_GROUP];
        int gg_nslots = 0, gg_wait = -1;
        for (size_t j = 0; j < ents.size(); ++j) {
            const int32_t e = ents[j].e;
            const Grp& gp = grps[gi];
            if (j == 0 || ents[j - 1].e != e) {   // the next expert: staged ahead, waited for, its blob located
                if (j > 0) ++u;
                const size_t u1 = need_grp ? ent_u[gp.j1 - 1] + 1 : uniq.size();
                while (staged < uniq.size() &&
                       pending < max_pending &&
                       (stream_ahead || staged <= u + lookahead) &&
                       (staged < u1 || job_of[staged] < 0)) {
                    if (!stage_one(staged)) return false;
                    if (stage_of[staged] >= 0) ++pending;
                    ++staged;
                }
                if (stage_of[u] < 0) {
                    const int32_t res_slot = (m.host_res && m.cache) ? m.host_res[(size_t) l * NEr + e] : -1;
                    if (res_slot < 0) {
                        err = "prefill (layer-major): non-resident expert " + std::to_string(e) + " was not staged into device ring";
                        return false;
                    }
                    blob_dev = m.cache->device_slot(res_slot);
                    if (blob_dev == nullptr) {
                        err = "prefill (layer-major): resident expert " + std::to_string(e) + " slot returned null device pointer";
                        return false;
                    }
                    ++stats_.experts_resident;
                    ++lm_resident;
                } else {
                    if (!need_grp) {
                        pt.mark(kPfWaitCopy, cs);
                        strata::rt::stream_wait_event(cs, m.copied[stage_of[u]], 0);
                    }
                    blob_dev = m.stage_dev[stage_of[u]];
                }
            }
            const size_t q = j - gp.j0;
            if (fp16_l) {
                pt.mark(kPfDequant, cs);
                if (j == 0 || ents[j - 1].e != e) {   // the expert's FP16 matrices, once (run_impl's dequant)
                    dq = (dq + 1) % DQ;
                    if (lay.native) {
                        const auto& f = lay.fmt[(size_t) l];
                        constexpr int kNvfp4 = (int) strata::quant::Type::NVFP4;
                        strata::kernels::iq_dequant_gu_f16(f.gu_type, blob_dev, blob_dev + f.up_off, f.n_ff, f.n_embd,
                                                           m.dq_gu[dq], cs,
                                                           (f.gu_type == kNvfp4 && f.tail_off) ? (const float*) (blob_dev + f.tail_off) : nullptr);
                        strata::kernels::iq_dequant_f16(f.d_type, blob_dev + f.down_off, f.n_embd * f.n_ff, m.dq_d[dq], cs,
                                                        (f.d_type == kNvfp4 && f.tail_off) ? (const float*) (blob_dev + f.tail_off) + 2 : nullptr);
                    } else {
                        blob_dequant_f16(blob_dev, m.dq_gu[dq], m.dq_d[dq], cs);
                    }
                    if (stage_of[u] >= 0) {   // the blob is read by the dequant: its ring slot is free
                        strata::rt::event_record(m.used[stage_of[u]], cs);
                        m.used_of[stage_of[u]] = stage_of[u];
                        if (pending > 0) --pending;
                    }
                }
                // this entry's rows (group-relative offset o): FP16 inputs, gate/up, SwiGLU, down
                const int64_t o = ents[j].r0 - gp.r0, nr = ents[j].nr;
                gather_rows16(lb.mixed_h, d_row_tok + ents[j].r0, m.Xs + o * N, nr, N, cs);
                pt.mark(kPfGemmGU, cs);
                m.gemm.f16(m.Xs + o * N, m.dq_gu[dq], m.GU + o * kFF2, nr, kFF2, N);
                swiglu_interleaved(m.GU + o * kFF2, m.Hh + o * kFF, nr, cs);
                pt.mark(kPfGemmD, cs);
                m.gemm.f16(m.Hh + o * kFF, m.dq_d[dq], m.Dm + o * N, nr, N, kFF);
                if (j + 1 < gp.j1) continue;
                pt.mark(kPfCombine, cs);
                moe_scatter_add(m.Dm, d_u_tok + gp.u_at, d_u_off + gp.uo_at, d_u_rows + gp.r0,
                                d_u_w + gp.r0, gp.nu, lb.acc, cs);
                ++lm_groups;
                ++lm_groups_f16;
                ++gi;
                core::progress_beat();
                continue;
            }
            if (fz_l) {   // P4-SMALL: the group's experts where they are; its two products and SwiGLU in one launch pair at its last entry
                fz_blob[q] = blob_dev;
                if (stage_of[u] >= 0) {
                    fz_wait = stage_of[u];
                    if (j == last_ent[u]) fz_rel[fz_nrel++] = stage_of[u];
                }
                if (j + 1 < gp.j1) continue;
                if (fz_wait >= 0) {
                    pt.mark(kPfWaitCopy, cs);
                    strata::rt::stream_wait_event(cs, m.copied[fz_wait], 0);
                }
                const int ngx = (int) (gp.j1 - gp.j0);
                pt.mark(kPfGemmGU, cs);
                fused::group_bounds(d_bounds + gp.b_at, ngx, m.GU, cs);
                fused::Batch fb;
                fb.e0 = 0;
                fb.e1 = ngx;
                for (int i = 0; i < ngx; ++i) fb.blob[i] = fz_blob[i];
                fused::want_dm_f16(false);
                fp8_mxf_tc::want_dm_f16(false);
                fused::p1a_input(lb.mixed_h, m.H_bytes);
                if (lm_fp4) fp4_tc::experts(fb, fz_geom, ngx, gp.nr, m.GU, lb.xa, d_row_tok + gp.r0, m.H, m.Dm, cs);
                else if (lm_fp8) fp8_mxf_tc::experts(fb, fz_geom, ngx, gp.nr, m.GU, lb.xa, d_row_tok + gp.r0, m.H, m.Dm, cs);
                else fused::experts_native(fb, fz_geom, ngx, gp.nr, m.GU, lb.xa, d_row_tok + gp.r0, m.H, m.Dm, cs);
                fused::p1a_input(nullptr, 0);
                if (fz_nrel > 0) {   // the group's staged blobs are read: one event releases their slots
                    const int rel = fz_rel[fz_nrel - 1];
                    strata::rt::event_record(m.used[rel], cs);
                    for (int i = 0; i < fz_nrel; ++i) m.used_of[fz_rel[i]] = rel;
                    if (pending >= (size_t) fz_nrel) pending -= (size_t) fz_nrel;
                }
                fz_nrel = 0;
                fz_wait = -1;
                pt.mark(kPfCombine, cs);
                moe_scatter_add(m.Dm, d_u_tok + gp.u_at, d_u_off + gp.uo_at, d_u_rows + gp.r0, d_u_w + gp.r0, gp.nu, lb.acc, cs);
                ++lm_groups;
                ++lm_groups_fz;
                ++gi;
                core::progress_beat();
                continue;
            }
            if (group_lm) {
                gg.blob[q] = blob_dev;
                gg.n = (int) q + 1;
                if (stage_of[u] >= 0) {
                    gg_wait = stage_of[u];
                    if (j == last_ent[u]) {
                        gg_slots[gg_nslots++] = stage_of[u];
                    }
                }
                if (j + 1 < gp.j1) continue;
                const auto& f = lay.fmt[(size_t) l];
                if (gg_wait >= 0) {
                    pt.mark(kPfWaitCopy, cs);
                    strata::rt::stream_wait_event(cs, m.copied[gg_wait], 0);
                }
                pt.mark(kPfDequant, cs);
                if (!mmq::gather_native_group(gg, f.up_off, mmq_gub / 2, f.down_off, mmq_db, m.grp_gu, mmq_gub,
                                              m.grp_d, mmq_db, cs, 0, nullptr, MMQ_TAIL)) {
                    for (int i = gg.first; i < gg.n; ++i) {
                        const uint8_t* b = gg.blob[i];
                        mmq::gather_native(b, b + f.up_off, mmq_gub / 2, b + f.down_off, mmq_db,
                                           m.grp_gu + (size_t) i * mmq_gub, m.grp_d + (size_t) i * mmq_db, cs,
                                           nullptr, nullptr, i + 1 == gg.n ? MMQ_TAIL : 0);
                    }
                }
                if (gg_nslots > 0) {
                    const int rel = gg_slots[gg_nslots - 1];
                    strata::rt::event_record(m.used[rel], cs);
                    for (int i = 0; i < gg_nslots; ++i) m.used_of[gg_slots[i]] = rel;
                    pending -= (size_t) gg_nslots;
                }
                gg = mmq::GatherGroup{};
                gg_nslots = 0;
                gg_wait = -1;
            } else {
                pt.mark(kPfDequant, cs);
                if (lay.native) {
                    const auto& f = lay.fmt[(size_t) l];
                    mmq::gather_native(blob_dev, blob_dev + f.up_off, mmq_gub / 2, blob_dev + f.down_off, mmq_db,
                                       m.grp_gu + q * mmq_gub, m.grp_d + q * mmq_db, cs);
                } else {
                    mmq::gather_strata_q2(blob_dev, m.grp_gu + q * mmq_gub, m.grp_d + q * mmq_db, cs);
                }
                if (j == last_ent[u] && stage_of[u] >= 0) {   // the blob is read: its ring slot is free
                    strata::rt::event_record(m.used[stage_of[u]], cs);
                    m.used_of[stage_of[u]] = stage_of[u];
                    --pending;
                }
                if (j + 1 < gp.j1) continue;
                strata::rt::memset_async(m.grp_gu + (size_t) (gp.j1 - gp.j0) * mmq_gub, 0, MMQ_TAIL, cs);
                strata::rt::memset_async(m.grp_d + (size_t) (gp.j1 - gp.j0) * mmq_db, 0, MMQ_TAIL, cs);
            }
            // ---- the group's products over all of its rows of the super-chunk, then the rows added per token
            const int ngx = (int) (gp.j1 - gp.j0);
            pt.mark(kPfGemmGU, cs);
            mmq::quantize(lb.mixed, d_row_tok + gp.r0, m.Xq, mmq_gt, N, N, gp.nr, cs);
            mmq::Product gu;
            gu.w = m.grp_gu; gu.type = mmq_gt; gu.w_rows = kFF2; gu.w_cols = N; gu.expert_bytes = mmq_gub;
            gu.n = ngx; gu.xq = m.Xq; gu.bounds = d_bounds + gp.b_at; gu.ids = m.ids_identity;
            gu.total_rows = gp.nr; gu.max_rows = gp.maxr; gu.dst = m.GU; gu.ld_dst = kFF2;
            m.mmq_ctx->run(gu, cs);
            mmq::swiglu(m.GU, m.H, gp.nr, kFF, !lay.native, cs);
            pt.mark(kPfGemmD, cs);
            mmq::quantize(m.H, nullptr, m.Hq, mmq_dt, kFF, kFF, gp.nr, cs);
            mmq::Product dn;
            dn.w = m.grp_d; dn.type = mmq_dt; dn.w_rows = N; dn.w_cols = kFF; dn.expert_bytes = mmq_db;
            dn.n = ngx; dn.xq = m.Hq; dn.bounds = d_bounds + gp.b_at; dn.ids = m.ids_identity;
            dn.total_rows = gp.nr; dn.max_rows = gp.maxr; dn.dst = m.Dm; dn.ld_dst = N;
            m.mmq_ctx->run(dn, cs);
            pt.mark(kPfCombine, cs);
            moe_scatter_add(m.Dm, d_u_tok + gp.u_at, d_u_off + gp.uo_at, d_u_rows + gp.r0,
                                             d_u_w + gp.r0, gp.nu, lb.acc, cs);
            ++lm_groups;
            ++gi;
            core::progress_beat();
        }
        ms_experts += ms_since(th0);
        return true;
    };

    // DFlash2 prompt taps (DF-08): one prompt, one stage (lm_prepare declined the rest).  A layer's completed output is the rows after the
    // hyper-connection write of its FFN half, which this walk does when the NEXT layer starts (or in the final pass for the last one);
    // each sub-chunk's tapped rows (positions >= tap_first_) go to their place in the staging, and the super-chunk's rows are handed to
    // on_taps, in position order, once all its layers are done
    std::vector<int> tap_slot;
    const auto tap_style = tap_block_ ? core::tap_plan::Style::BlockInput : core::tap_plan::Style::Output;
    const std::vector<int> tap_lm = core::tap_plan::stage_layers(tap_layers_, tap_style, (int) LB, (int) LE, (int) L);
    const bool tap_on = !tap_lm.empty() && on_taps && segs.size() == 1 && LB == 0 && LE == L && tap_cap_ > 0;
    if (tap_on) {
        if (tap_dev_ == nullptr &&
            strata::rt::malloc((void**) &tap_dev_, (size_t) tap_cap_ * tap_lm.size() * (size_t) g.n_embd * 4) != strata::rt::Ok) {
            (void) strata::rt::last_error();
            tap_dev_ = nullptr;
            err = "prefill: the DFlash2 tap staging does not fit in VRAM";
            return false;
        }
        tap_slot.assign((size_t) g.n_layers, -1);
        for (size_t i = 0; i < tap_lm.size(); ++i) tap_slot[(size_t) tap_lm[i]] = (int) i;
    } else if (!tap_layers_.empty()) {
        err = "prefill (layer-major): the DFlash2 taps are not supported for this read";
        return false;
    }
    for (size_t sci = 0; sci < supers.size(); ++sci) {
        const std::vector<LmSub>& subs = supers[sci];
        int64_t Sn = 0;
        for (const LmSub& sb : subs) Sn = std::max(Sn, sb.t0 + sb.T);
        // the super-chunk's tapped rows: those at positions >= tap_first_ (the super-chunk's row r is position segs[0].pos0 + subs[0].c0 + r)
        const int64_t super_pos = segs[0].pos0 + subs[0].c0;
        const int64_t tap_s0 = tap_on ? std::min<int64_t>(Sn, std::max<int64_t>(0, tap_first_ - super_pos)) : Sn;   // first tapped row
        const int64_t tap_super_rows = Sn - tap_s0;
        if (tap_on && tap_super_rows > tap_cap_) { err = "prefill: the DFlash2 tap staging is smaller than the super-chunk's tapped rows"; return false; }
        const int64_t nc = (int64_t) subs.size();
        int64_t last_seg0 = -1;
        for (int64_t c = 0; c < nc; ++c) if (subs[(size_t) c].seg == 0) last_seg0 = c;
        ++lm_supers;
        lm_mid_ = true;
        for (int64_t l = LB; l <= LE; ++l) {
            const auto ta = Clock::now();
            if (l < LE && !lm_prefetch(l)) return false;
            // host mode: sub-chunk c's rows go up on the copy stream into buffer c % 2 (issued one sub-chunk ahead)
            auto r_buf = [&](int64_t c) { return (c & 1) ? lb.R2 : R_chunk; };
            auto issue_up = [&](int64_t c) {
                const int64_t TT = subs[(size_t) c].T;
                strata::rt::memcpy_async(r_buf(c), lb.R_host + (size_t) subs[(size_t) c].t0 * D, (size_t) TT * D * 4, strata::rt::CopyHostToDevice,
                                m.copy);
                strata::rt::event_record(lb.ev_in[c & 1], m.copy);
            };
            if (!lb.r_dev && l > 0) issue_up(0);
            int64_t qsa_index = 0, gdn_index = 0;
            for (int64_t i = 0; i < std::min(l, L); ++i) (m.topology.is_qsa(i) ? qsa_index : gdn_index) += 1;
            const int64_t qsa_index0 = qsa_index, gdn_index0 = gdn_index;
            for (int64_t c = 0; c < nc; ++c) {
                if (should_stop && should_stop()) { err = "cancelled"; return false; }
                core::progress_beat();
                const LmSub& sub = subs[(size_t) c];
                const Seg& sgm = segs[(size_t) sub.seg];
                const int64_t* const tokens = sgm.tokens;
                ssp = ss_of((size_t) sub.seg);
                core::progress_at("reading the prompt (layer-major): layer", l, sgm.pos0 + sub.c0);
                qsa_index = qsa_index0;
                gdn_index = gdn_index0;
                const int64_t c0 = sub.c0;                 // in this prompt's tokens
                const int64_t T = sub.T, p0 = sgm.pos0 + c0;
                const int64_t t0 = sub.t0;                 // in the super-chunk
                const int64_t gi = flat_base[sci] + c;     // in the whole run
                m.R = lb.r_dev ? lb.R + t0 * D : r_buf(c);
                if (!lb.r_dev) {
                    if (l > 0) {
                        if (c + 1 < nc) issue_up(c + 1);
                        strata::rt::stream_wait_event(cs, lb.ev_in[c & 1], 0);
                    } else {
                        strata::rt::stream_wait_event(cs, lb.ev_out[c & 1], 0);   // its last download (sub-chunk c - 2) is done
                    }
                }
                m.mixed = lb.mixed + t0 * N;
                m.mixed_h = lb.mixed_h + t0 * N;   // the FFN half's FP16 rows stay for the layer's FP16 expert pass
                m.inj = lb.inj + t0 * HC;
                float* const acc = lb.acc + t0 * N;
                if (l == 0) {
                    // ---- embeddings, broadcast to the four streams (run_impl's C-4 batched gather, else per token)
                    pt.mark(kPfStart, cs);
                    bool batched = m.tok_dev != nullptr;
                    const core::NativeEmbed* nemb = core::native_embed();
                    const core::WeightRef* wemb = nemb ? nullptr : m.wt->find("token_embd.weight");
                    if (batched && nemb == nullptr &&
                        (wemb == nullptr || wemb->codebook_iq4nl || wemb->ne0 != g.n_embd || wemb->group_elems <= 0 ||
                         (wemb->code_bits != 2 && wemb->code_bits != 4 && wemb->code_bits != 8)))
                        batched = false;
                    for (int64_t t = 0; batched && t < T; ++t) {
                        const int64_t tok = tokens[c0 + t];
                        if (tok < 0 || (wemb && tok >= wemb->ne1)) batched = false;
                        else m.tok_host[(size_t) t] = (int32_t) tok;
                    }
                    if (batched) {
                        if (!m.tok_up.upload(m.tok_dev, m.tok_host.data(), (size_t) T, cs)) {
                            err = "prefill: the token id upload failed";
                            return false;
                        }
                        if (nemb) {
                            nemb->gather_dev(m.tok_dev, T, m.emb, cs);
                        } else {
                            const auto* codes = (const uint8_t*) wemb->data;
                            const auto* scales = (const float*) (codes + wemb->codes_bytes);
                            const auto* offsets = wemb->has_offset ? (const float*) (codes + wemb->codes_bytes + wemb->scales_bytes)
                                                                   : nullptr;
                            strata::kernels::embedding_gather_dev(codes, scales, offsets, m.tok_dev, (int) T, wemb->ne0,
                                                                  wemb->code_bits, wemb->code_bias, wemb->group_elems,
                                                                  (uint64_t) (wemb->ne0 / (8 / wemb->code_bits)),
                                                                  (uint64_t) (wemb->ne0 / wemb->group_elems), m.emb, cs);
                        }
                    }
                    for (int64_t t = 0; !batched && t < T; ++t)
                        if (!core::embed_row(*m.wt, g, tokens[c0 + t], m.emb + t * N, cs, err)) return false;
                    gr_broadcast(m.emb, m.R, T, cs);
                    if (ple_on && !ple_next.valid())
                        ple_next = std::async(std::launch::async, [&ple_gather, &ple_next_err, gi, b = ple_buf] {
                            strata::aux_cpus::pin_current_thread();
                            return ple_gather(gi, b, ple_next_err);
                        });
                    {
                        std::array<int32_t, 2>& pvv = prevs[(size_t) sub.seg];
                        for (int64_t t = 0; t < T; ++t) { pvv[0] = pvv[1]; pvv[1] = (int32_t) tokens[c0 + t]; }
                    }
                } else if (l > LB) {   // (a later stage's first layer: the stage before wrote layer LB - 1)
                    // the previous layer's experts: the hyper-connection write of its FFN half
                    gr_write(m.R, acc, m.inj, HC, T, cs);
                    if (strata::kernels::cvec().covers(l - 1))
                        strata::kernels::cvec_apply(m.R, l - 1, T, D, nullptr, 0, nullptr, 0, false, cs);
                    if (tap_on && !tap_block_ && tap_slot[(size_t) (l - 1)] >= 0) {   // layer l - 1 is complete: its tapped rows of this sub-chunk, mean of the streams
                        const int64_t lo = std::min<int64_t>(T, std::max<int64_t>(0, tap_s0 - t0));
                        if (lo < T)
                            strata::kernels::df2_tap_rows(m.R + lo * D,
                                                          tap_dev_ + (size_t) (t0 + lo - tap_s0) * tap_lm.size() * (size_t) N + (size_t) tap_slot[(size_t) (l - 1)] * (size_t) N,
                                                          (int64_t) tap_lm.size() * N, N, (int) HC, (int) (T - lo), cs);
                    }
                }
                if (l == LE && next_ != nullptr) {
                    // ---- a layer split: this sub-chunk's rows into the next stage's R_host (on the copy stream, as
                    // the per-layer download) once the next stage has finished the previous super-chunk
                    stats_.tokens += T;
                    ++stats_.chunks;
                    if (c == 0 && next_run_.valid() && !next_run_.get()) { err = next_err_; return false; }
                    strata::rt::event_record(lb.ev_done[c & 1], cs);
                    strata::rt::stream_wait_event(m.copy, lb.ev_done[c & 1], 0);
                    if (strata::rt::memcpy_async(next_->impl_->lm.R_host + (size_t) t0 * D, m.R, (size_t) T * D * 4,
                                        strata::rt::CopyDeviceToHost, m.copy) != strata::rt::Ok) {
                        err = "prefill (layer-major): the layer split's hand-off failed";
                        return false;
                    }
                    strata::rt::event_record(lb.ev_out[c & 1], m.copy);
                    continue;
                }
                if (l == LE) {
                    // ---- the final rows of this sub-chunk: reported in order, as run_impl's chunks are
                    stats_.tokens += T;
                    ++stats_.chunks;
                    if (const char* dump = std::getenv("STRATA_PREFILL_DUMP_R")) {   // debug: run_impl's dump format
                        strata::rt::stream_sync(cs);
                        if (std::FILE* f = std::fopen(dump, c0 == 0 ? "wb" : "ab")) {
                            std::vector<float> row((size_t) D);
                            for (int64_t t = (64 - p0 % 64) % 64; t < T; t += 64) {
                                strata::rt::memcpy(row.data(), m.R + t * D, (size_t) D * 4, strata::rt::CopyDeviceToHost);
                                const int64_t pos = p0 + t;
                                std::fwrite(&pos, sizeof pos, 1, f);
                                std::fwrite(row.data(), 4, row.size(), f);
                            }
                            std::fclose(f);
                        }
                    }
                    if (on_chunk || on_stage_chunk) {
                        if (strata::rt::stream_sync(cs) != strata::rt::Ok) {
                            err = std::string("prefill: ") + strata::rt::error_string(strata::rt::last_error());
                            return false;
                        }
                        lm_mid_ = c != last_seg0 && last_seg0 >= 0;
                        if (sub.seg == 0) {   // (the reports are the first prompt's; the others only fill their sessions)
                            if (on_stage_chunk && !lm_mid_ && !on_stage_chunk(p0 + T, err)) return false;
                            if (on_chunk && !on_chunk(m.R, T, p0, err)) return false;
                        }
                    }
                    continue;
                }
                const core::LayerView v(*m.wt, l);
                if (l == 1 && ple_on && !ple_land(gi, T)) return false;
                // ---- the PLE block at layer 1 (run_impl's, batched or token by token)
                if (l == 1 && ple_on && ple_batch) {
                    pt.mark(kPfPle, cs);
                    const auto tp = Clock::now();
                    const strata::kernels::PleWeights& pw = m.ss->ple.w;
                    constexpr int64_t HD = strata::kernels::NG_HC_DIM;
                    const uint64_t per_token = (uint64_t) (3 * HD + N + 4) * 4 + (uint64_t) N * (bf16x2(m.f16_io) ? 4 : 2) + 4096;
                    const int64_t ple_cap = ple_batch_cap();
                    if (ple_cap > 0) ple_batch_cap_log_once(ple_cap);
                    const int64_t SB = ple_batch_size(T, m.region_bytes, per_token, ple_cap);
                    if (SB <= 0) { err = "prefill PLE: scratch region too small for one token"; return false; }
                    {
                        strata::per_layer_embedding::PlePrefillBatchArgs pa{&m.gemm, m.region, &pw, m.ple_emb, m.R,
                                                                ssp->ple_hist, T, SB, bf16x2(m.f16_io), N, D,
                                                                cs, &err, "prefill PLE"};
                        if (strata::module::invoke("per_layer_embedding", "prefill_batch", &pa) !=
                            strata::module::kOk)
                            return false;
                    }
                    stats_.ms_ple += ms_since(tp);
                } else if (l == 1 && ple_on) {
                    pt.mark(kPfPle, cs);
                    const auto tp = Clock::now();
                    for (int64_t t = 0; t < T; ++t) {
                        strata::kernels::PleOut po;
                        po.normalized = m.ple_norm;
                        po.result = m.R + t * D;
                        try {
                            strata::kernels::ple_block(m.ple_emb + t * N, m.R + t * D, ssp->ple_hist, m.ss->ple.w, po,
                                                       m.ss->ple.scratch, cs);
                        } catch (const std::exception& e) { err = std::string("prefill PLE: ") + e.what(); return false; }
                        strata::kernels::ple_history_advance(ssp->ple_hist, m.ple_norm, cs);
                    }
                    stats_.ms_ple += ms_since(tp);
                }
                if (m.topology.is_qsa(l)) {   // the QSA step records of this sub-chunk's positions
                    for (int64_t t = 0; t < T; ++t)
                        strata::kernels::qsa_step_fill(m.steps_host.data() + t * strata::kernels::kStepCount, p0 + t, s);
                    // the host table is rewritten by the next QSA sub-chunk: its upload has read it by then (#1996: from a
                    // pinned slot)
                    if (m.up_ring.h2d(m.steps_dev, m.steps_host.data(), (size_t) T * strata::kernels::kStepCount * 4, cs) !=
                        strata::rt::Ok) {
                        err = "prefill: the QSA step records' upload failed";
                        return false;
                    }
                }
                bool normed = false;
                for (int half = 0; half < 2; ++half) {
                    // ---- the hyper-connection read of this half (run_impl's)
                    const char* pre = half == 0 ? "hc_attn_" : "hc_ffn_";
                    const std::string sn = std::string(pre) + "norm.weight", sd = std::string(pre) + "down.weight",
                                      su = std::string(pre) + "up.weight", si = std::string(pre) + "inject.weight";
                    const core::WeightRef *wn = need(v, sn.c_str(), err), *wd = need(v, sd.c_str(), err),
                                          *wu = need(v, su.c_str(), err), *wi = need(v, si.c_str(), err);
                    if (!wn || !wd || !wu || !wi) return false;
                    // STRATA_HC_Q8 without a bf16 copy (0.2.2's run_impl): this path's GEMMs read bf16, so the matrices
                    // are dequantized per half
                    core::WeightRef wd_q8, wu_q8;
                    if (!wd->data && wd->hc_q8 && !wu->data && wu->hc_q8) {
                        wd_q8 = *wd; wu_q8 = *wu;
                        wd_q8.data = core::NativeDense::hc_bf16_view(*wd, cs, 0, 0);
                        wu_q8.data = core::NativeDense::hc_bf16_view(*wu, cs, 1, 0);
                        if (!wd_q8.data || !wu_q8.data) { err = "prefill: the Q8_0 hyper-connection projections could not be dequantized"; return false; }
                        wd = &wd_q8; wu = &wu_q8;
                    }
                    // the stream is not optional: under STRATA_HC_REQ8 bf16_proj expands the int8 codes into one static
                    // scratch per call site, on the stream it is given.  Omitted, the GEMMs below read it out of order.
                    pt.mark(kPfHc, cs);
                    if (gr_unfused()) gr_norm(m.R, (const float*) wn->data, EPS, m.xn, m.xn16, T, cs, m.xn16_lo);
                    else if (!normed) gr_norm_rs(m.R, (const float*) wn->data, EPS, m.grs, m.xn16, T, cs, m.xn16_lo);
                    normed = false;
                    if (!bf16_proj(m.gemm, wd, m.xn16, m.lo, T, sd, err, 0, m.xn16_lo, 0, cs)) return false;
                    gr_silu(m.lo, m.lo16, T, cs, m.lo16_lo);
                    if (!bf16_proj(m.gemm, wu, m.lo16, m.gated, T, su, err, 0, m.lo16_lo, 0, cs)) return false;
                    if (!bf16_proj(m.gemm, wi, m.xn16, m.inj, T, si, err, 0, m.xn16_lo, 0, cs)) return false;
                    if (gr_unfused()) gr_mix(m.xn, m.gated, m.mixed, m.mixed_bf, T, cs, m.mixed_h, m.mixed_bf_lo);
                    else gr_mix_r(m.R, m.grs, (const float*) wn->data, m.gated, m.mixed, m.mixed_bf, T, cs, m.mixed_h,
                                  m.mixed_bf_lo);
                    if (wd_q8.data) {   // the HC GEMMs that read the scratch are enqueued: the next user waits for them
                        core::NativeDense::hc_bf16_release(cs, 0, 0);
                        core::NativeDense::hc_bf16_release(cs, 1, 0);
                    }
                    if (tap_on && tap_block_ && half == 0 && tap_slot[(size_t) l] >= 0) {
                        const int64_t lo = std::min<int64_t>(T, std::max<int64_t>(0, tap_s0 - t0));
                        if (lo < T)
                            strata::kernels::df2_tap_rows(m.mixed + lo * N,
                                                          tap_dev_ + (size_t) (t0 + lo - tap_s0) * tap_lm.size() * (size_t) N + (size_t) tap_slot[(size_t) l] * (size_t) N,
                                                          (int64_t) tap_lm.size() * N, N, 1, (int) (T - lo), cs);
                    }
                    if (half == 0 && !m.topology.is_qsa(l)) {
                        // ======================= GDN (run_impl's) =======================
                        pt.mark(kPfGdn, cs);
                        ssp->flush_gdn_deferred_layer(gdn_index, cs);
                        float* state = ssp->gdn_state + (size_t) (gdn_index - ssp->gdn_ord0) * gdn_floats;
                        float* conv = state + strata::model::state_schema_from_geometry(g).recurrent_floats;
                        GdnMixerArgs ga{m.gemm, g, v};
                        ga.mixed_h = m.mixed_h;
                        ga.mixed_bf = m.mixed_bf;
                        ga.mixed_bf_lo = m.mixed_bf_lo;
                        ga.qkv = m.qkv; ga.z = m.z; ga.ab = m.ab; ga.gate = m.gate; ga.beta = m.beta;
                        ga.hbuf = m.hbuf; ga.y = m.y; ga.y_h = m.y_h; ga.bo = m.bo;
                        ga.state = state; ga.conv = conv; ga.n = T;
                        ga.ld_y = 0;
                        ga.allow_fused = true;
                        ga.proj_x_bf16 = true;
                        ga.stream = cs;
                        GdnTimingCtx timing{&pt, cs};
                        ga.timing.ctx = &timing;
                        ga.timing.mark_fn = &gdn_timing_mark;
                        ga.err = &err;
                        if (strata::module::invoke("gated_deltanet", "prefill_mixer", &ga) != strata::module::kOk) return false;
                        ++gdn_index;
                    } else if (half == 0) {
                        // ======================= QSA (run_impl's, without its debug dumps) =======================
                        const core::QsaState& st = ssp->qsa_states[qsa_index];
                        QsaMixerArgs qa{m.gemm, g, v, st, s};
                        qa.mixed_h = m.mixed_h; qa.mixed_bf = m.mixed_bf; qa.mixed_bf_lo = m.mixed_bf_lo;
                        qa.Kc = m.Kc; qa.Vc = m.Vc; qa.Qf = m.Qf; qa.q_idx = m.q_idx; qa.idx_raw = m.idx_raw;
                        qa.q = m.q; qa.attn = m.attn; qa.attn_h = m.attn_h; qa.attn_scratch = m.attn_scratch;
                        qa.bo = m.bo; qa.sel_scores = m.sel_scores; qa.sel_ids = m.sel_ids;
                        qa.steps_dev = m.steps_dev; qa.steps_host = m.steps_host.data();
                        qa.stage = &m.stage; qa.ident_table = m.ident_table;
                        qa.n = T; qa.p0 = p0; qa.ld_a = 0;
                        qa.max_cells = st.max_cells; qa.sel_batch = m.sel_batch; qa.max_blocks = m.max_blocks;
                        qa.attn_batch = m.attn_batch; qa.cap = m.cap; qa.max_rows = m.T;
                        qa.selector_op = m.selector_op;
                        qa.allow_shared_index = true;
                        qa.unstage_hybrid = false;
                        qa.mirror_exclude_dma = false;
                        qa.proj_x_bf16 = true;
                        qa.q_idx_after_rot = true;
                        qa.per_token_idx = per_token_idx;
                        qa.old_sel = old_sel;
                        qa.old_attn = old_attn;
                        qa.kv_host_dma = kv_host_dma;
                        qa.allow_o_bf16 = true;
                        qa.stream = cs;
                        QsaTimingCtx timing{&pt, cs};
                        qa.timing.ctx = &timing;
                        qa.timing.mark_fn = &qsa_timing_mark;
                        qa.err = &err;
                        if (strata::module::invoke("sparse_attention", "prefill_mixer", &qa) != strata::module::kOk) return false;
                        ++qsa_index;
                    } else {
                        // ======================= the FFN half: router + shared expert now, the experts later =========
                        pt.mark(kPfRouter, cs);
                        MoeRouterArgs ra{m.gemm, v};
                        ra.mixed_bf = m.mixed_bf; ra.mixed_bf_lo = m.mixed_bf_lo; ra.logits = m.logits;
                        ra.ids = lb.ids + t0 * K; ra.weights = lb.w + t0 * K;
                        ra.T = T; ra.n_expert = m.g->n_expert; ra.stream = cs; ra.err = &err;
                        if (strata::module::invoke("mixture_of_experts", "router_prefill", &ra) != strata::module::kOk) return false;
                        SharedExpertArgs sa{m.gemm, v};
                        sa.mixed_h = m.mixed_h; sa.mixed_bf = m.mixed_bf; sa.gate = m.sgate; sa.up = m.sup;
                        sa.h16 = m.sh_h; sa.shared = m.shared; sa.T = T;
                        sa.proj_x_bf16 = true; sa.allow_h16_bf16 = true; sa.stream = cs; sa.err = &err;
                        if (strata::module::invoke("shared_expert", "prefill", &sa) != strata::module::kOk) return false;
                        SharedExpertGateArgs sga{m.gemm, v};
                        sga.mixed_bf = m.mixed_bf; sga.mixed_bf_lo = m.mixed_bf_lo; sga.sg = m.sg; sga.temp = m.logits;
                        sga.T = T; sga.where = "prefill: shared gate"; sga.stream = cs; sga.err = &err;
                        if (strata::module::invoke("shared_expert", "gate_prefill", &sga) != strata::module::kOk) return false;
                        MoeSharedInitArgs sia;
                        sia.shared = m.shared; sia.shared_gate = m.sg; sia.acc = acc; sia.T = T; sia.stream = cs;
                        (void) strata::module::invoke("mixture_of_experts", "shared_init_batch", &sia);
                        break;   // the FFN half's write waits for the experts (the next layer, or the final pass)
                    }
                    // ---- the attention half's write, fused with the FFN half's norm (run_impl's F-2)
                    const core::WeightRef* wnn = nullptr;
                    if (!gr_unfused()) {
                        wnn = need(v, "hc_ffn_norm.weight", err);
                        if (!wnn) return false;
                    }
                    if (wnn) {
                        gr_write_norm_rs(m.R, m.bo, m.inj, HC, (const float*) wnn->data, EPS, m.grs, m.xn16, T, cs,
                                         m.xn16_lo);
                        normed = true;
                    } else {
                        gr_write(m.R, m.bo, m.inj, HC, T, cs);
                    }
                }
                if (!lb.r_dev) {   // down on the copy stream once this sub-chunk's work is done
                    strata::rt::event_record(lb.ev_done[c & 1], cs);
                    strata::rt::stream_wait_event(m.copy, lb.ev_done[c & 1], 0);
                    if (strata::rt::memcpy_async(lb.R_host + (size_t) t0 * D, m.R, (size_t) T * D * 4, strata::rt::CopyDeviceToHost,
                                        m.copy) != strata::rt::Ok) {
                        err = "prefill (layer-major): the residual rows' download failed";
                        return false;
                    }
                    strata::rt::event_record(lb.ev_out[c & 1], m.copy);
                }
            }
            ms_attn += ms_since(ta);
            if (l == LE) break;
            if (!lm_experts(l, Sn)) return false;
        }
        if (tap_on && tap_super_rows > 0) {   // every layer of the super-chunk is done: its tapped rows, in position order (DF-08)
            if (strata::rt::stream_sync(cs) != strata::rt::Ok) { err = std::string("prefill: ") + strata::rt::error_string(strata::rt::last_error()); return false; }
            if (!on_taps(tap_dev_, tap_super_rows, super_pos + tap_s0, err)) return false;
        }
        if (next_ != nullptr) {   // the super-chunk's rows are in the next stage's R_host: it reads them on a thread
            if (strata::rt::stream_sync(cs) != strata::rt::Ok || strata::rt::stream_sync(m.copy) != strata::rt::Ok) {
                err = std::string("prefill (layer-major): the layer split's hand-off: ") +
                      strata::rt::error_string(strata::rt::last_error());
                return false;
            }
            if (on_stage_chunk && last_seg0 >= 0 &&
                !on_stage_chunk(segs[0].pos0 + subs[(size_t) last_seg0].c0 + subs[(size_t) last_seg0].T, err))
                return false;
            next_err_.clear();
            next_run_ = std::async(std::launch::async, [this, segs_c = std::make_shared<std::vector<Seg>>(segs), depth,
                                                        sp_super = std::make_shared<std::vector<LmSub>>(supers[sci])] {
                strata::aux_cpus::pin_current_thread();
                return next_->lm_run(*segs_c, depth + 1, sp_super.get(), next_err_);
            });
        }
    }
    lm_mid_ = false;
    for (size_t i = 0; i < segs.size(); ++i) {
        ss_of(i)->ple_prev[0] = prevs[i][0];
        ss_of(i)->ple_prev[1] = prevs[i][1];
    }
    if (ple_next.valid()) ple_next.wait();
    if (strata::rt::stream_sync(cs) != strata::rt::Ok) {
        err = std::string("prefill: ") + strata::rt::error_string(strata::rt::last_error());
        return false;
    }
    if (const strata::rt::Error cst = strata::rt::stream_sync(m.copy); cst != strata::rt::Ok) {
        err = std::string("prefill: expert copy stream: ") + strata::rt::error_string(cst);
        return false;
    }
    stats_.ms_total += ms_since(t_start);
    std::fprintf(stderr, "strata prefill: layer-major (layers %lld..%lld): %lld tokens in %lld super-chunk(s) of up to %lld (R in %s, %lld MiB VRAM free before), "
                         "%lld expert blobs streamed (%.1f MB), %lld resident, %lld expert groups (%lld on the FP16 path, %lld fused); %.0f ms (host: "
                         "enqueueing the attention halves %.0f, the experts %.0f: waiting for the attention halves "
                         "%.0f, the routing tables %.0f)\n",
                 (long long) LB, (long long) LE, (long long) n, (long long) lm_supers, (long long) S,
                 lb.r_dev ? "VRAM" : "pinned RAM", (long long) lb.free_mib,
                 (long long) lm_streamed, (double) lm_bytes / 1e6, (long long) lm_resident, (long long) lm_groups,
                 (long long) lm_groups_f16, (long long) lm_groups_fz, ms_since(t_start), ms_attn, ms_experts, ms_wait_a, ms_host_tables);
    if (pt.on) {
        pt.fold();
        double total = 0.0;
        for (double x : pt.ms) total += x;
        std::string line;
        char b[96];
        for (int i = 0; i < kPfCount; ++i) {
            if (pt.ms[i] <= 0.0) continue;
            std::snprintf(b, sizeof b, " %s %.0f (%.1f%%)", kPfNames[i], pt.ms[i], total > 0 ? 100.0 * pt.ms[i] / total : 0.0);
            line += b;
        }
        std::fprintf(stderr, "strata prefill timing (layer-major): %lld tokens, GPU timeline %.0f ms:%s\n",
                     (long long) n, total, line.c_str());
    }
    return true;
}


}  // namespace strata::prefill
