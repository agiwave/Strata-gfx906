// src/core/verify_pipeline.cpp - Verifier 的流水线窗口（从 verify.cpp 拆出）。
#include "verify_internal.hpp"

namespace strata::core {

// ================================ PIPELINED WINDOWS (see verify.hpp) ================================
//
// The window is run()'s, step for step: the same graph, the same staging, the same per-layer service (the PLE rows
// gathered while layer 0 is served, the zero-doorbell graph's one flag), the same commit graph.  Only the waits are
// split up: the host polls instead of spinning, so it can serve the other stage's window in between.

namespace {
double now_ms() { return std::chrono::duration<double, std::milli>(Clock::now().time_since_epoch()).count(); }
}  // namespace

void Verifier::diag_pipelined(std::FILE* f, const char* name) const {
    auto rd = [](const uint32_t* p) { return p ? *(const volatile uint32_t*) p : 0u; };
    auto ev = [](strata::rt::Event e) {
        if (e == nullptr) return "none";
        const strata::rt::Error q = strata::rt::event_query(e);
        return q == strata::rt::Ok ? "done" : q == strata::rt::ErrorNotReady ? "PENDING" : "error";
    };
    std::fprintf(f, "  %s: %s T=%d pos %lld served %lld/%lld; GPU rang %u, flags served %u A %u B %u; window event %s, "
                    "commit event %s (commit launched %d)\n", name, fl_active_ ? "IN FLIGHT" : "idle", last_t_,
                 (long long) last_pos0_, (long long) fl_k_, (long long) fl_total_, rd(h_seq_), rd(h_flag_), rd(h_flagA_),
                 rd(h_flagB_), ev(ev_done_), ev(ev_commit_), (int) commit_live_);
}

bool Verifier::capture_all(std::string& err) {
    const OnDevice on_device(device_);
    if (g_ == nullptr) { err = "verify: capture_all before init"; return false; }
    if (remote_opt_ != nullptr) { err = "verify: pipelined windows do not serve --remote-expert-opt"; return false; }
    if (released_.load()) { err = "verify: an earlier window never finished on the GPU (#267); restart the engine"; return false; }
    struct NoEvict {   // every size is wanted at once here: a capture must not free another size's graph
        bool& f;
        explicit NoEvict(bool& flag) : f(flag) { f = true; }
        ~NoEvict() { f = false; }
    } no_evict(no_window_eviction_);
    refresh_ar();
    // STRATA_SELECT_LONG: both select variants (see select_long_at): pl_launch takes the one its window's context
    // needs, and nothing can be captured once pipelined windows are in flight.  Without it only [0]
    for (int sl = 0; sl < (select_long_on() ? 2 : 1); ++sl) {
        sel_long_ = sl;
        for (int T = 1; T <= max_t_; ++T)
            if (!capture(T, err)) return false;
    }
    // A stage that starts with every expert in VRAM captured only the zero-doorbell graphs above.  A prompt loan, a
    // shrink or a swap can take some of its experts out of VRAM while pipelined windows run (a prompt read beside them,
    // STRATA_PIPED_CONCURRENT), and those windows then need the doorbell graph, as run() takes (exec_nr_).  Nothing can
    // be captured once pipelined windows are in flight, so the doorbell variants are captured here too.
    if (all_resident_) {
        const bool off0 = ar_off_;
        ar_off_ = true;
        for (int sl = 0; sl < (select_long_on() ? 2 : 1); ++sl) {
            sel_long_ = sl;
            for (int T = 1; T <= max_t_; ++T)
                if (!capture(T, err)) {
                    ar_off_ = off0;
                    sel_long_ = 0;
                    return false;
                }
        }
        ar_off_ = off0;
    }
    sel_long_ = 0;
    if (!capture_commit(err)) return false;
    if ((ev_done_ == nullptr && strata::rt::event_create_with_flags(&ev_done_, strata::rt::EventDisableTiming) != strata::rt::Ok) ||
        (ev_commit_ == nullptr && strata::rt::event_create_with_flags(&ev_commit_, strata::rt::EventDisableTiming) != strata::rt::Ok)) {
        err = "verify: event create failed";
        return false;
    }
    if (prof_on_ && prof_pin_ == nullptr &&
        strata::rt::host_alloc((void**) &prof_pin_, prof_h_.size() * 8, strata::rt::HostAllocDefault) != strata::rt::Ok) {
        prof_pin_ = nullptr;   // the pipelined windows go unprofiled
        strata::rt::last_error();
    }
    pl_ple_rows_.assign((size_t) strata::kernels::kVerifyMaxT * strata::kernels::PLE_N_HEADS, 0u);
    return true;
}

// The host staging of a pipelined window: run()'s (stage_inputs), and its PLE rows from `ple_prev` with their pages
// prefetched (they are gathered into the mapped rows when layer 0 is served, as run() does).
void Verifier::pl_stage(int T, const int32_t* tokens, int64_t pos0, const int32_t ple_prev[2]) {
    using namespace strata::kernels;
    stage_inputs(T, tokens, pos0);
    staged_ = false;   // a later run() stages its own window
    SessionState& ss = *ss_;
    fl_ple_ = ss.ple.ready() && ple_stage();
    if (fl_ple_) {
        int32_t prev[2] = {ple_prev[0], ple_prev[1]};
        for (int t = 0; t < T; ++t) {
            ngram_rows(&tokens[t], prev, 1, ss.ple.consts, pl_ple_rows_.data() + t * PLE_N_HEADS);
            prev[0] = prev[1];
            prev[1] = tokens[t];
            ss.ple.table->prefetch_rows(pl_ple_rows_.data() + t * PLE_N_HEADS);
        }
    }
    pl_prev_[0] = ple_prev[0];
    pl_prev_[1] = ple_prev[1];
}

bool Verifier::prestage(int T, const int32_t* tokens, int64_t pos0, const int32_t ple_prev[2], std::string& err) {
    if (fl_active_) { err = "verify: a window is in flight on this verifier"; return false; }
    if (T < 1 || T > max_t_) { err = "verify: window size out of range"; return false; }
    if (pl_ple_rows_.empty()) { err = "verify: pipelined window not prepared (capture_all)"; return false; }
    const Clock::time_point t0 = Clock::now();
    pl_stage(T, tokens, pos0, ple_prev);
    pl_prestaged_ = true;
    ms_host += ms_since(t0);
    return true;
}

bool Verifier::pl_launch(int T, const int32_t* tokens, int64_t pos0, std::string& err) {
    const OnDevice on_device(device_);
    if (fl_active_) { err = "verify: a window is already in flight on this verifier"; return false; }
    if (released_.load()) { err = "verify: an earlier window never finished on the GPU (#267); restart the engine"; return false; }
    if (T < 1 || T > max_t_ || T > strata::kernels::kVerifyMaxT) { err = "verify: window size out of range"; return false; }
    SessionState& ss = *ss_;
    if (pos0 + T > ss.qsa_states[ss.qsa_primary()].max_cells) { err = "verify: the window runs past the context"; return false; }
    const int sl = select_long_on() && pos0 + T >= select_long_at() ? 1 : 0;   // the variant this window's context pays off with
    // The graph this window runs, chosen as run() chooses it: the zero-doorbell graph only while every expert of the
    // stage is in VRAM now, else the doorbell graph (a prompt loan, a shrink or a swap in flight).  service() serves the
    // window by the graph launched here (fl_ar_), not by what refresh_ar() says later.  Before this the pipelined path
    // always launched the zero-doorbell graph while service() followed ar_on(): with a loan in flight the host waited
    // for a doorbell that graph never rings ("verify: timed out at layer 0 ... the GPU finished", #267).
    // (exec_ is the zero-doorbell graph only on a stage that started with every expert in VRAM; elsewhere it is the
    // doorbell graph and exec_nr_ stays empty, so the choice follows ar_off_ as in run() and prelaunch().)
    refresh_ar();
    const bool ar = ar_on();
    strata::rt::GraphExec exec_w = ar_off_ ? exec_nr_[sl][T] : exec_[sl][T];
    if (exec_w == nullptr || commit_exec_ == nullptr || ev_done_ == nullptr || pl_ple_rows_.empty()) {
        err = "verify: pipelined window not prepared (capture_all)";
        return false;
    }
    if (pre_launch_ && !pre_launch_(cs_, err)) return false;
    const Clock::time_point t0 = Clock::now();
    last_batch_ = false;
    split_logits_materialized_ = false;
    bp_state_.reset_materialized();
    bool staged = pl_prestaged_ && last_t_ == T && last_pos0_ == pos0;
    for (int t = 0; staged && t < T; ++t) staged = last_tokens_[t] == tokens[t];
    if (staged && ss.ple.ready() && ple_stage())
        staged = pl_prev_[0] == ss.ple_prev[0] && pl_prev_[1] == ss.ple_prev[1];
    pl_prestaged_ = false;
    if (!staged) pl_stage(T, tokens, pos0, ss.ple_prev);
    const int G = groups_[T] > 0 ? groups_[T] : 1;
    fl_T_ = T;
    fl_k_ = 0;
    fl_total_ = layer_ar_.active ? layer_ar_.step_count(G) : (le_ - lb_) * G;
    fl_prof_ = prof_on_ && G == 1 && prof_pin_ != nullptr;
    if (trace_h_ != nullptr) std::memset(trace_h_, 0, trace_n_ * 8);   // #649: this window's breadcrumbs only
    if ((ar_on() || layer_ar_.active) && h_plan_err_ != nullptr) *(volatile uint32_t*) h_plan_err_ = 0;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    trace_ev("WINDOW (pipelined)", -1, -1, pos0 * 16 + T);
    ms_host += ms_since(t0);
    strata::dispatch::Stats::get().graph_launch(T, ar ? 0 : 1);
    const bool pl_pre_ple = strata::core::layer_ar_pre_gather_ple(layer_ar_, ar, fl_ple_);
    if ((peer_autonomous_ || pl_pre_ple) && fl_ple_) {
        if (!ss.ple.table->gather_batch(pl_ple_rows_.data(), (size_t) T, h_ple_, err)) return false;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        strata_store_fence();
        fl_ple_ = false;
    }
    if (peer_ != nullptr && peer_->valid() && peer_autonomous_) {
        if (!peer_->launch_window(parity_, lb_, le_, T, (int) ss.k, 1, G)) {
            err = "verify: peer autonomous window launch failed";
            return false;
        }
    }
    fl_ar_ = ar;
    bp_state_.select_solo(/*is_tree=*/false, ar_off_, sl, T);
    const strata::rt::Error le = strata::rt::graph_launch(exec_w, cs_);
    trace_ev("LAUNCHED", -1, -1, (int64_t) le);
    if (le != strata::rt::Ok) { if (peer_autonomous_) (void) release_gpu_waits(1000); err = std::string("verify: launch: ") + strata::rt::error_string(le); return false; }
    if (fl_prof_) strata::rt::memcpy_async(prof_pin_, prof_, prof_h_.size() * 8, strata::rt::CopyDeviceToHost, cs_);
    if (strata::rt::event_record(ev_done_, cs_) != strata::rt::Ok) { err = "verify: event record failed"; return false; }
    (void) strata::rt::stream_query(cs_);   // WDDM: submit now
    fl_active_ = true;
    fl_since_ms_ = fl_flush_ms_ = fl_launch_ms_ = now_ms();
    return true;
}

int Verifier::service(PoolMultiFn pool, void* user, std::string& err) {
    if (!fl_active_) return 1;
    if (fl_k_ >= fl_total_) return 1;
    // Nothing rang yet and neither the WDDM flush nor the timeout below is due: return before any CUDA call.  The
    // pipelined loop asks both stages' windows this millions of times a second while they wait on their doorbells,
    // and the device switch (OnDevice: cudaGetDevice and two cudaSetDevice) made that a few driver calls each time:
    // 919 million passes before the host stalled inside one of those cudaSetDevice calls with both stages waiting
    // on it (0.1.41, Windows, an RTX 3060 + RTX 5070 Ti split).  The same answer as the loop below gives.
    if (peer_autonomous_) {
        if (!fl_ple_ && *(volatile uint32_t*) h_seq_ < (uint32_t) fl_total_) {
            const double now = now_ms();
            if (now - fl_flush_ms_ <= 2.0 && now - fl_since_ms_ <= 20000.0) return 0;
        }
    } else if (!fl_ar_ && *(volatile uint32_t*) h_seq_ < (uint32_t) (fl_k_ + 1)) {
        const double now = now_ms();
        if (now - fl_flush_ms_ <= 2.0 && now - fl_since_ms_ <= 20000.0) return 0;
    }
    const OnDevice on_device(device_);
    const ModelGeometry& g = *g_;
    SessionState& ss = *ss_;
    const int T = fl_T_;
    // the PLE rows into the mapped staging (layer 1's pre() copies them once flag 1 is up), as run() does at k == 0
    auto gather_ple = [&]() -> bool {
        if (!fl_ple_) return true;
        const Clock::time_point tp = Clock::now();
        if (!ss.ple.table->gather_batch(pl_ple_rows_.data(), (size_t) T, h_ple_, err)) return false;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        strata_store_fence();
        ms_host += ms_since(tp);
        return true;
    };
    if (fl_ar_) {   // the zero-doorbell graph never rings: it waits only for flag 1 (stage 0's PLE rows).
        // Per-window: with a loan in flight (ar_off_) the doorbell graph needs the per-layer service below.
        if (!gather_ple()) return -1;
        *(volatile uint32_t*) h_flag_ = 1;
        fl_k_ = fl_total_;
        progress_tick();
        return 1;
    }
    if (peer_autonomous_) {
        if (fl_k_ == 0 && !gather_ple()) return -1;
        if (*(volatile uint32_t*) h_seq_ < (uint32_t) fl_total_) {
            const double now = now_ms();
            if (now - fl_flush_ms_ > 2.0) {
                fl_flush_ms_ = now;
                (void) strata::rt::stream_query(cs_);
            }
            if (now - fl_since_ms_ > 20000.0) {
                err = "verify: autonomous window timed out";
                return -1;
            }
            return 0;
        }
        fl_k_ = fl_total_;
        progress_tick();
        return 1;
    }
    const int G = groups_[T] > 0 ? groups_[T] : 1;
    const int gtb[2] = {0, (T + 1) / 2}, gte[2] = {G == 2 ? (T + 1) / 2 : T, T};
    while (fl_k_ < fl_total_) {
        const int64_t l = layer_ar_.active ? layer_ar_.layer_for_step(fl_k_, G) : (lb_ + fl_k_ / G);
        const uint32_t want = (uint32_t) (fl_k_ + 1);
        if (*(volatile uint32_t*) h_seq_ < want) {
            const double now = now_ms();
            if (now - fl_flush_ms_ > 2.0) {   // flush WDDM and notice a dead graph, as run() does
                fl_flush_ms_ = now;
                const strata::rt::Error q = strata::rt::event_query(ev_done_);
                if (q != strata::rt::ErrorNotReady && *(volatile uint32_t*) h_seq_ < want) {
                    trace_ev("NEVER-RANG", fl_k_, l, (int64_t) q);
                    err = "verify: layer " + std::to_string(l) + " never rang (" +
                          (q == strata::rt::Ok ? std::string("graph finished") : std::string(strata::rt::error_string(q))) + ")";
                    return -1;
                }
                (void) strata::rt::stream_query(cs_);
            }
            if (now - fl_since_ms_ > 20000.0) {   // #267: no spin kernel may outlive the engine
                trace_ev("TIMEOUT", fl_k_, l, 0);
                err = "verify: timed out at layer " + std::to_string(l) + released_note(release_gpu_waits(5000));
                return -1;
            }
            return 0;
        }
        const Clock::time_point b = Clock::now();
        ms_wait += now_ms() - fl_since_ms_;
        const int grp = (int) (fl_k_ % G);
        cur_layer_ = want - 1;
        set_plan_slot(grp);
        sink_.want_flag = (fl_k_ == 0 && fl_ple_) ? 0u : want;
        sink_.peer_signals_flag = false;
        const int tb = gtb[grp], n = gte[grp] - gtb[grp];
        progress_at("verify window (pipelined): the CPU experts of layer", l);
        if (pool != nullptr)
            pool(user, h_x_ + (size_t) tb * g.n_embd, h_ids_ + (size_t) tb * ss.k, n, ss.k,
                 h_ymiss_ + (size_t) tb * ss.k * g.n_embd, l);
        if (g_trace) trace_ev(*(volatile uint32_t*) h_flagA_ == want ? "SERVED" : "SERVED-NO-PLAN-YET", fl_k_, l,
                              (int64_t) ms_since(b));
        progress_tick();
        std::atomic_thread_fence(std::memory_order_seq_cst);
        strata_store_fence();
        if (!sink_.device_hits_only && *(volatile uint32_t*) h_flagA_ != want) {        // the pool did not publish a plan: an empty one
            sink_.counts[0] = 0;
            sink_.counts[1] = 0;
            sink_.counts[2] = 0;
            sink_.start[0] = 0;
            sink_.start2[0] = 0;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            *(volatile uint32_t*) h_flagA_ = want;
            raise_flag_b_ordered(want);   // behind any copy still queued from an earlier layer
        }
        if (fl_k_ == 0 && !gather_ple()) return -1;
        if (!sink_.peer_signals_flag) *(volatile uint32_t*) h_flag_ = want;
        ++fl_k_;
        ms_pool += ms_since(b);
        fl_since_ms_ = fl_flush_ms_ = now_ms();
    }
    return 1;
}

bool Verifier::done(std::string& err) {
    if (!fl_active_ || fl_k_ < fl_total_) return false;
    const OnDevice on_device(device_);
    const strata::rt::Error q = strata::rt::event_query(ev_done_);
    if (q == strata::rt::ErrorNotReady) {
        const double now = now_ms();
        if (now - fl_flush_ms_ > 2.0) { fl_flush_ms_ = now; (void) strata::rt::stream_query(cs_); }
        if (now - fl_since_ms_ > 20000.0) {   // every layer served, and the graph still runs: #267 as above
            err = "verify: the window never finished" + released_note(release_gpu_waits(5000));
        }
        return false;
    }
    if (q != strata::rt::Ok) { err = std::string("verify: ") + strata::rt::error_string(q); return false; }
    if (copy_used_) {   // no host function of this window may raise flag B in the next one
        if (strata::rt::stream_query(copy_) == strata::rt::ErrorNotReady) return false;
        copy_used_ = false;
    }
    return true;
}

bool Verifier::pl_finish(int32_t* out, std::string& err) {
    using namespace strata::kernels;
    const OnDevice on_device(device_);
    const ModelGeometry& g = *g_;
    fl_active_ = false;
    if (fl_prof_) accumulate_profile(prof_pin_);
    ++windows;
    trace_ev("DONE (pipelined)", -1, -1, (int64_t) (now_ms() - fl_launch_ms_));
    if ((ar_on() || layer_ar_.active) && h_plan_err_ != nullptr && *(volatile uint32_t*) h_plan_err_ != 0) {
        *(volatile uint32_t*) h_plan_err_ = 0;
        err = "verify: the resident plan met an expert that is not in VRAM (the residency table changed during the window)";
        return false;
    }
    if (le_ < g.n_layers) return true;   // an earlier stage: the hand-off is written
    const int T = fl_T_;
    const bool sampled = !sampling_.greedy && sampling_.temperature > 0.0f;
    if (head_sampling_ && (sampled || hist_d_ != nullptr || sampling_.logit_bias != nullptr)) {
        ensure_full_logits(T, false);   // run()'s host-side sampling, Philox(seed, pos0 + t)
        ensure_head_logits(T, false);
        SamplerParams sp = sampling_;
        sp.counter = (uint64_t) last_pos0_;
        sample_tokens(head_logits_, T, (int) n_vocab_, hist_d_, hist_len_, sp, m_out_, cs_);
        if (strata::rt::stream_sync(cs_) != strata::rt::Ok) {
            err = "verify: the head sampling failed";
            return false;
        }
    }
    if (out != nullptr)
        for (int t = 0; t < T; ++t) out[t] = ((volatile int32_t*) h_out_)[t];
    note_nonfinite(T, nullptr);
    progress_beat();
    return true;
}

bool Verifier::pl_commit_async(int n_keep, std::string& err) {
    const OnDevice on_device(device_);
    if (n_keep < 1 || n_keep > last_t_) { err = "verify: commit count out of range"; return false; }
    if (commit_exec_ == nullptr || ev_commit_ == nullptr) { err = "verify: pipelined commit not prepared"; return false; }
    const Clock::time_point t0 = Clock::now();
    if (commit_live_) {   // its graph reads the words below when it starts: the previous one has (a window ago)
        strata::rt::Error q;
        while ((q = strata::rt::event_query(ev_commit_)) == strata::rt::ErrorNotReady) strata_cpu_pause();
        if (q != strata::rt::Ok) { err = std::string("verify: commit: ") + strata::rt::error_string(q); return false; }
    }
    h_commit_[0] = n_keep;
    h_commit_[1] = n_keep - 1;
    for (int t = 0; t < max_t_; ++t) h_commit_[2 + t] = t < n_keep ? (int32_t) (last_pos0_ + t) : -1;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    const strata::rt::Error le = strata::rt::graph_launch(commit_exec_, cs_);
    if (le != strata::rt::Ok) { err = std::string("verify: commit launch: ") + strata::rt::error_string(le); return false; }
    if (strata::rt::event_record(ev_commit_, cs_) != strata::rt::Ok) { err = "verify: event record failed"; return false; }
    (void) strata::rt::stream_query(cs_);
    commit_live_ = true;
    if (ple_stage())
        for (int t = 0; t < n_keep; ++t) {
            ss_->ple_prev[0] = ss_->ple_prev[1];
            ss_->ple_prev[1] = last_tokens_[t];
        }
    ms_commit += ms_since(t0);
    return true;
}

void Verifier::absorb_stats(Verifier& o) {
    ms_wait += o.ms_wait; ms_pool += o.ms_pool; ms_host += o.ms_host; ms_commit += o.ms_commit;
    windows += o.windows;
    o.ms_wait = o.ms_pool = o.ms_host = o.ms_commit = 0;
    o.windows = 0;
    for (int k = 0; k < 2; ++k)
        for (int i = 0; i < kProfPer; ++i) { prof_sum_[k][i] += o.prof_sum_[k][i]; o.prof_sum_[k][i] = 0; }
    prof_windows_ += o.prof_windows_;
    o.prof_windows_ = 0;
}

}  // namespace strata::core
