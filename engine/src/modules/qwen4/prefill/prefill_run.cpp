// src/prefill/prefill_run.cpp - Prefill 的顶层运行入口（从 prefill.cpp 拆出）。
#include "prefill_internal.hpp"

namespace strata::prefill {


void Prefill::set_cyclic(const std::vector<Prefill*>& paths, const std::vector<int64_t>& stage_begin,
                         const core::ModelGeometry& g) {
    std::shared_ptr<Cyc> cy;
    if (!paths.empty()) {
        cy = std::make_shared<Cyc>();
        cy->paths = paths;
        cy->visits = strata::kernels::build_loop_itinerary(g.n_layers, g.qsa_interval, stage_begin);
    }
    for (size_t s = 0; s < paths.size(); ++s) {
        paths[s]->cyc_ = cy;
        paths[s]->cyc_stage_ = (int) s;
    }
}

void Prefill::set_loop_request(int passes, float cd_omega, bool cd_thinking, bool in_thinking) {
    const auto& la = strata::kernels::loop_adapter();
    const bool bypass = la.loaded() && passes == 1;
    auto apply = [&](Prefill* p) {
        if (p == nullptr) return;
        p->loop_req_set_ = true;
        p->loop_bypass_ = bypass;
        p->loop_cd_omega_ = cd_omega;
        p->loop_cd_thinking_ = cd_thinking;
        p->loop_cd_in_thinking_ = in_thinking;
    };
    if (cyc_ != nullptr) {
        for (Prefill* p : cyc_->paths) apply(p);
    }
    for (Prefill* p = this; p != nullptr; p = p->next_) apply(p);
}

bool Prefill::run_cyclic(const int64_t* tokens, int64_t n, int64_t pos0, std::string& err) {
    Cyc& cy = *cyc_;
    const int S = (int) cy.paths.size();
    if (cy.visits.empty() || S < 2 || cy.paths[0] != this) { err = "prefill: the cyclic layer split has no itinerary"; return false; }
    const auto& la_cy = strata::kernels::loop_adapter();
    const float eff_cd_omega = la_cy.loaded() ? (loop_req_set_ ? loop_cd_omega_ : la_cy.cd_omega) : 0.0f;
    const bool eff_cd_thinking = loop_req_set_ ? loop_cd_thinking_ : la_cy.cd_thinking;
    std::vector<float> cd_omega_all;
    if (eff_cd_omega != 0.0f) {
        cd_omega_all.resize((size_t) n, 0.0f);
        strata::kernels::loop_cd_fill_omega(tokens, n, eff_cd_omega, eff_cd_thinking, la_cy.think_start_id,
                                            la_cy.think_end_id, loop_cd_in_thinking_, cd_omega_all.data());
    }
    const int64_t forced = std::exchange(force_chunk_, 0);
    const bool forced_single = force_single_, forced_planned = force_planned_;
    const int64_t planned = forced > 0 ? 0 : plan_chunk(n);
    int64_t C = forced > 0 ? forced : planned > 0 ? planned : impl_->T;
    // run_impl's rule: a read the pipe chunked (here, or the engine's planned segment) takes no CPU share
    const bool plan_chunked = forced > 0 ? forced_planned : planned > 0 && planned < std::min(n, impl_->T);
    for (const Prefill* p : cy.paths) {
        C = std::min(C, p->impl_->T);
        if (p->impl_->hand_rows > 0) C = std::min(C, p->impl_->hand_rows);
    }
    if (C < 1) { err = "prefill: the cyclic layer split has no chunk"; return false; }
    const int64_t nch = (n + C - 1) / C;
    const size_t NV = cy.visits.size();
    {
        std::lock_guard<std::mutex> lk(cy.mu);
        cy.done.assign(NV, 0);
        cy.limit = nch;
        cy.failed = false;
        cy.err.clear();
    }
    stopped_at_ = -1;
    auto fail = [&cy](const std::string& e) {
        {
            std::lock_guard<std::mutex> lk(cy.mu);
            if (!cy.failed) { cy.failed = true; cy.err = e; }
        }
        cy.cv.notify_all();
    };
    // chunk c's visit gv may run: its rows are there, and its stage's hand-off buffer of this parity has been read
    auto ready = [&cy, NV](size_t gv, int64_t c) {
        if (gv > 0 && cy.done[gv - 1] <= c) return false;
        if (c < 2 || cy.visits[gv].head) return true;
        const int s = cy.visits[gv].owner;
        for (size_t h = 0; h + 1 < NV; ++h)
            if (cy.visits[h].owner == s && cy.done[h + 1] < c - 1) return false;
        return true;
    };
    auto stage_body = [&, C, n, nch](int s) {
        Prefill& P = *cy.paths[(size_t) s];
        std::string e;
        for (int64_t c = 0;; ++c)
            for (size_t gv = 0; gv < NV; ++gv) {
                const strata::kernels::LoopVisit& v = cy.visits[gv];
                if (v.owner != s) continue;
                {
                    std::unique_lock<std::mutex> lk(cy.mu);
                    cy.cv.wait(lk, [&] { return cy.failed || c >= cy.limit || ready(gv, c); });
                    if (cy.failed || c >= cy.limit) return;
                }
                if (gv == 0 && c > 0 && stop_at_chunk && stop_at_chunk()) {   // the first stage ends the run before chunk c
                    {
                        std::lock_guard<std::mutex> lk(cy.mu);
                        cy.limit = c;
                    }
                    cy.cv.notify_all();
                    return;
                }
                const int64_t c0 = c * C, T = std::min(C, n - c0);
                const int pb = (int) (c & 1);
                const Impl* prev = gv > 0 ? cy.paths[(size_t) cy.visits[gv - 1].owner]->impl_.get() : nullptr;
                P.cyc_vis_ = &v;
                P.hand_in_ = v.embed ? nullptr : prev->hand[pb];
                P.hand_ev_ = nullptr;
                P.hand_pieces_ = 0;
                P.cyc_mprev_in_ = v.mprev_in == 2 ? prev->hand_mp[pb] : nullptr;
                P.cyc_out_ = v.head ? nullptr : P.impl_->hand[pb];
                P.cyc_mprev_out_ = v.mprev_out ? P.impl_->hand_mp[pb] : nullptr;
                P.cyc_cd_omega_ = cd_omega_all.empty() ? nullptr : (cd_omega_all.data() + c0);
                P.single_chunk_ = nch == 1;
                P.pipe_chunked_ = plan_chunked;
                if (v.embed) P.force_chunk(T, nch == 1 ? (forced > 0 ? forced_single : true) : false, plan_chunked);
                const bool ok = (v.embed || P.hand_in_ != nullptr) && (v.head || P.cyc_out_ != nullptr) &&
                                (v.mprev_in != 2 || P.cyc_mprev_in_ != nullptr) && (!v.mprev_out || P.cyc_mprev_out_ != nullptr) &&
                                P.run_impl(tokens + c0, T, pos0 + c0, e);
                P.cyc_vis_ = nullptr;
                if (!ok) {
                    fail(e.empty() ? std::string("prefill: the cyclic layer split's hand-off buffers are missing") : e);
                    return;
                }
                {
                    std::lock_guard<std::mutex> lk(cy.mu);
                    cy.done[gv] = c + 1;
                }
                cy.cv.notify_all();
            }
    };
    // one exception boundary for every stage (a throwing callback or allocation): the run fails, the waiters wake
    auto stage_loop = [&](int s) {
        try {
            stage_body(s);
        } catch (const std::exception& ex) {
            fail(std::string("prefill: the cyclic layer split: ") + ex.what());
        } catch (...) {
            fail("prefill: the cyclic layer split: an unknown exception");
        }
        cy.paths[(size_t) s]->cyc_vis_ = nullptr;
    };
    std::vector<std::thread> th;
    try {
        th.reserve((size_t) S - 1);
        for (int s = 1; s < S; ++s)
            th.emplace_back([&stage_loop, s] {
                strata::platform::name_this_thread("strata-cyc");
                strata::aux_cpus::pin_current_thread();
                stage_loop(s);
            });
    } catch (const std::exception& ex) {
        fail(std::string("prefill: the cyclic layer split could not start its stage threads: ") + ex.what());
    }
    stage_loop(0);   // (returns at once when the start failed)
    for (std::thread& t : th) t.join();
    for (Prefill* p : cy.paths) {
        p->cyc_vis_ = nullptr;
        p->hand_in_ = nullptr;
        p->cyc_mprev_in_ = nullptr;
        p->cyc_out_ = p->cyc_mprev_out_ = nullptr;
        p->cyc_cd_omega_ = nullptr;
    }
    if (cy.failed) { err = cy.err; return false; }
    if (cy.limit < nch) stopped_at_ = cy.limit * C;
    return true;
}

bool Prefill::drain_pipeline(std::string& err) {
    bool ok = true;

    if (next_run_.valid()) {
        if (!next_run_.get()) {
            err = next_err_;
            ok = false;
        }
    }

    if (next_ != nullptr) {
        std::string tail_err;
        if (!next_->drain_pipeline(tail_err)) {
            if (ok) err = tail_err;
            ok = false;
        }
    }

    return ok;
}

bool Prefill::reserve_uploads(int64_t T) {
    bool ok = true;
    if (impl_ != nullptr && T > 0) {
        Impl& m = *impl_;
        const core::OnDevice on_device(m.device);   // (the ring is the device's that is current at its first use)
        // a text chunk's largest pageable uploads through the ring: the routing tables (and their ids down, T x K
        // each); the PLE rows when they could not be pinned (T x N).  A picture's rows are not covered.
        size_t bytes = (size_t) (T * K) * sizeof(int32_t);
        if (!m.ple_pageable[0].empty() || !m.ple_pageable[1].empty())
            bytes = std::max(bytes, (size_t) (T * N) * sizeof(float));
        ok = m.up_ring.reserve(bytes);
    }
    if (next_ != nullptr) ok = next_->reserve_uploads(T) && ok;
    return ok;
}

bool Prefill::run(const int64_t* tokens, int64_t n, int64_t pos0, std::string& err, bool allow_cached_images) {
    (void) strata::kernels::qsa_two_pass_on();   // HIP: a set STRATA_SELECT_TWO_PASS says once it is not used
    for (Prefill* q = this; q != nullptr; q = q->next_) {
        if (q->impl_ && q->impl_->ss && q->impl_->ss->shared_kv &&
            !core::shared_kv_prepare_write(*q->impl_->ss, pos0, n, (void*) q->impl_->cs, err))
            return false;
    }
    constexpr bool lm_hip = true;
    // layer-major prefill: STRATA_PREFILL_LAYER_MAJOR=1 / 0 win; unset, it is off everywhere (sm120_series.hpp prefill_layer_major_default: a layer split
    // reads 32K prompts 37-55% sooner chunk-major, owner's yes 2026-11-02; the single-card small-cache rule sets the variable itself)
    // Wave 3C: auto-enable layer-major double-buffered pp-pool on single-GPU multi-chunk prompts
    // whenever >= 15% of experts spill to RAM/SSD (so each spilled expert streams once per super-chunk
    // instead of once per chunk, across CUDA and HIP, Q4S and GGUF, with zero env vars).
    auto spill_lm_auto = [&]() -> bool {
        if (lm_hip || lm_env_explicit() || stage_count() != 1 || !impl_ || !impl_->g || !impl_->src || !impl_->cache || !impl_->host_res)
            return false;
        if (n < 2 * impl_->T) return false;
        const int64_t n_layers = impl_->g->n_layers;
        const int64_t n_expert = impl_->g->n_expert;
        const int64_t total = n_layers * n_expert;
        if (total <= 0) return false;
        const auto& lay_a = strata::kernels::cpu::expert_layout();
        int64_t non_res = 0;
        uint64_t spilled_bytes = 0;
        for (int64_t l = 0; l < n_layers; ++l) {
            for (int64_t e = 0; e < n_expert; ++e) {
                if (impl_->host_res[(size_t) (l * n_expert + e)] < 0) {
                    ++non_res;
                    spilled_bytes += (uint64_t) lay_a.blob_bytes(l);
                }
            }
        }
        return non_res * 100 >= total * 55 && spilled_bytes >= (4000ULL << 20);
    };
    if (hand_in_ == nullptr && impl_ && !strata::kernels::loop_adapter().loaded() &&
        (strata::prefill_layer_major_resolve(lm_env_text(), lm_hip, stage_count(), strata::qwen_defaults_026()) ||
         spill_lm_auto())) {
        const bool by_default = !lm_env_explicit();
        for (Prefill* p = this; p != nullptr; p = p->next_) p->lm_by_default_ = by_default;
        std::string why;
        if (by_default) {
            static bool noted = false;
            if (!noted) {
                noted = true;
                std::fprintf(stderr, "strata prefill: layer-major pp-pool prefill auto-enabled for spilled experts "
                                     "(each layer's experts stream once per super-chunk of up to %lld tokens; "
                                     "STRATA_PREFILL_LAYER_MAJOR=0 disables)\n", (long long) kLmDefaultOnTokens);
            }
        }
        // prompts the walk turned down in a row, whatever the reason (the free MiB, and on a layer split the stage, change
        // from prompt to prompt): every 16th says so, so a log read later shows the walk stayed off for every long prompt,
        // not only the first; a short prompt is not counted, and a prompt the walk reads starts the count over
        static int64_t off_in_row = 0;
        bool has_img = embd_rows != nullptr;
        if (has_img && allow_cached_images) {
            has_img = false;
            for (int64_t i = 0; i < n; ++i)
                if (embd_rows[pos0 + i] != nullptr) { has_img = true; break; }
        }
        if (lm_prepare_chain(n, why, has_img) > 0) {
            off_in_row = 0;
            bool ok = run_layer_major(tokens, n, pos0, err);
            std::string drain_err;   // a layer split: the later stages' last super-chunk
            if (!drain_pipeline(drain_err) && ok) {
                ok = false;
                err = drain_err;
            }
            for (Prefill* p = this; p != nullptr; p = p->next_) p->lm_mid_ = false;
            lm_release_chain();
            return ok;
        }
        static std::string said;   // once per reason (a short prompt is the common one; not worth a line when nobody asked for the walk)
        const bool is_short = why == "a short prompt";
        if (why != said && !(by_default && is_short)) {
            said = why;
            std::fprintf(stderr, "strata prefill: layer-major off for this prompt: %s\n", why.c_str());
        }
        if (!is_short && ++off_in_row % 16 == 0) {
            std::fprintf(stderr, "strata prefill: layer-major still off, %lld long prompts in a row (now: %s)\n",
                         (long long) off_in_row, why.c_str());
        }
    }
    if (cyc_ != nullptr && cyc_stage_ == 0 && !loop_bypass_) return run_cyclic(tokens, n, pos0, err);
    const bool body_ok = run_impl(tokens, n, pos0, err);

    std::string drain_err;
    const bool drain_ok = drain_pipeline(drain_err);

    if (!body_ok) return false;
    if (!drain_ok) {
        err = drain_err;
        return false;
    }
    // STRATA_MMQ_DIRECT=1 with STRATA_MMQ_DIRECT_LOG=1 (a check, not a default): each stage's totals so far - how many
    // resident experts its prompt MMQ read in their slots, of all its resident and streamed ones
    if (mmq::direct_mode() == 1) {
        static const bool log = [] { const char* v = std::getenv("STRATA_MMQ_DIRECT_LOG"); return v && std::atoi(v) != 0; }();
        for (const Prefill* p = this; log && p != nullptr; p = p->next_)
            std::fprintf(stderr, "strata prefill: layers %lld..%lld: %lld of %lld resident experts read in place, %lld "
                                 "streamed (STRATA_MMQ_DIRECT, totals)\n", (long long) p->stage_lb_,
                         (long long) p->stage_le_, (long long) p->stats_.experts_direct,
                         (long long) p->stats_.experts_resident, (long long) p->stats_.experts_streamed);
    }
    return true;
}

bool Prefill::run_into_slot(core::SessionState& dst_ss, const int64_t* tokens, int64_t n, int64_t pos0, std::string& err) {
    if (!impl_ || impl_->ss == nullptr) {
        err = "prefill: run_into_slot before init";
        return false;
    }
    if (next_ != nullptr) {
        err = "prefill: run_into_slot is single-stage only";
        return false;
    }
    core::SessionState* const main_ss = impl_->ss;
    const core::PleRun saved_ple = dst_ss.ple;
    dst_ss.ple = main_ss->ple;
    if (dst_ss.ple.ready()) {
        dst_ss.ple.hist = dst_ss.ple_hist;
        dst_ss.ple.prev = dst_ss.ple_prev;
    }
    impl_->ss = &dst_ss;
    struct Restore {
        Impl* imp;
        core::SessionState* main_s;
        core::SessionState* dst_s;
        core::PleRun saved;
        ~Restore() {
            imp->ss = main_s;
            dst_s->ple = saved;
        }
    } restore{impl_.get(), main_ss, &dst_ss, saved_ple};
    return run(tokens, n, pos0, err);
}


}  // namespace strata::prefill
