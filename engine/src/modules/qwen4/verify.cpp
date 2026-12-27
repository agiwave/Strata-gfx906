// src/core/verify.cpp - see include/strata/core/verify.hpp.
#include "verify_internal.hpp"

namespace strata::core {

bool Verifier::release_gpu_waits(int timeout_ms) {
    released_.store(true);
    trace_ev("RELEASE", -1, -1, timeout_ms);
    // the words the spin kernels read (wait_flag_ge, wait_flag_ge_or) are mapped host memory, so a store here
    // reaches them with no API call; UINT32_MAX is past every ring.  (E-6's skip words are device memory, but
    // wait_flag_ge_or also returns on its flag.)  A host function raising flag B later only raises.
    for (uint32_t* p : {h_flag_, h_flagA_, h_flagB_, hflag_in_h_})   // + an overlapped split's hand-off wait
        if (p != nullptr) *(volatile uint32_t*) p = UINT32_MAX;
    // an autonomous peer window (STRATA_PEER_AUTONOMOUS): the second card's wait kernels spin on the doorbell word h_seq_, which the
    // graph's doorbell kernels increment (UINT32_MAX + 1 would wrap to 0): a value far past every ring that survives the increments
    if (peer_autonomous_ && h_seq_ != nullptr) *(volatile uint32_t*) h_seq_ = 0x40000000u;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    strata_store_fence();
    const OnDevice on_device(device_);
    const Clock::time_point t0 = Clock::now();
    for (strata::rt::Stream s : {cs_, copy_}) {
        if (s == nullptr) continue;
        while (strata::rt::stream_query(s) == strata::rt::ErrorNotReady) {
            // An in-flight cuStreamWriteValue32 on copy_ (STRATA_FLAGB_MEMOP=1) is an unconditional store
            // and can overwrite UINT32_MAX back down to an earlier layer's want; re-raise so cs_ cannot re-hang.
            if (h_flagB_ != nullptr && *(volatile uint32_t*) h_flagB_ != UINT32_MAX) {
                *(volatile uint32_t*) h_flagB_ = UINT32_MAX;
                std::atomic_thread_fence(std::memory_order_seq_cst);
                strata_store_fence();
            }
            if (ms_since(t0) > timeout_ms) {
                trace_ev("RELEASE-NOT-DRAINED", -1, -1, (int64_t) ms_since(t0));
                return false;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
    trace_ev("RELEASE-DRAINED", -1, -1, (int64_t) ms_since(t0));   // aux: ms the GPU took to finish once released
    return true;
}

void Verifier::trace_ev(const char* what, int64_t step, int64_t layer, int64_t aux) const {
    if (!g_trace) return;
    auto rd = [](const uint32_t* p) { return p ? *(const volatile uint32_t*) p : 0u; };
    TraceEv& e = g_trace_ring[g_trace_next.fetch_add(1) % kTraceN];
    e = {trace_now_ns(), this, windows, step, layer, aux, rd(h_seq_), rd(h_flag_), rd(h_flagA_), rd(h_flagB_), what};
}

void Verifier::trace_dump(std::FILE* f) const {
    if (!g_trace || f == nullptr) return;
    static const char* names[kProfPer] = {"pre", "hc-read0", "qkv gemv", "conv", "ab", "z", "rec", "kv-idx",
                                          "k/v rope", "kv append", "q", "scores+topk", "kv-resolve", "attention",
                                          "gate", "", "out-proj", "router+ring", "shared", "waitA", "VRAM hits", "waitB",
                                          "PCIe grp", "waitCPU", "combine", "", "head", "", "", "", "", "", "", "router done"};
    const uint64_t end = g_trace_next.load();
    const uint64_t n = end < 160 ? end : 160;
    std::fprintf(f, "strata verify trace (#649): the last %llu handshake events (host clock, us before the last; "
                    "words: seq = GPU rang, flag = CPU served, A = plan, B = copies)\n", (unsigned long long) n);
    const int64_t t_last = n ? g_trace_ring[(end - 1) % kTraceN].t_ns : 0;
    for (uint64_t i = end - n; i < end; ++i) {
        const TraceEv& e = g_trace_ring[i % kTraceN];
        if (e.what == nullptr) continue;
        std::fprintf(f, "  %10.1f %-20s v%p window %lld step %lld layer %lld aux %lld | seq %u flag %u A %u B %u\n",
                     (double) (t_last - e.t_ns) / 1000.0, e.what, e.who, (long long) e.window, (long long) e.step,
                     (long long) e.layer, (long long) e.aux, e.seq, e.flag, e.a, e.b);
    }
    if (trace_h_ == nullptr || g_ == nullptr) return;
    // the breadcrumbs: every stamp point the GPU passed in this window (ns of the GPU clock after the window's first)
    unsigned long long t0 = ~0ull;
    for (size_t i = 0; i < trace_n_; ++i) {
        const unsigned long long t = *(const volatile unsigned long long*) (trace_h_ + i);
        if (t != 0 && t < t0) t0 = t;
    }
    if (t0 == ~0ull) {
        std::fprintf(f, "strata verify trace: no GPU breadcrumb in this window (the GPU never started it)\n");
        return;
    }
    int64_t last_l = -1;
    for (int64_t l = 0; l <= g_->n_layers; ++l)
        for (int i = 0; i < kProfPer; ++i)
            for (int grp = 0; grp < 2; ++grp)
                if (trace_h_[(size_t) ((l * kProfPer + i) * 2 + grp)] != 0) last_l = l;
    std::fprintf(f, "strata verify trace: GPU breadcrumbs (us after the window's first), the GPU got as far as layer "
                    "%lld:\n", (long long) last_l);
    for (int64_t l = std::max<int64_t>(0, last_l - 2); l <= std::min<int64_t>(g_->n_layers, last_l + 1); ++l)
        for (int grp = 0; grp < 2; ++grp) {
            std::string line;
            char b[64];
            for (int i = 0; i < kProfPer; ++i) {
                const unsigned long long t = trace_h_[(size_t) ((l * kProfPer + i) * 2 + grp)];
                if (t == 0) continue;
                std::snprintf(b, sizeof b, " %s(%d)=%.1f", names[i], i, (double) (t - t0) / 1000.0);
                line += b;
            }
            if (!line.empty())
                std::fprintf(f, "  layer %lld group %d:%s\n", (long long) l, grp, line.c_str());
        }
    std::fflush(f);
}

void Verifier::diag(std::FILE* f) const {
    auto rd = [](const uint32_t* p) { return p ? *(const volatile uint32_t*) p : 0u; };
    // #251: outside a verify stage these are the LAST window's numbers (it finished), not the stalled work's
    const char* where = progress().where.load();
    const bool current = where != nullptr && std::strncmp(where, "verify window", 13) == 0;
    std::fprintf(f, "  verify window%s: %d tokens at position %lld, host at layer step %u; the GPU rang %u; flags: "
                    "served %u, plan (A) %u, copies (B) %u\n", current ? "" : " (last window, not the current stage)",
                 last_t_, (long long) last_pos0_, cur_layer_ + 1, rd(h_seq_), rd(h_flag_), rd(h_flagA_), rd(h_flagB_));
    trace_dump(f);   // #649: STRATA_VERIFY_TRACE=1 only
}


Verifier::~Verifier() {
    const Verifier* self = this;
    g_diag_verifier.compare_exchange_strong(self, nullptr);
    for (auto& slot : g_live) {
        Verifier* me = this;
        slot.compare_exchange_strong(me, nullptr);
    }
    if (cs_) strata::rt::stream_sync(cs_);
    if (sh_cs_) strata::rt::stream_sync(sh_cs_);
    if (pcie_cs_) strata::rt::stream_sync(pcie_cs_);
    if (pc_cs_) strata::rt::stream_sync(pc_cs_);
    if (bypass_loaded_) select_loop_bypass(false);
    for (auto& row : exec_)
        for (auto& e : row)
            if (e) strata::rt::graph_exec_destroy(e);
    for (auto& row : exec_nr_)
        for (auto& e : row)
            if (e) strata::rt::graph_exec_destroy(e);
    for (auto& row : exec_tree_)
        for (auto& e : row)
            if (e) strata::rt::graph_exec_destroy(e);
    for (auto& row : exec_tree_nr_)
        for (auto& e : row)
            if (e) strata::rt::graph_exec_destroy(e);
    if (commit_tree_exec_) strata::rt::graph_exec_destroy(commit_tree_exec_);
    for (size_t v = 0; v < cyc_graphs_.size(); ++v) {   // (the loaded visit's graphs are exec_ / exec_nr_ above)
        if ((int) v == cyc_loaded_) continue;
        for (auto* tab : {&cyc_graphs_[v].exec, &cyc_graphs_[v].exec_nr})
            for (auto& row : *tab)
                for (auto& e : row)
                    if (e) strata::rt::graph_exec_destroy(e);
    }
    for (auto* tab : {&bypass_graphs_.exec, &bypass_graphs_.exec_nr})
        for (auto& row : *tab)
            for (auto& e : row)
                if (e) strata::rt::graph_exec_destroy(e);
    if (commit_exec_) strata::rt::graph_exec_destroy(commit_exec_);
    if (bypass_commit_exec_) strata::rt::graph_exec_destroy(bypass_commit_exec_);
    for (auto& kv : exec_bm_)
        if (kv.second) strata::rt::graph_exec_destroy(kv.second);
    for (auto& kv : commit_bm_)
        if (kv.second) strata::rt::graph_exec_destroy(kv.second);
    for (auto& kv : single_slot_bm_)
        if (kv.second.exec) strata::rt::graph_exec_destroy(kv.second.exec);
    for (auto& kv : single_slot_commit_bm_)
        if (kv.second.exec) strata::rt::graph_exec_destroy(kv.second.exec);
    if (arena_b_) strata::rt::free(arena_b_);
    if (h_commitb_) strata::rt::free_host(h_commitb_);
    for (auto* m : {&save_bm_, &dcommit_bm_})
        for (auto& kv : *m)
            if (kv.second) strata::rt::graph_exec_destroy(kv.second);
    if (dc_arena_) strata::rt::free(dc_arena_);
    if (h_commitd_) strata::rt::free_host(h_commitd_);
    if (qcnt_) strata::rt::free(qcnt_);
    if (d_spec_) strata::rt::free(d_spec_);
    if (tap_file_) std::fclose(tap_file_);
    if (tap_dev_) strata::rt::free(tap_dev_);
    if (tap_scratch_) strata::rt::free(tap_scratch_);
    if (h_tap_) strata::rt::free_host(h_tap_);
    if (tap_ready_ev_) strata::rt::event_destroy(tap_ready_ev_);
    if (cs_ && cs_ != ext_stream_) strata::kernels::qsa_e12_decode_release_scratch(device_, cs_);
    if (side_) strata::kernels::qsa_e12_decode_release_scratch(device_, side_);
    for (strata::rt::Stream s : df_side_)
        if (s) strata::kernels::qsa_e12_decode_release_scratch(device_, s);
    if (tap_ev_) strata::rt::event_destroy(tap_ev_);
    if (tap_cs_) strata::rt::stream_destroy(tap_cs_);
    if (logit_bias_device_) strata::rt::free(logit_bias_device_);
    for (float* b : slot_bias_dev_) if (b) strata::rt::free(b);
    if (slot_hist_d_) strata::rt::free(slot_hist_d_);
    if (slot_hist_h_) strata::rt::free_host(slot_hist_h_);
    if (cs_ && cs_ != ext_stream_) strata::rt::stream_destroy(cs_);   // set_stream: the stage's stream, shared, not ours
    if (sh_cs_) strata::rt::stream_destroy(sh_cs_);
    if (pcie_cs_) strata::rt::stream_destroy(pcie_cs_);
    if (pcie_fork_) strata::rt::event_destroy(pcie_fork_);
    if (pcie_join_) strata::rt::event_destroy(pcie_join_);
    if (pc_cs_) strata::rt::stream_destroy(pc_cs_);
    if (ev_pc_fork_) strata::rt::event_destroy(ev_pc_fork_);
    if (ev_pc_join_) strata::rt::event_destroy(ev_pc_join_);
    if (copy_) { strata::rt::stream_sync(copy_); strata::rt::stream_destroy(copy_); }
    if (side_) strata::rt::stream_destroy(side_);
    if (side2_) strata::rt::stream_destroy(side2_);
    for (strata::rt::Event e : {mfork_, mjoin_, pfork_, pjoin_})
        if (e) strata::rt::event_destroy(e);
    if (commit_done_) strata::rt::event_destroy(commit_done_);
    if (ev_done_) strata::rt::event_destroy(ev_done_);
    if (ev_commit_) strata::rt::event_destroy(ev_commit_);
    if (prof_pin_) strata::rt::free_host(prof_pin_);
    if (ev_fork_) strata::rt::event_destroy(ev_fork_);
    if (ev_join_) strata::rt::event_destroy(ev_join_);
    for (strata::rt::Stream s : df_side_)
        if (s) strata::rt::stream_destroy(s);
    if (df_fork_) strata::rt::event_destroy(df_fork_);
    for (strata::rt::Event e : df_join_)
        if (e) strata::rt::event_destroy(e);
    if (arena_) strata::rt::free(arena_);
    if (d_host_alias_) strata::rt::free(d_host_alias_);
    if (skip_) strata::rt::free(skip_);
    if (slot_off_d_) strata::rt::free(slot_off_d_);
    if (mk_counters_) strata::rt::free(mk_counters_);
    if (hcount_d_) strata::rt::free(hcount_d_);
    void* hosts[] = {h_tok_, h_step_, h_pos_, h_commit_, h_tree_parent_, h_tree_anc_, h_tree_commit_, h_ple_, h_out_, h_x_, h_ids_, h_w_, h_seq_, h_flag_, h_ymiss_,
                     h_flagA_, h_plan_, h_flagB_, h_plan_err_, h_nf_, herr_h_, hdrop_h_, h_bal_, h_mk_stall_, h_dev_skip_, h_cd_omega_};
    for (void* h : hosts)
        if (h) strata::rt::free_host(h);
}

void Verifier::set_peer(strata::mixture_of_experts::PeerExpertTier* peer, int parity) {
    peer_ = peer;
    parity_ = parity;
    if (peer_ != nullptr && peer_->valid()) {
        device_pcie_fill_ = false;
        device_pcie_fill_solo_ = false;
        device_pcie_fill_batch_ = false;
    }
    if (peer_ != nullptr && peer_->valid() && peer_->autonomous()) {
        peer_autonomous_ = true;
        if (!all_resident_ && !always_publish_) {
            device_plan_ = true;
            if (skip_ == nullptr && device_ >= 0) {
                const OnDevice on_dev(device_);
                if (strata::rt::malloc((void**) &skip_, 64) == strata::rt::Ok) {
                    strata::rt::memset(skip_, 0, 64);
                }
            }
        }
    } else {
        peer_autonomous_ = false;
    }
}

int Verifier::tap_total() const {
    if (g_ == nullptr) return 0;
    return strata::core::tap_plan::total(tap_req_, (int) g_->n_layers);
}

bool Verifier::tapping_chain() const {
    if (g_ == nullptr || tap_req_.empty()) return false;
    int have = 0;
    for (const Verifier* v = this; v != nullptr; v = v->next_) {
        have += (int) v->tap_layers_.size();
        if (v->tap_layers_.size() > 0 && !v->tap_on_) return false;
        if (v->le_ >= g_->n_layers) break;
    }
    return have == tap_total();
}

bool Verifier::set_logit_bias(const std::vector<float>& bias, std::string& err) {
    if (next_ && !next_->set_logit_bias(bias, err)) return false;
    if (le_ >= 0 && le_ < g_->n_layers) return true;   // (the Metal window never sets le_: -1 = the last stage)
    const OnDevice on_device(device_);
    if (!bias.empty() && bias.size() != (size_t) n_vocab_) {
        err = "logit_bias vocabulary size mismatch"; return false;
    }
    if (bias != logit_bias_host_ && !bias.empty()) {
        const size_t bytes = bias.size() * sizeof(float);
        if ((!logit_bias_device_ && strata::rt::malloc((void**) &logit_bias_device_, bytes) != strata::rt::Ok) ||
            strata::rt::memcpy(logit_bias_device_, bias.data(), bytes, strata::rt::CopyHostToDevice) != strata::rt::Ok) {
            err = "cannot upload logit_bias"; return false;
        }
    }
    logit_bias_host_ = bias;
    sampling_.logit_bias = bias.empty() ? nullptr : logit_bias_device_;
    return true;
}

int Verifier::select_graph(int64_t pos0, int T, bool trace) const {
    if (!split_topk_at_) return select_long_on() && pos0 + T >= select_long_at();
    const int split = qsa_use_split_graph(split_topk_at_, pos0, T, has_active_tree());
    if (trace && trace_topk_split()) {
        static thread_local int last = -1;
        if (last != split) {
            std::fprintf(stderr, "strata verify: topk graph=%d pos0=%lld T=%d at=%lld\n",
                         split, (long long) pos0, T, (long long) split_topk_at_);
            last = split;
        }
    }
    return split;
}

bool Verifier::init(const WeightTable& wt, const ModelGeometry& g, SessionState& ss, const VerifyHits& hits,
                    const NativeHead* head, int max_t, std::string& err) {
    g_diag_verifier.store(this);
    diag_verify_fn().store(&diag_active_verifier);
    for (auto& slot : g_live) {
        Verifier* none = nullptr;
        if (slot.load() == this || slot.compare_exchange_strong(none, this)) break;
    }
    release_gpu_fn().store(&release_live_verifiers);
    release_gpu_within_fn().store(&release_live_verifiers_within);
    strata::rt::get_device(&device_);   // a layer split's stage on another GPU: its streams, graphs and buffers live there
    rr_stats_ = route_resident_cfg().stats_on(device_);   // STRATA_ROUTE_RESIDENT: this GPU's counters, outside graph capture
    strata::kernels::fused_gr_check();   // once per card: which bitwise-equal hyper-connection read runs there
    strata::kernels::fused_gr_persist_init();   // opt-in STRATA_HC_PERSIST=1 (HIP)
    wt_ = &wt;
    g_ = &g;
    ss_ = &ss;
    hits_ = hits;
    head_ = head;
    max_t_ = max_t;
    sampling_.greedy = true;      // a fresh verifier samples greedily until set_sampling says otherwise
    sampling_.temperature = 0.0f;
    // a window past kVerifyMaxT tokens runs as two token groups of at most kVerifyMaxT (record_window): the CPU experts
    // see one group at a time (and take a wider group as jobs of at most cpu::MAXT tokens)
    if (max_t < 2 || max_t > strata::kernels::kVerifyLongT) {
        err = "verify: the window must hold 2.." + std::to_string(strata::kernels::kVerifyLongT) + " tokens";
        return false;
    }
    if (hits.d_res == nullptr || hits.blob <= 0 || (hits.n_slots > 0 && hits.cache_base == nullptr)) {
        err = "verify: needs the profile-filled VRAM expert tier (--expert-profile and --expert-cache); with "
              "--expert-cache auto, no VRAM was left for it - the 'no VRAM is left for the expert cache' line above "
              "says how much is short and what makes room (a smaller --max-context, --kv q4_0, setup --draft-vocab en, "
              "images on the CPU)";
        return false;
    }
    std::string why;
    if (!layer_verify_compatible(why)) {
        err = "verify: " + why + " (the verify window reproduces the default native decode path)";
        return false;
    }
    if (!strata::kernels::fused_gr_supported(g.n_embd, g.hc, g.hc_lr) || ss.k != (int) strata::core::kCompiledGeometry.n_expert_used || g.ssm_state_size != 128 ||
        g.ssm_d_conv != 4) {
        err = "verify: geometry differs from the artifact's";
        return false;
    }
    if (le_ < 0) le_ = g.n_layers;
    if (lb_ < 0 || lb_ >= le_ || le_ > g.n_layers || (lb_ > 0 && hand_in_ == nullptr) ||
        (le_ < g.n_layers && hand_out_ == nullptr)) {
        err = "verify: the stage's layer range or its hand-off buffers are wrong";
        return false;
    }
    if (cyclic()) {
        bool ok_c = !cyc_visits_.empty() && cyc_out_.size() == cyc_visits_.size();
        for (size_t j = 0; ok_c && j < cyc_visits_.size(); ++j) {
            const auto& v = cyc_visits_[j];
            ok_c = !v.steps.empty() && (v.embed || cyc_hand_in_ != nullptr) && (v.head || cyc_out_[j] != nullptr);
            for (const auto& s : v.steps) ok_c = ok_c && s.layer >= lb_ && s.layer < le_;
        }
        if (!ok_c) { err = "verify: the cyclic split's visits or their hand-off buffers are wrong"; return false; }
    }
    const WeightRef* wo = wt.find("output.weight");
    if (wo == nullptr) { err = "verify: output.weight is missing"; return false; }
    n_vocab_ = wo->ne1;

    const strata::kernels::QsaShapes s = shapes_of(g);
    cap_ = strata::kernels::qsa_selection_width(strata::kernels::kTopkMaxCells, s);
    max_blocks_ = ss.qsa_states[ss.qsa_primary()].max_cells / s.idx_block + 2;
    // Shared split scratch is only used by the single-stage, linear verifier.
    split_topk_at_ = 0;
    if (lb_ == 0 && le_ == g.n_layers && !hand_in_ && !hand_out_ && !next_ &&
        strata::kernels::qsa_split_capacity(max_blocks_)) {
        if (!cyclic() && !strata::kernels::loop_adapter().loaded())
            split_topk_at_ = adaptive_split_topk_at(device_, ss.qsa_states[ss.qsa_primary()].max_cells);
    }
    attn_scratch_floats_ = (int64_t) strata::kernels::qsa_decode_attn_scratch_floats(cap_, s);

    const uint64_t T = (uint64_t) max_t, N = (uint64_t) g.n_embd, HC = (uint64_t) g.hc, K = (uint64_t) ss.k;
    const uint64_t C = (uint64_t) g.ssm_conv_channels, ZV = (uint64_t) g.ssm_value_dim, HV = (uint64_t) g.ssm_v_heads;
    const uint64_t NH = (uint64_t) g.n_head, HD = (uint64_t) g.head_dim, NKV = (uint64_t) g.n_head_kv;
    const uint64_t IQ = (uint64_t) g.idx_q_heads, ID = (uint64_t) g.idx_key_dim;
    const uint64_t nG = (uint64_t) (g.n_gdn_layers() + strata::kernels::loop_extra_gdn_slots(0, g.n_layers, g.qsa_interval));
    const uint64_t nQ = (uint64_t) (g.n_qsa_layers() + strata::kernels::loop_extra_qsa_slots(0, g.n_layers, g.qsa_interval));
    const uint64_t HS = (uint64_t) strata::kernels::NG_HIST * strata::kernels::NG_HC_DIM;
    const uint64_t TS = (uint64_t) (s.idx_block - 1) * ID;
    const int max_in = (int) std::max<uint64_t>(std::max<uint64_t>(N, ZV), NH * HD);

    // ---- mapped staging
    bool ok = mapped(T * 4, (void**) &h_tok_, (void**) &m_tok_) &&
              mapped(T * strata::kernels::kStepCount * 4, (void**) &h_step_, (void**) &m_step_) &&
              mapped(T * (NH + NKV + IQ) * 4, (void**) &h_pos_, (void**) &m_pos_) &&
              mapped((2 + T) * 4 + 16, (void**) &h_commit_, (void**) &m_commit_) &&
              mapped(2 * kTreeCap * 4, (void**) &h_tree_parent_, (void**) &m_tree_parent_) &&
              mapped(kTreeCap * 4, (void**) &h_tree_anc_, (void**) &m_tree_anc_) &&
              mapped(64 * 4, (void**) &h_tree_commit_, (void**) &m_tree_commit_) &&
              mapped(T * N * 4, (void**) &h_ple_, (void**) &m_ple_) &&
              mapped(T * 4 + 16, (void**) &h_out_, (void**) &m_out_) &&
              mapped((size_t) strata::kernels::kVerifyLongT * strata::kernels::kNonfiniteBlocks * 4, (void**) &h_nf_,
                     (void**) &m_nf_) &&
              mapped(T * N * 4, (void**) &h_x_, (void**) &m_x_) &&
              mapped(T * K * 4, (void**) &h_ids_, (void**) &m_ids_) &&
              mapped(T * K * 4, (void**) &h_w_, (void**) &m_w_) &&
              mapped(64, (void**) &h_seq_, (void**) &m_seq_) &&
              mapped(64, (void**) &h_flag_, (void**) &m_flag_) &&
              mapped(64, (void**) &h_flagA_, (void**) &m_flagA_) &&
              mapped(64, (void**) &h_flagB_, (void**) &m_flagB_) &&
              mapped(64, (void**) &h_plan_err_, (void**) &m_plan_err_) &&
              mapped(64, (void**) &h_mk_stall_, (void**) &m_mk_stall_) &&
              mapped(T * K * N * 4, (void**) &h_ymiss_, (void**) &m_ymiss_);
    if (ok && strata::kernels::loop_adapter().loaded()) {
        const size_t cd_cap = ((size_t) T + 3u) & ~3u;   // copy_from_mapped copies multiples of 4 floats
        ok = mapped(cd_cap * 4, (void**) &h_cd_omega_, (void**) &m_cd_omega_);
        if (ok && h_cd_omega_ != nullptr) std::memset(h_cd_omega_, 0, cd_cap * 4);
    }
    if (!ok) { err = "verify: mapped staging allocation failed " + strata::core::pin_exhausted_hint(); return false; }
    if (h_mk_stall_ != nullptr) *h_mk_stall_ = 0u;
    if (g_megakernel() && mk_counters_ == nullptr) mk_counters_ = strata::kernels::mk_counters_alloc();
    // DFlash2 taps: set_taps (the drafter) or STRATA_TAP_FILE (the research dump); off, and nothing is allocated or captured, otherwise
    const char* tap_path = std::getenv("STRATA_TAP_FILE");
    if (tap_path != nullptr && tap_path[0] == '\0') tap_path = nullptr;
    // A layer split's stage taps the requested layers inside its own range [lb_, le_) into its own buffer [max_t][its taps][n_embd];
    // gather_taps() lands every stage's rows on the drafter's card.  The research dump (STRATA_TAP_FILE) needs the whole model in one verifier.
    const bool tap_whole = lb_ == 0 && le_ == g.n_layers;
    // on a layer split the research dump rides the drafter's mechanism - each stage keeps the requested layers of its
    // own range (tap_req_, as set_taps would), and the first stage owns the file and gathers the chain's rows to the host.
    // Not when a drafter already claimed the taps (tap_req_ set): its layers are its own.
    const char* tap_split_path = nullptr;
    if (!tap_whole) {
        if (tap_path != nullptr && tap_req_.empty()) {
            const char* tl = std::getenv("STRATA_TAP_LAYERS");
            std::string list = tl != nullptr && tl[0] != '\0' ? tl : "5,15,25,35,45";
            for (size_t i = 0; i < list.size();) {
                const size_t j = list.find(',', i);
                const int l = std::atoi(list.substr(i, j == std::string::npos ? std::string::npos : j - i).c_str());
                if (l >= 0 && l < g.n_layers - 1) tap_req_.push_back(l);
                if (j == std::string::npos) break;
                i = j + 1;
            }
            std::sort(tap_req_.begin(), tap_req_.end());
            tap_req_.erase(std::unique(tap_req_.begin(), tap_req_.end()), tap_req_.end());
            if (lb_ == 0 && !tap_req_.empty()) tap_split_path = tap_path;
            if (lb_ == 0 && tap_req_.empty())
                std::fprintf(stderr, "strata: STRATA_TAP_FILE ignored: STRATA_TAP_LAYERS names no layer in 0..%d\n", g.n_layers - 2);
        } else if (tap_path != nullptr && lb_ == 0) {
            std::fprintf(stderr, "strata: STRATA_TAP_FILE ignored: the drafter owns this layer split's taps\n");
        }
        tap_path = nullptr;
    }
    if (tap_path != nullptr || !tap_req_.empty()) {
        tap_layers_.clear();
        const auto style = tap_block_ ? strata::core::tap_plan::Style::BlockInput : strata::core::tap_plan::Style::Output;
        if (tap_path == nullptr) {
            tap_layers_ = strata::core::tap_plan::stage_layers(tap_req_, style, (int) lb_, (int) le_, (int) g.n_layers);
        } else {
            const char* tl = std::getenv("STRATA_TAP_LAYERS");
            std::string list = tl != nullptr && tl[0] != '\0' ? tl : "5,15,25,35,45";
            for (size_t i = 0; i < list.size();) {
                const size_t j = list.find(',', i);
                const int l = std::atoi(list.substr(i, j == std::string::npos ? std::string::npos : j - i).c_str());
                if (l >= 0 && l < g.n_layers - 1) tap_layers_.push_back(l);
                if (j == std::string::npos) break;
                i = j + 1;
            }
        }
        tap_slot_.assign((size_t) g.n_layers, -1);
        for (size_t i = 0; i < tap_layers_.size(); ++i) tap_slot_[(size_t) tap_layers_[i]] = (int) i;
        const size_t nt = tap_layers_.size();
        if (nt == 0 && tap_path == nullptr) {
            // a stage that holds none of the tapped layers: nothing to keep, nothing captured
        } else
        if (nt == 0 || strata::rt::malloc((void**) &tap_dev_, (size_t) T * nt * N * 4) != strata::rt::Ok ||
            (tap_path != nullptr && (strata::rt::malloc((void**) &tap_scratch_, (size_t) HC * N * 4) != strata::rt::Ok ||
                                     !mapped((size_t) T * nt * N * 4, (void**) &h_tap_, (void**) &m_tap_)))) {
            err = "verify: the DFlash2 tap buffers could not be allocated";
            return false;
        }
        if (tap_path != nullptr) {
            tap_file_ = std::fopen(tap_path, "wb");
            if (tap_file_ == nullptr) { err = std::string("verify: cannot write STRATA_TAP_FILE ") + tap_path; return false; }
            const int32_t hdr[4] = {0x50415453 /* 'STAP' */, 1, (int32_t) N, (int32_t) nt};
            std::fwrite(hdr, sizeof hdr, 1, tap_file_);
            for (int l : tap_layers_) { const int32_t v = l; std::fwrite(&v, sizeof v, 1, tap_file_); }
            std::fprintf(stderr, "strata: STRATA_TAP_FILE %s: %zu taps of %lld floats per row\n", tap_path, nt, (long long) N);
        }
        tap_on_ = true;
    }
    if (tap_split_path != nullptr) {
        const size_t nt_all = (size_t) tap_total();
        tap_file_ = std::fopen(tap_split_path, "wb");
        if (tap_file_ == nullptr) { err = std::string("verify: cannot write STRATA_TAP_FILE ") + tap_split_path; return false; }
        const int32_t hdr[4] = {0x50415453 /* 'STAP' */, 1, (int32_t) N, (int32_t) nt_all};
        std::fwrite(hdr, sizeof hdr, 1, tap_file_);
        for (int l : tap_req_) { const int32_t v = l; std::fwrite(&v, sizeof v, 1, tap_file_); }
        tap_split_host_.assign((size_t) T * nt_all * (size_t) N, 0.0f);
        tap_split_ = true;
        std::fprintf(stderr, "strata: STRATA_TAP_FILE %s: %zu taps of %lld floats per row (layer split: gathered from every stage)\n", tap_split_path, nt_all, (long long) N);
    }
    if (bal_ != nullptr) {   // set_pcie_balance: four stamp words per (step, group)
        const size_t bal_n = std::max<size_t>((size_t) g.n_layers,
                                              strata::kernels::build_loop_schedule(g.n_layers, g.qsa_interval, lb_, le_).size());
        if (!mapped(bal_n * 2 * 4 * 8, (void**) &h_bal_, (void**) &m_bal_)) {
            err = "verify: mapped balance stamps allocation failed";
            return false;
        }
        bal_p_.assign(bal_n * 2, 0.0);
        bal_nc_.assign(bal_n * 2, 0);
        bal_np_.assign(bal_n * 2, 0);
        bal_ok_.assign(bal_n * 2, 0);
        bal_->on = true;
    }
    // the GPU plan: counts(4) | start(cap+1) | dst(cap) | tok(cap) | pad | ptr(cap u64) | ptr2(cap u64) | start2(cap+1)
    // | pad | dst2(staging_blobs_ u64)
    {
        staging_blobs_ = (strata::core::kqp_spill_enabled() && strata::core::kqp_spill_exact()) ? 64 : kStagingBlobs;
        const int64_t cap = (int64_t) (T * K);
        const int64_t i32 = 4 + (cap + 1) + cap + cap;
        const int64_t ptr_off = (i32 + 1) & ~1ll;
        dst2_off_ = (ptr_off + 4 * cap + (cap + 1) + 1 + 1) & ~1ll;
        plan_i32_ = dst2_off_ + 2 * staging_blobs_;
        if (!mapped((size_t) plan_i32_ * 4 * 2 + 64, (void**) &h_plan_, (void**) &m_plan_)) {
            err = "verify: mapped plan allocation failed " + strata::core::pin_exhausted_hint();
            return false;
        }
        sink_.counts = h_plan_;
        sink_.start = h_plan_ + 4;
        sink_.dst = sink_.start + cap + 1;
        sink_.tok = sink_.dst + cap;
        sink_.ptr = (unsigned long long*) (h_plan_ + ptr_off);
        sink_.ptr2 = sink_.ptr + cap;
        sink_.start2 = h_plan_ + ptr_off + 4 * cap;
        sink_.dst2 = (unsigned long long*) (h_plan_ + dst2_off_);
        sink_.cap = cap;
        sink_.publish = &Verifier::publish_plan;
        sink_.fetch = &Verifier::fetch_dma;
        sink_.ctx = this;
    }

    // APR: the rotated copy of the expert input (nat_xr_, T x N floats) only where a layer's gate/up is
    // Hadamard-folded; its one reader is that layer's f.had_gu branch in the expert-input step below
    bool had_gu_any = false;
    {
        const auto& lay = strata::kernels::cpu::expert_layout();
        for (size_t l = 0; lay.native && l < lay.fmt.size(); ++l) had_gu_any = had_gu_any || lay.fmt[l].had_gu;
    }
    // ---- the device arena: the same sequence counted, then carved
    const bool pf_alias_v = strata::core::pf_alias_enabled();
    const bool head_union = strata::core::pf_alias_verify_head_union(pf_alias_v);
    auto carve = [&](Bump& b) {
        auto carve_layer_scratch = [&](Bump& ls) {
            y_ = ls.take<float>(T * ZV);
            qfull_ = ls.take<float>(T * NH * 2 * HD); qcur_ = ls.take<float>(T * NH * HD);
            kcur_ = ls.take<float>(T * NKV * HD); vcur_ = ls.take<float>(T * NKV * HD);
            qidx_ = ls.take<float>(T * IQ * ID);
            scores_ = ls.take<float>(T * (uint64_t) max_blocks_); sel_ = ls.take<int32_t>(T * (uint64_t) cap_);
            const uint64_t topk_nq = std::max<uint64_t>(T, (uint64_t) strata::kernels::kVerifyLongT);
            if (select_long_on() && strata::kernels::qsa_topk_multi_scratch_ints((int64_t) topk_nq) > 0)   // STRATA_SELECT_LONG only
                topk_scratch_ = ls.take<int32_t>((uint64_t) strata::kernels::qsa_topk_multi_scratch_ints((int64_t) topk_nq));
            attn_ = ls.take<float>(T * NH * HD); attn32_ = ls.take<float>(T * NH * HD);
            attn_scratch_ = ls.take<float>(T * (uint64_t) attn_scratch_floats_);
            logits_ = ls.take<float>(T * (uint64_t) g.n_expert); w_ = ls.take<float>(T * K); ids_ = ls.take<int32_t>(T * K);
            shared_ = ls.take<float>(T * N); parts_ = ls.take<float>(T * K * N); hit_out_ = ls.take<float>(T * K * N);
            hit_slot_ = ls.take<int32_t>(T * K); hit_dst_ = ls.take<int32_t>(T * K); hit_count_ = ls.take<int32_t>(4);
            hit_xq_ = ls.take<uint8_t>(T * (N / 32) * 34); hit_xs_ = ls.take<float>(T * (N / 32));
            nat_xq_ = ls.take<uint8_t>(T * (N / 32) * 36);
            nat_xr_ = had_gu_any ? ls.take<float>(T * N) : nullptr;
            hit_scratch_ = ls.take<uint8_t>(std::max<uint64_t>(
                strata::kernels::moe_hit_grouped_scratch_bytes((int64_t) (T * K), g.n_embd, g.n_ff),
                strata::kernels::native_expert_scratch_bytes((int64_t) (T * K), g.n_ff)));
            sh_bf16_ = ls.take<uint16_t>(T * N); sh_gate_ = ls.take<float>(T * (uint64_t) g.n_ff);
            sh_up_ = ls.take<float>(T * (uint64_t) g.n_ff); sh_g_ = ls.take<float>(T + 4);
            ple_key_ = ls.take<float>(T * (uint64_t) strata::kernels::NG_HC_DIM); ple_val_ = ls.take<float>(T * N);
        };
        tok_ = b.take<int32_t>(T); step_ = b.take<int32_t>(T * strata::kernels::kStepCount);
        pos_ = b.take<int32_t>(T * (NH + NKV + IQ)); commit_ = b.take<int32_t>(2 + T);
        ple_ = b.take<float>(T * N); emb_ = b.take<float>(T * N); R_ = b.take<float>(T * HC * N);
        if (const auto& la = strata::kernels::loop_adapter(); la.loaded()) {
            R_anchor_ = b.take<float>(T * HC * N);
            R_mprev_ = b.take<float>(T * HC * N);
            R_m0_ = la.needs_separate_m0() ? b.take<float>(T * HC * N) : (la.dual_coda ? nullptr : R_mprev_);
            ab_alpha_ = b.take<float>(T * HV);
            ab_beta_ = b.take<float>(T * HV);
            cd_omega_ = b.take<float>(((uint64_t) T + 3ull) & ~3ull);
        }
        mixed_ = b.take<float>(T * N); bo_ = b.take<float>(T * N);
        inj_ = b.take<float>(T * HC); inj2_ = b.take<float>(T * HC);
        lo_ = b.take<float>(T * (uint64_t) g.hc_lr); rs_ = b.take<float>(T * HC); xn_ = b.take<float>(T * HC * N);
        // the q8_1 activations of one token group (or one column chunk of the head): at most kVerifyMaxT columns
        const int qcols = (int) std::min<uint64_t>(T, (uint64_t) strata::kernels::kVerifyMaxT);
        xq_ = b.take<uint8_t>(strata::kernels::native_q8_1_bytes(max_in, qcols));
        sh_xq_ = b.take<uint8_t>(strata::kernels::native_q8_1_bytes(max_in, qcols));
        xil_ = b.take<uint8_t>(strata::kernels::native_q8_1_il_bytes(max_in, std::max(4, qcols)));   // 147-verify: 5-8 columns too
        qkv_L_ = b.take<float>(nG * T * C); h_L_ = b.take<float>(nG * T * C);
        gate_L_ = b.take<float>(nG * T * HV); beta_L_ = b.take<float>(nG * T * HV);
        z_ = b.take<float>(T * ZV);
        if (!head_union) y_ = b.take<float>(T * ZV);
        y_dummy_ = b.take<float>(T * ZV);
        if (!head_union) {
            qfull_ = b.take<float>(T * NH * 2 * HD); qcur_ = b.take<float>(T * NH * HD);
            kcur_ = b.take<float>(T * NKV * HD); vcur_ = b.take<float>(T * NKV * HD);
        }
        idx_raw_L_ = b.take<float>(nQ * T * ID);
        if (!head_union) {
            qidx_ = b.take<float>(T * IQ * ID);
            scores_ = b.take<float>(T * (uint64_t) max_blocks_); sel_ = b.take<int32_t>(T * (uint64_t) cap_);
            const uint64_t topk_nq = std::max<uint64_t>(T, (uint64_t) strata::kernels::kVerifyLongT);
            if (select_long_on() && strata::kernels::qsa_topk_multi_scratch_ints((int64_t) topk_nq) > 0)   // STRATA_SELECT_LONG only
                topk_scratch_ = b.take<int32_t>((uint64_t) strata::kernels::qsa_topk_multi_scratch_ints((int64_t) topk_nq));
            attn_ = b.take<float>(T * NH * HD); attn32_ = b.take<float>(T * NH * HD);
            attn_scratch_ = b.take<float>(T * (uint64_t) attn_scratch_floats_);
        }
        tail_snap_ = b.take<float>(nQ * TS);
        if (!head_union) {
            logits_ = b.take<float>(T * (uint64_t) g.n_expert); w_ = b.take<float>(T * K); ids_ = b.take<int32_t>(T * K);
            shared_ = b.take<float>(T * N); parts_ = b.take<float>(T * K * N); hit_out_ = b.take<float>(T * K * N);
            hit_slot_ = b.take<int32_t>(T * K); hit_dst_ = b.take<int32_t>(T * K); hit_count_ = b.take<int32_t>(4);
        }
        plan_ = b.take<int32_t>(2 * ((uint64_t) plan_i32_ + 16));
        // refresh_ar() can switch to misses after a prompt loan, shrink or swap.
        // Reserve their slots before serving, even when every expert starts in VRAM.
        staging_ = b.take<uint8_t>(pf_alias_verify_staging_bytes(staging_blobs_, strata::kernels::cpu::expert_layout().max_blob));
        if (!head_union) {
            hit_xq_ = b.take<uint8_t>(T * (N / 32) * 34); hit_xs_ = b.take<float>(T * (N / 32));
            nat_xq_ = b.take<uint8_t>(T * (N / 32) * 36);
            nat_xr_ = had_gu_any ? b.take<float>(T * N) : nullptr;
            hit_scratch_ = b.take<uint8_t>(std::max<uint64_t>(
                strata::kernels::moe_hit_grouped_scratch_bytes((int64_t) (T * K), g.n_embd, g.n_ff),
                strata::kernels::native_expert_scratch_bytes((int64_t) (T * K), g.n_ff)));
        }
        head_mixed_ = b.take<float>(T * N); head_inj_ = b.take<float>(HC);
        if (!head_union) {
            sh_bf16_ = b.take<uint16_t>(T * N); sh_gate_ = b.take<float>(T * (uint64_t) g.n_ff);
            sh_up_ = b.take<float>(T * (uint64_t) g.n_ff); sh_g_ = b.take<float>(T + 4);
            head_logits_ = b.take<float>(T * (uint64_t) n_vocab_);
        }
        arg_scratch_ = b.take<uint8_t>(strata::kernels::argmax_rows_scratch_bytes((int) T));
        one_ = b.take<int32_t>(4);
        d_tree_parent_ = b.take<int32_t>(2 * kTreeCap);
        d_tree_anc_ = b.take<uint32_t>(kTreeCap);
        step_tree_attn_ = b.take<int32_t>(kTreeCap * strata::kernels::kStepCount);
        d_tree_commit_ = b.take<int32_t>(64);
        hist_snap_ = b.take<float>(T * HS);
        if (head_union) {
            // STRATA_PF_ALIAS=1: union non-commit per-layer scratch (Phase A) against head_logits_ (Phase B).
            // All commit-live buffers (qkv_L_, h_L_, gate_L_, beta_L_, idx_raw_L_, tail_snap_, hist_snap_,
            // y_dummy_, z_, commit_) and all final-head inputs stay strictly outside this region.
            Bump cnt_a;
            carve_layer_scratch(cnt_a);
            const uint64_t hl_bytes = T * (uint64_t) n_vocab_ * sizeof(float);
            const uint64_t u_bytes = strata::core::pf_alias_verify_union_bytes(cnt_a.used, hl_bytes);
            uint8_t* u_base = b.take<uint8_t>(u_bytes);
            Bump ba{u_base, 0};
            carve_layer_scratch(ba);
            head_logits_ = reinterpret_cast<float*>(u_base);
        } else {
            ple_key_ = b.take<float>(T * (uint64_t) strata::kernels::NG_HC_DIM); ple_val_ = b.take<float>(T * N);
        }
    };
    Bump count;
    carve(count);
    if (strata::rt::malloc(&arena_, count.used) != strata::rt::Ok) {
        err = "verify: the device arena (" + std::to_string(count.used >> 20) + " MiB) does not fit";
        return false;
    }
    strata::rt::memset(arena_, 0, count.used);
    if (hflag_out_d_ != nullptr && hcount_d_ == nullptr) {   // the overlapped split's hand-off counter
        if (strata::rt::malloc((void**) &hcount_d_, 64) != strata::rt::Ok) { err = "verify: hand-off counter allocation failed"; return false; }
        strata::rt::memset(hcount_d_, 0, 64);
        if (!mapped(64, (void**) &hdrop_h_, (void**) &hdrop_d_)) { err = "verify: hand-off test word allocation failed"; return false; }
    }
    if (hflag_in_d_ != nullptr && herr_h_ == nullptr &&
        !mapped(64, (void**) &herr_h_, (void**) &herr_d_)) { err = "verify: hand-off error word allocation failed"; return false; }
    if (g_trace && trace_h_ == nullptr) {   // #649: the breadcrumbs, mapped so they read while the GPU hangs
        trace_n_ = (size_t) (g.n_layers + 1) * kProfPer * 2;
        if (!mapped(trace_n_ * 8, (void**) &trace_h_, (void**) &trace_m_)) {
            (void) strata::rt::last_error();
            trace_h_ = trace_m_ = nullptr;
            trace_n_ = 0;
        }
        std::fprintf(stderr, "strata verify trace (#649): on\n");
    }
    prof_on_ = std::getenv("STRATA_VERIFY_PROFILE") != nullptr;
    if (const char* rs = std::getenv("STRATA_ROUTE_STATS"); rs != nullptr && rs[0] == '1') {
        const size_t nrs = (size_t) 17 * (size_t) g.n_layers * 16;   // [T 0..16][layer][row 0..15]
        if (strata::rt::malloc((void**) &rs_dev_, nrs * 8) == strata::rt::Ok) {
            strata::rt::memset(rs_dev_, 0, nrs * 8);
            rs_on_ = true;
        } else {
            rs_dev_ = nullptr;
            strata::rt::last_error();
        }
    }
    if (prof_on_) {
        const size_t np = (size_t) g.n_layers * kProfPer + 4;
        if (strata::rt::malloc((void**) &prof_, np * 8) != strata::rt::Ok) { prof_on_ = false; prof_ = nullptr; strata::rt::last_error(); }
        else { strata::rt::memset(prof_, 0, np * 8); prof_h_.assign(np, 0); }
    }
    Bump real;
    real.base = (uint8_t*) arena_;
    carve(real);
    {
        const int32_t one = 1;
        if (strata::rt::memcpy(one_, &one, sizeof one, strata::rt::CopyHostToDevice) != strata::rt::Ok) {
            err = "verify: the arena could not be set";
            return false;
        }
    }
    {   // APR (prism.hadamard, hadamard.txt): the sign vectors on this device, before any graph capture
        had_sx_ = strata::kernels::hadamard_device_signs(strata::kernels::cpu::hadamard_signs((int) g.n_embd), (int) g.n_embd);
        had_sh_ = strata::kernels::hadamard_device_signs(strata::kernels::cpu::hadamard_signs((int) g.n_ff), (int) g.n_ff);
    }
    sink_.staging = (unsigned long long) staging_;
    sink_.staging_cap = staging_blobs_;
    if (pf_alias_v) {
        std::fprintf(stderr, "strata verify: STRATA_PF_ALIAS=1 on (head_union=%d, arena=%.1f MiB)\n",
                     (int) head_union, (double) count.used / 1048576.0);
    }
    (void) TS;
    // STRATA_GRAPH_PRIO=1 (opt-in): the window's streams carry priorities that their captured kernel
    // nodes keep (the window graph is instantiated with cudaGraphInstantiateFlagUseNodePriority): the GDN gates / QSA
    // indexer branch (side_) at the device's highest, cs_ and side2_ in the middle, the shared expert (sh_cs_) at the
    // lowest (= the default).  The indexer chain's 1-block kernels are then dispatched ahead of the q GEMV's queued
    // blocks, and the shared expert behind the experts.  Unset: every stream at the default priority, as before.
    int gp_lo = 0, gp_hi = 0;
    const bool gprio = false;   // (HIP: the default priority, as make_stream's below)
    const int gp_mid = gprio ? (gp_lo + gp_hi) / 2 : 0;
    if (gprio) std::fprintf(stderr, "strata verify: STRATA_GRAPH_PRIO: stream priorities side %d, cs / side2 %d, shared expert %d\n",
                            gp_hi, gp_mid, gp_lo);
    // STRATA_PIPED_CONCURRENT=1 (opt-in): a prompt can run on the same GPU while the batch windows run, so the windows'
    // streams get the device's highest priority (HIP: the default priority, as the drafter's)
    auto make_stream = [&](strata::rt::Stream* s, int gp = 0) -> strata::rt::Error {
        (void) gp;
        return strata::rt::stream_create(s, strata::rt::StreamNonBlocking);
    };
    bool copy_made = false;
    if (!copy_made && make_stream(&copy_) != strata::rt::Ok) {
        err = "verify: copy stream create failed";
        return false;
    }
    if (ext_stream_ != nullptr) cs_ = ext_stream_;   // set_stream (pipelined windows): the stage's shared stream
    else if (make_stream(&cs_, gp_mid) != strata::rt::Ok) cs_ = nullptr;
    if (cs_ == nullptr || make_stream(&sh_cs_, gp_lo) != strata::rt::Ok) {
        err = "verify: stream create failed";
        return false;
    }
    if (strata::rt::event_create_with_flags(&commit_done_, strata::rt::EventDisableTiming) != strata::rt::Ok ||
        strata::rt::event_create_with_flags(&ev_fork_, strata::rt::EventDisableTiming) != strata::rt::Ok ||
        strata::rt::event_create_with_flags(&ev_join_, strata::rt::EventDisableTiming) != strata::rt::Ok) {
        err = "verify: event create failed";
        return false;
    }
    if (const char* v = std::getenv("STRATA_PCIE_SIDE"); v != nullptr && v[0] == '1') {
        if (make_stream(&pc_cs_, gp_mid) != strata::rt::Ok ||
            strata::rt::event_create_with_flags(&ev_pc_fork_, strata::rt::EventDisableTiming) != strata::rt::Ok ||
            strata::rt::event_create_with_flags(&ev_pc_join_, strata::rt::EventDisableTiming) != strata::rt::Ok) {
            err = "verify: PCIe side stream create failed";
            return false;
        }
    }
    {   // STRATA_DF_BRANCH=1 (opt-in): the mixer's side branches.  Off by default: on Linux (open modules, GSP) a
        // stage's window with the branches stopped inside its graph when an NVML query (nvidia-smi) came between
        // requests (2x RTX 3090 and 2x RTX 2080 Ti, #905); never seen on Windows.  0 / unset: one stream, as before
        const char* v = std::getenv("STRATA_DF_BRANCH");
        df_branch_ = v != nullptr && std::atoi(v) != 0;
        if (df_branch_ && df_fork_ == nullptr) {
            bool okb = strata::rt::event_create_with_flags(&df_fork_, strata::rt::EventDisableTiming) == strata::rt::Ok;
            for (int i = 0; i < 2 && okb; ++i)
                okb = ((green_ != nullptr && green_->active()) ? make_stream(&df_side_[i], 0) : strata::rt::stream_create(&df_side_[i], strata::rt::StreamNonBlocking)) == strata::rt::Ok &&
                      strata::rt::event_create_with_flags(&df_join_[i], strata::rt::EventDisableTiming) == strata::rt::Ok;
            if (!okb) { strata::rt::last_error(); df_branch_ = false; }
        }
    }
    {   // STRATA_PCIE_FETCH_OVERLAP=1 (opt-in, default off): side stream + events for overlapping low-CTA
        // fetch_blobs + rebase_ptrs with grouped(VRAM hits) under pcie_mode == 2.
        pcie_fetch_overlap_ = strata::core::pcie_fetch_overlap_env_on(std::getenv("STRATA_PCIE_FETCH_OVERLAP"));
        if (pcie_fetch_overlap_ && pcie_cs_ == nullptr) {
            const bool made =
                make_stream(&pcie_cs_, gp_hi) == strata::rt::Ok &&
                strata::rt::event_create_with_flags(&pcie_fork_, strata::rt::EventDisableTiming) == strata::rt::Ok &&
                strata::rt::event_create_with_flags(&pcie_join_, strata::rt::EventDisableTiming) == strata::rt::Ok;
            if (!made) {
                strata::rt::last_error();
                if (pcie_cs_) { strata::rt::stream_destroy(pcie_cs_); pcie_cs_ = nullptr; }
                if (pcie_fork_) { strata::rt::event_destroy(pcie_fork_); pcie_fork_ = nullptr; }
                if (pcie_join_) { strata::rt::event_destroy(pcie_join_); pcie_join_ = nullptr; }
                pcie_fetch_overlap_ = false;
            }
        }
    }
    // Check whether 100% of experts across [lb_, le_) are resident in this stage's VRAM cache.
    // When true, every layer plans on device and writes directly into parts_ without any CPU doorbells,
    // wait_flag_ge spins, PCIe empty launches, or moe_hit_add copies.
    all_resident_ = false;
    ar_off_ = false;
    h_res_ = hits.h_res;
    if (hits.h_res == nullptr || hits.d_res == nullptr || hits.cache_base == nullptr)
        strata::dispatch::note("init: all-resident graph declined: no expert table on this device (no cache, or no residency map)");
    if (h_plan_err_ != nullptr) *(volatile uint32_t*) h_plan_err_ = 0;
    if (hits.h_res != nullptr && hits.d_res != nullptr && hits.cache_base != nullptr) {
        const char* v_ar = std::getenv("STRATA_VERIFY_ALL_RESIDENT");
        if (v_ar == nullptr || std::atoi(v_ar) != 0) {
            bool all_ok = true;
            for (int64_t l = lb_; l < le_ && all_ok; ++l) {
                for (int64_t e = 0; e < g.n_expert; ++e) {
                    if (hits.h_res[l * g.n_expert + e] < 0) {
                        all_ok = false;
                        break;
                    }
                }
            }
            all_resident_ = all_ok;
            if (all_ok) strata::dispatch::note("init: all-resident graph selected (every expert of this stage is in VRAM)");
            else strata::dispatch::note("init: all-resident graph declined: some expert is not resident (doorbell graph with CPU / PCIe experts)");
        } else
            strata::dispatch::note("init: all-resident graph declined: STRATA_VERIFY_ALL_RESIDENT=0");
    }
    if (g_side_mixer() > 0 &&
        (((gprio || (green_ != nullptr && green_->active())) ? make_stream(&side_, gp_hi) : strata::rt::stream_create(&side_, strata::rt::StreamNonBlocking)) != strata::rt::Ok ||
        strata::rt::event_create_with_flags(&mfork_, strata::rt::EventDisableTiming) != strata::rt::Ok ||
        strata::rt::event_create_with_flags(&mjoin_, strata::rt::EventDisableTiming) != strata::rt::Ok ||
        ((gprio || (green_ != nullptr && green_->active())) ? make_stream(&side2_, gp_mid) : strata::rt::stream_create(&side2_, strata::rt::StreamNonBlocking)) != strata::rt::Ok ||
        strata::rt::event_create_with_flags(&pfork_, strata::rt::EventDisableTiming) != strata::rt::Ok ||
        strata::rt::event_create_with_flags(&pjoin_, strata::rt::EventDisableTiming) != strata::rt::Ok)) {
        err = "verify: the mixer branch's stream / events could not be created";
        return false;
    }
    if (!strata::kernels::qsa_e12_decode_prepare_scratch(device_, cs_, (int64_t) T, max_blocks_) ||
        (side_ != nullptr && !strata::kernels::qsa_e12_decode_prepare_scratch(device_, side_, (int64_t) T, max_blocks_)) ||
        (df_side_[0] != nullptr && !strata::kernels::qsa_e12_decode_prepare_scratch(device_, df_side_[0], (int64_t) T, max_blocks_)) ||
        (df_side_[1] != nullptr && !strata::kernels::qsa_e12_decode_prepare_scratch(device_, df_side_[1], (int64_t) T, max_blocks_))) {
        err = "verify: E12 decode scratch allocation failed";
        return false;
    }
    // E-6: a layer whose routed experts are all resident is planned on the device (STRATA_VERIFY_DEVICE_PLAN=1 or
    // STRATA_VERIFY_DEVICE_HITS=1: bitwise exact, off by default unless arch defaults opt in).  STRATA_VERIFY_DEVICE_HITS=1
    // also plans every layer's resident hit groups on-device when --pcie-frac 0 (set_no_pcie_share), avoiding host flag spins.
    {
        const char* v = std::getenv("STRATA_VERIFY_DEVICE_PLAN");
        if (v == nullptr) v = std::getenv("STRATA_VERIFY_DEVICE_HITS");
        // (not with set_always_publish: the device table may lag the host's while windows are in flight)
        device_plan_ = !all_resident_ && !always_publish_ && ((v != nullptr && std::atoi(v) != 0) || peer_autonomous_);
        device_hits_ = (!all_resident_ || hits.leaves) && !always_publish_ && hits.d_res != nullptr && hits.cache_base != nullptr &&
                       device_hits_env_on(std::getenv("STRATA_VERIFY_DEVICE_HITS"));
        device_pcie_fill_ = false;
        if (device_hits_) device_plan_ = false;
    }
    // (halo's STRATA_VERIFY_RESIDENT=1 is this window's all_resident_ graph above, which 0.1.39 has on by default)
    if (g_qfuse() || g_qfuse_hc()) {   // S26: the HC read's q8_1 group counters, zeroed once (each launch leaves them zero)
        if (strata::rt::malloc((void**) &qcnt_, sizeof(unsigned) * (size_t) (g.n_embd / 32)) != strata::rt::Ok ||
            strata::rt::memset(qcnt_, 0, sizeof(unsigned) * (size_t) (g.n_embd / 32)) != strata::rt::Ok) {
            strata::rt::last_error();
            if (qcnt_) strata::rt::free(qcnt_);
            qcnt_ = nullptr;
        }
    }
    if (all_resident_ || device_plan_ || device_hits_) {
        bool ok2 = true;
        if (device_plan_)
            ok2 = strata::rt::malloc((void**) &skip_, 64) == strata::rt::Ok && strata::rt::memset(skip_, 0, 64) == strata::rt::Ok;
        if (ok2 && hits.slot_off != nullptr && hits.n_slots > 0) {
            ok2 = strata::rt::malloc((void**) &slot_off_d_, (size_t) hits.n_slots * sizeof(unsigned long long)) == strata::rt::Ok &&
                  strata::rt::memcpy(slot_off_d_, hits.slot_off, (size_t) hits.n_slots * sizeof(unsigned long long),
                             strata::rt::CopyHostToDevice) == strata::rt::Ok;
        }
        if (!ok2) { strata::rt::last_error(); all_resident_ = false; device_plan_ = false; device_hits_ = false; }
    }
    layer_ar_env_on_ = strata::core::verify_layer_ar_env_on(std::getenv("STRATA_VERIFY_LAYER_AR"));
    layer_ar_pdl_env_on_ = strata::core::verify_layer_ar_pdl_env_on(std::getenv("STRATA_VERIFY_LAYER_AR_PDL"));
    if (layer_ar_env_on_ && hits.slot_off != nullptr && hits.n_slots > 0 && slot_off_d_ == nullptr) {
        if (strata::rt::malloc((void**) &slot_off_d_, (size_t) hits.n_slots * sizeof(unsigned long long)) != strata::rt::Ok ||
            strata::rt::memcpy(slot_off_d_, hits.slot_off, (size_t) hits.n_slots * sizeof(unsigned long long),
                       strata::rt::CopyHostToDevice) != strata::rt::Ok) {
            strata::rt::last_error();
            if (slot_off_d_ != nullptr) { strata::rt::free(slot_off_d_); slot_off_d_ = nullptr; }
            layer_ar_env_on_ = false;
        }
    }
    if (layer_ar_env_on_) refresh_ar();
    std::fprintf(stderr, "strata verify: window up to %d tokens, %.1f MiB of device buffers%s\n", max_t,
                 (double) count.used / 1048576.0,
                 all_resident_ ? " (100% VRAM resident: zero-doorbell graph)" : "");
    return true;
}

const float* Verifier::final_R(int t) const { return R_ + (size_t) t * (size_t) (g_->hc * g_->n_embd); }

bool Verifier::set_device_pcie_aliases(const uint64_t* host_aliases, int64_t count, std::string& err) {
    device_pcie_fill_solo_ = false;
    device_pcie_fill_batch_ = false;
    if (device_ >= 0 && d_host_alias_ != nullptr) {
        const OnDevice on_dev(device_);
        strata::rt::free(d_host_alias_);
        d_host_alias_ = nullptr;
    }
    if (host_aliases == nullptr || count == 0) {
        device_pcie_fill_ = false;
        return true;
    }
    if (g_ == nullptr || device_ < 0 || count < 0 || count != g_->n_layers * g_->n_expert) {
        device_pcie_fill_ = false;
        err = "verify: device PCIe host-alias count mismatch (falling back to host doorbell)";
        return false;
    }
    const bool single_stage = (lb_ == 0 && le_ == g_->n_layers && next_ == nullptr && hflag_in_d_ == nullptr);
    if (all_resident_ || always_publish_ || hits_.d_res == nullptr || hits_.cache_base == nullptr ||
        peer_ != nullptr || peer_autonomous_ || adapt_gate_ != nullptr || remote_opt_ != nullptr ||
        m_bal_ != nullptr || !single_stage) {
        device_pcie_fill_ = false;
        err = "verify: device PCIe fill ineligible for verifier configuration (host doorbell kept)";
        return false;
    }
    const OnDevice on_dev(device_);
    if (skip_ == nullptr) {
        if (strata::rt::malloc((void**) &skip_, 64) != strata::rt::Ok || strata::rt::memset(skip_, 0, 64) != strata::rt::Ok) {
            strata::rt::last_error();
            if (skip_ != nullptr) { strata::rt::free(skip_); skip_ = nullptr; }
            device_pcie_fill_ = false;
            err = "verify: device PCIe skip-flag allocation failed (falling back to host doorbell)";
            return false;
        }
    }
    if (h_dev_skip_ == nullptr) {
        const size_t want_n = std::max<size_t>(256, (size_t) g_->n_layers * 2);
        if (!mapped(want_n * sizeof(uint32_t), (void**) &h_dev_skip_, (void**) &m_dev_skip_)) {
            strata::rt::last_error();
            h_dev_skip_ = nullptr;
            m_dev_skip_ = nullptr;
            dev_skip_n_ = 0;
            device_pcie_fill_ = false;
            err = "verify: device PCIe mapped skip array allocation failed (falling back to host doorbell)";
            return false;
        }
        dev_skip_n_ = want_n;
        std::memset(h_dev_skip_, 0, dev_skip_n_ * sizeof(uint32_t));
    }
    if (slot_off_d_ == nullptr && hits_.slot_off != nullptr && hits_.n_slots > 0) {
        if (strata::rt::malloc((void**) &slot_off_d_, (size_t) hits_.n_slots * sizeof(unsigned long long)) != strata::rt::Ok ||
            strata::rt::memcpy(slot_off_d_, hits_.slot_off, (size_t) hits_.n_slots * sizeof(unsigned long long),
                       strata::rt::CopyHostToDevice) != strata::rt::Ok) {
            strata::rt::last_error();
            if (slot_off_d_ != nullptr) { strata::rt::free(slot_off_d_); slot_off_d_ = nullptr; }
            device_pcie_fill_ = false;
            err = "verify: device PCIe slot-offset table upload failed (falling back to host doorbell)";
            return false;
        }
    }
    const size_t bytes = (size_t) count * sizeof(unsigned long long);
    if (strata::rt::malloc((void**) &d_host_alias_, bytes) != strata::rt::Ok ||
        strata::rt::memcpy(d_host_alias_, host_aliases, bytes, strata::rt::CopyHostToDevice) != strata::rt::Ok) {
        strata::rt::last_error();
        if (d_host_alias_ != nullptr) { strata::rt::free(d_host_alias_); d_host_alias_ = nullptr; }
        device_pcie_fill_ = false;
        err = "verify: device PCIe host-alias table upload failed (falling back to host doorbell)";
        return false;
    }
    strata::core::resolve_pcie_fill_modes(std::getenv("STRATA_DEVICE_PCIE_FILL"),
                                          std::getenv("STRATA_BATCH_U70"),
                                          device_pcie_fill_solo_, device_pcie_fill_batch_);
    device_pcie_fill_ = device_pcie_fill_solo_ || device_pcie_fill_batch_;
    if (device_pcie_fill_) device_plan_ = false;
    return true;
}

void Verifier::cyc_select(int visit) {
    if (visit == cyc_loaded_ || visit < 0 || visit >= (int) cyc_graphs_.size()) return;
    CycGraphs& out = cyc_graphs_[(size_t) cyc_loaded_];
    std::memcpy(out.exec, exec_, sizeof exec_);
    std::memcpy(out.exec_nr, exec_nr_, sizeof exec_nr_);
    std::memcpy(out.launched, launched_, sizeof launched_);
    std::memcpy(out.launched_nr, launched_nr_, sizeof launched_nr_);
    out.bp_solo = bp_state_.solo;
    const CycGraphs& in = cyc_graphs_[(size_t) visit];
    std::memcpy(exec_, in.exec, sizeof exec_);
    std::memcpy(exec_nr_, in.exec_nr, sizeof exec_nr_);
    std::memcpy(launched_, in.launched, sizeof launched_);
    std::memcpy(launched_nr_, in.launched_nr, sizeof launched_nr_);
    bp_state_.solo = in.bp_solo;
    cyc_loaded_ = visit;
}

std::vector<strata::kernels::LoopStep> Verifier::cyc_owner_steps() const {
    std::vector<strata::kernels::LoopStep> all;
    for (const auto& v : cyc_visits_) all.insert(all.end(), v.steps.begin(), v.steps.end());
    return all;
}

void Verifier::select_loop_bypass(bool bypass) {
    if (bypass == bypass_loaded_) return;
    if (!cyclic()) {
        CycGraphs tmp;
        std::memcpy(tmp.exec, exec_, sizeof exec_);
        std::memcpy(tmp.exec_nr, exec_nr_, sizeof exec_nr_);
        std::memcpy(tmp.launched, launched_, sizeof launched_);
        std::memcpy(tmp.launched_nr, launched_nr_, sizeof launched_nr_);
        tmp.bp_solo = bp_state_.solo;
        std::memcpy(exec_, bypass_graphs_.exec, sizeof exec_);
        std::memcpy(exec_nr_, bypass_graphs_.exec_nr, sizeof exec_nr_);
        std::memcpy(launched_, bypass_graphs_.launched, sizeof launched_);
        std::memcpy(launched_nr_, bypass_graphs_.launched_nr, sizeof launched_nr_);
        bp_state_.solo = bypass_graphs_.bp_solo;
        bypass_graphs_ = tmp;
    } else if (bypass) {
        if (cyc_loaded_ >= 0 && cyc_loaded_ < (int) cyc_graphs_.size()) {
            CycGraphs& out = cyc_graphs_[(size_t) cyc_loaded_];
            std::memcpy(out.exec, exec_, sizeof exec_);
            std::memcpy(out.exec_nr, exec_nr_, sizeof exec_nr_);
            std::memcpy(out.launched, launched_, sizeof launched_);
            std::memcpy(out.launched_nr, launched_nr_, sizeof launched_nr_);
            out.bp_solo = bp_state_.solo;
        }
        std::memcpy(exec_, bypass_graphs_.exec, sizeof exec_);
        std::memcpy(exec_nr_, bypass_graphs_.exec_nr, sizeof exec_nr_);
        std::memcpy(launched_, bypass_graphs_.launched, sizeof launched_);
        std::memcpy(launched_nr_, bypass_graphs_.launched_nr, sizeof launched_nr_);
        bp_state_.solo = bypass_graphs_.bp_solo;
    } else {
        std::memcpy(bypass_graphs_.exec, exec_, sizeof exec_);
        std::memcpy(bypass_graphs_.exec_nr, exec_nr_, sizeof exec_nr_);
        std::memcpy(bypass_graphs_.launched, launched_, sizeof launched_);
        std::memcpy(bypass_graphs_.launched_nr, launched_nr_, sizeof launched_nr_);
        bypass_graphs_.bp_solo = bp_state_.solo;
        if (cyc_loaded_ >= 0 && cyc_loaded_ < (int) cyc_graphs_.size()) {
            const CycGraphs& in = cyc_graphs_[(size_t) cyc_loaded_];
            std::memcpy(exec_, in.exec, sizeof exec_);
            std::memcpy(exec_nr_, in.exec_nr, sizeof exec_nr_);
            std::memcpy(launched_, in.launched, sizeof launched_);
            std::memcpy(launched_nr_, in.launched_nr, sizeof launched_nr_);
            bp_state_.solo = in.bp_solo;
        } else {
            std::memset(exec_, 0, sizeof exec_);
            std::memset(exec_nr_, 0, sizeof exec_nr_);
            std::memset(launched_, 0, sizeof launched_);
            std::memset(launched_nr_, 0, sizeof launched_nr_);
            bp_state_.solo.clear_all();
        }
    }
    std::swap(commit_exec_, bypass_commit_exec_);
    bypass_loaded_ = bypass;
}

bool Verifier::set_loop_request(int passes, float cd_omega, bool cd_thinking, bool in_thinking, std::string& err) {
    const auto& la = strata::kernels::loop_adapter();
    const bool want_bypass = la.loaded() && passes == 1;
    if (want_bypass != bypass_loaded_) {
        if (!wait_commit(err)) return false;
        select_loop_bypass(want_bypass);
    }
    loop_req_set_ = true;
    loop_cd_omega_ = cd_omega;
    loop_cd_thinking_ = cd_thinking;
    loop_cd_in_thinking_ = in_thinking;
    return next_ == nullptr || next_->set_loop_request(passes, cd_omega, cd_thinking, in_thinking, err);
}

void Verifier::set_loop_cd_in_thinking(bool in_thinking) {
    loop_cd_in_thinking_ = in_thinking;
    if (next_ != nullptr) next_->set_loop_cd_in_thinking(in_thinking);
}


void Verifier::init_res_check() {
    const int32_t* res = remote_opt_ || always_publish_ ? nullptr : hits_.d_res;
    sink_.conditional_x[0] = res != nullptr;
    sink_.conditional_x[1] = sink_.conditional_x[0];
    sink_.conditional_x[1] = doorbell_res_ptr(res, strata::kernels::loop_adapter().loaded(), 1, fetch_admit_active_) != nullptr;
}

// ================================ THE WINDOW, AS CAPTURED ================================
//
// Plan v0.3 P6 (split window): with `groups_ == 2` the window's tokens are cut into two groups A = [0, T/2 up) and
// B = the rest, and the stream is ordered
//
//     pre(0,A) pre(0,B) | post(0,A) pre(1,A) | post(0,B) pre(1,B) | post(1,A) pre(2,A) | ...
//
// so the CPU computes A's experts of layer l while the GPU runs B's mixer and router of layer l, and B's experts
// while the GPU combines A and runs A's layer l+1.  B's mixer only needs A's mixer of the same layer (K/V, GDN
// state), never A's experts, so nothing waits that did not wait before.  Every token's arithmetic is unchanged.
void Verifier::invalidate_solo_graphs() {
    if (device_ < 0 || prelaunched_ != 0) return;
    const OnDevice on_dev(device_);
    if (cs_) (void) strata::rt::stream_sync(cs_);
    for (int s = 0; s < 2; ++s) {
        for (int t = 0; t <= strata::kernels::kVerifyLongT; ++t) {
            for (strata::rt::GraphExec* e : {&exec_[s][t], &exec_nr_[s][t]})
                if (*e != nullptr) { (void) strata::rt::graph_exec_destroy(*e); *e = nullptr; }
            launched_[s][t] = launched_nr_[s][t] = false;
        }
        for (int t = 0; t <= strata::spec::TreePlan::kMaxT; ++t) {
            for (strata::rt::GraphExec* e : {&exec_tree_[s][t], &exec_tree_nr_[s][t]})
                if (*e != nullptr) { (void) strata::rt::graph_exec_destroy(*e); *e = nullptr; }
            launched_tree_[s][t] = launched_tree_nr_[s][t] = false;
        }
    }
    bp_state_.clear_solo_all();
    solo_layer_ar_captured_ = false;
    solo_layer_ar_active_ = false;
    solo_layer_ar_mask_ = 0;
}

// #871: is the zero-doorbell graph right for the next window?  Only while every expert of [lb_, le_) is in VRAM now
// (the host table is the one the device copy was uploaded from; a loan, a VRAM shrink or a swap in flight has
// marked some -1).  Not: the doorbell graph, which asks the pool for what the device does not hold.
void Verifier::refresh_ar() {
    if (all_resident_ && h_res_ != nullptr && g_ != nullptr) {
        const int64_t ne = g_->n_expert;
        const int32_t* r = h_res_ + lb_ * ne;
        const int64_t n = (le_ < 0 ? g_->n_layers : le_) * ne - lb_ * ne;
        int32_t lo = 0;
        for (int64_t i = 0; i < n; ++i) lo = std::min(lo, r[i]);
        const bool off = lo < 0;
        if (off != ar_off_) {
            ar_off_ = off;
            std::fprintf(stderr, "strata verify: layers [%lld, %lld) %s\n", (long long) lb_, (long long) (le_ < 0 ? g_->n_layers : le_),
                         off ? "have experts out of VRAM (a prompt loan, a shrink or a swap): the doorbell graph runs the windows"
                             : "are 100% VRAM resident again: the zero-doorbell graph");
        }
    }
    if (!layer_ar_env_on_ || g_ == nullptr) {
        layer_ar_ = strata::core::LayerArSchedule{};
        return;
    }
    constexpr bool layer_ar_metal = false;
    const bool layer_ar_loop = strata::kernels::loop_adapter().loaded() && !bypass_loaded_;
    const bool layer_ar_cyc = cyclic();
    const int64_t le_eff = le_ < 0 ? g_->n_layers : le_;
    const bool elig = strata::core::layer_ar_eligible(
        layer_ar_env_on_, layer_ar_metal, ar_on(), always_publish_, peer_autonomous_,
        remote_opt_ != nullptr, m_bal_ != nullptr, layer_ar_loop, layer_ar_cyc,
        h_res_ != nullptr, hits_.d_res != nullptr, hits_.cache_base != nullptr,
        lb_, le_eff, g_->n_expert);
    const strata::core::LayerArSchedule next_sched =
        strata::core::build_layer_ar_schedule(elig, h_res_, lb_, le_eff, g_->n_expert);
    const bool changed = (next_sched.active != layer_ar_.active) ||
                         (next_sched.active && next_sched.mask != layer_ar_.mask);
    if (strata::core::layer_ar_solo_graphs_stale(solo_layer_ar_captured_, solo_layer_ar_active_,
                                                 solo_layer_ar_mask_, next_sched)) {
        invalidate_solo_graphs();
    }
    layer_ar_ = next_sched;
    if (changed) {
        if (layer_ar_.active) {
            std::fprintf(stderr,
                         "strata verify: STRATA_VERIFY_LAYER_AR=1: layers [%lld, %lld): %d resident (zero-doorbell%s), "
                         "%d partial (mask=0x%016llx)\n",
                         (long long) lb_, (long long) le_eff, layer_ar_.resident_count,
                         layer_ar_pdl_env_on_ ? "+PDL" : ", PDL=0",
                         layer_ar_.n_partial, (unsigned long long) layer_ar_.mask);
        } else {
            std::fprintf(stderr,
                         "strata verify: STRATA_VERIFY_LAYER_AR=1: layers [%lld, %lld): inactive "
                         "(0 resident layers or whole-stage AR/ineligible; stock path)\n",
                         (long long) lb_, (long long) le_eff);
        }
    }
}

bool Verifier::capture(int T, std::string& err) {
    if (ss_ == nullptr || ss_->meta_only) {
        err = "verify: solo capture cannot execute on a metadata-only session (use batch slot windows)";
        return false;
    }
    const auto cap_t0 = std::chrono::steady_clock::now();
    const bool is_tree = has_active_tree();
    strata::rt::GraphExec& exec_t = is_tree
        ? (ar_off_ ? exec_tree_nr_[sel_long_][T] : exec_tree_[sel_long_][T])
        : (ar_off_ ? exec_nr_[sel_long_][T] : exec_[sel_long_][T]);
    if (exec_t != nullptr) return true;
    {   // said before the capture: a process that exits inside it (#1275: Windows, 313 MiB free) leaves this line as the trace
        size_t free_b = 0, total_b = 0;
        if (strata::rt::memory_info(&free_b, &total_b) == strata::rt::Ok)
            std::fprintf(stderr, "strata verify: capturing the %d-token window (%zu MiB of VRAM free)\n", T, free_b >> 20);
        else
            (void) strata::rt::last_error();
    }
    if (strata::rt::stream_begin_capture(cs_, strata::rt::CaptureModeThreadLocal) != strata::rt::Ok) {
        err = "verify: begin capture failed";
        return false;
    }
    std::string rerr;
    tree_rec_ = is_tree;
    const bool ok = record_window(T, cs_, rerr);
    tree_rec_ = false;
    strata::rt::Graph graph = nullptr;
    const strata::rt::Error ce = strata::rt::stream_end_capture(cs_, &graph);
    if (!ok) {
        if (graph) strata::rt::graph_destroy(graph);
        err = rerr;
        return false;
    }
    if (ce != strata::rt::Ok) {
        err = std::string("verify: end capture: ") + strata::rt::error_string(ce);
        return false;
    }
    // STRATA_VERIFY_NODES：ACE 图不向宿主暴露节点枚举

    unsigned long long iflags = 0;
    const bool made = instantiate_evicting(exec_t, graph, {}, "verify: instantiate: ", err, T, iflags);
    strata::rt::graph_destroy(graph);
    if (!made && capture_oom_ && split_topk_at_ && sel_long_) {
        // Drop only the optional linear graphs. Retry once using the ordinary bank.
        std::fprintf(stderr, "strata verify: no VRAM for split top-k at T=%d, disabling adaptive top-k\n", T);
        for (int t = 1; t <= max_t_; ++t) {
            for (strata::rt::GraphExec* e : {&exec_[1][t], &exec_nr_[1][t]})
                if (*e != nullptr) {
                    (void) strata::rt::graph_exec_destroy(*e);
                    *e = nullptr;
                }
            launched_[1][t] = launched_nr_[1][t] = false;
        }
        bp_state_.clear_solo_sel(1);
        split_topk_at_ = 0;
        sel_long_ = 0;
        capture_oom_ = false;
        err.clear();
        return capture(T, err);
    }
    if (!made) return false;
    if (last_rec_bitplane_ >= 0)
        bp_state_.record_solo(is_tree, ar_off_, sel_long_, T, last_rec_bitplane_ != 0);
    solo_layer_ar_captured_ = true;
    solo_layer_ar_active_ = layer_ar_.active;
    solo_layer_ar_mask_ = layer_ar_.mask;
    const strata::rt::Error ue = strata::rt::graph_upload(exec_t, cs_);
    const strata::rt::Error us = strata::rt::stream_sync(cs_);
    std::fprintf(stderr, "strata verify: captured the %d-token window (upload %s, sync %s) in %.1f ms\n", T,
                 strata::rt::error_string(ue), strata::rt::error_string(us),
                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - cap_t0).count());
    // The upload only warms the graph; the first launch does it otherwise. A failed one (out of memory on a full card)
    // must not stay pending: the next kernel wrapper's cudaGetLastError would read it and end the engine (#3702).
    if (ue != strata::rt::Ok || us != strata::rt::Ok) {
        (void) strata::rt::last_error();
        std::fprintf(stderr, "strata verify: the %d-token window's upload was skipped (the first launch does it)\n", T);
    }
    return true;
}

bool Verifier::capture_commit(std::string& err) {
    if (commit_exec_ != nullptr) return true;
    using namespace strata::kernels;
    const ModelGeometry& g = *g_;
    SessionState& ss = *ss_;
    const QsaShapes s = shapes_of(g);
    const int64_t C = g.ssm_conv_channels, HV = g.ssm_v_heads, ID = g.idx_key_dim, MT = max_t_;
    const uint64_t gdn_floats = (uint64_t) strata::model::state_schema_from_geometry(g).recurrent_layer_floats();
    const int64_t TS = (s.idx_block - 1) * ID;
    const int64_t HS = (int64_t) NG_HIST * NG_HC_DIM;
    if (strata::rt::stream_begin_capture(cs_, strata::rt::CaptureModeThreadLocal) != strata::rt::Ok) {
        err = "verify: begin commit capture failed";
        return false;
    }
    bool ok = true;
    try {
        ss.flush_gdn_deferred(cs_);
        copy_i32_from_mapped(commit_, m_commit_, 2 + MT, cs_);
        int64_t qsa_index = 0, gdn_index = 0;
        for (int64_t l = 0; l < lb_; ++l) (strata::model::layer_slot_from_geometry(g, l).is_qsa() ? qsa_index : gdn_index) += 1;
        // engine-latency (STRATA_COMMIT_BATCH, default on; =0 keeps the per-layer loop): every GDN layer's conv history and
        // state in two launches instead of two per layer (~70 graph nodes fewer; the same arithmetic per layer, bitwise).
        // The commit runs between a window and the draft round, which on HIP waits for it.
        static const bool commit_batch = [] { const char* e = std::getenv("STRATA_COMMIT_BATCH"); return !e || e[0] != '0'; }();
        const bool commit_loop_on = loop_adapter().loaded() && !bypass_loaded_;
        const bool commit_batch_eff = commit_batch && !commit_loop_on;
        bool gdn_batched = false;
        if (commit_batch_eff) {
            int64_t n_gdn = 0;
            bool norms_ok = true;   // the per-layer loop checks each layer's ssm_norm.weight: keep that check
            for (int64_t l = lb_; l < le_ && norms_ok; ++l)
                if (!strata::model::layer_slot_from_geometry(g, l).is_qsa()) {
                    ++n_gdn;
                    norms_ok = need(LayerView(*wt_, l), "ssm_norm.weight", err) != nullptr;
                }
            if (!norms_ok) ok = false;
            else if (n_gdn > 0)
                gdn_batched = gdn_commit_layers(
                    ss.gdn_state + (size_t) (gdn_index - ss.gdn_ord0) * gdn_floats, (int64_t) gdn_floats,
                    (int64_t) strata::model::state_schema_from_geometry(g).recurrent_floats,
                    qkv_L_ + (size_t) gdn_index * MT * C,
                    MT * C, h_L_ + (size_t) gdn_index * MT * C, MT * C, gate_L_ + (size_t) gdn_index * MT * HV,
                    beta_L_ + (size_t) gdn_index * MT * HV, MT * HV, (int) C, (int) g.ssm_k_heads, (int) HV, (int) MT,
                    (int) n_gdn, commit_, cs_);
        }
        // the QSA layers' tail restore + indexer append, one launch for all of them (one block per layer)
        bool qsa_batched = false;
        if (commit_batch_eff && ok && !g_no_batch_kv) {
            QsaIndexerLayers il;
            int nq = 0;
            int64_t mc = -1;
            bool fits = true;
            for (int64_t l = lb_, qi = qsa_index; l < le_ && fits; ++l) {
                if (!strata::model::layer_slot_from_geometry(g, l).is_qsa()) continue;
                const WeightRef* wikn = need(LayerView(*wt_, l), "indexer.k_norm.weight", err);
                if (!wikn) { ok = false; fits = false; break; }
                const QsaState& st = ss.qsa_states[qi];
                if (nq >= QsaIndexerLayers::kMax || (mc >= 0 && st.max_cells != mc)) { fits = false; break; }
                mc = st.max_cells;
                il.gamma[nq] = (const float*) wikn->data;
                il.tail_src[nq] = tail_snap_ + (size_t) qi * TS;
                il.tail[nq] = st.idx_tail; il.dead[nq] = st.idx_dead; il.pooled[nq] = st.idx_pooled;
                il.block_pos[nq] = st.idx_block_pos;
                il.page_table[nq] = st.idx_pooled_shared ? st.page_table : nullptr;
                il.pooled_pages[nq] = (st.idx_pooled_shared && st.shared_kv && st.shared_kv->arena)
                                          ? st.shared_kv->arena->total_pages : 0;
                ++nq;
                ++qi;
            }
            if (ok && fits && nq > 0) {
                native_qsa_indexer_append_steps_layers(idx_raw_L_ + (size_t) qsa_index * MT * ID, MT * ID, commit_ + 2, 1,
                                                       (int) MT, 0, EPS, il, nq, s, mc, rope_scaling(), cs_);
                qsa_batched = true;
            }
        }
        const auto commit_plan = (cyclic() && !bypass_loaded_)
                                     ? cyc_owner_steps()
                                     : build_loop_schedule(g.n_layers, g.qsa_interval, lb_, le_, bypass_loaded_);
        for (size_t sidx = 0; sidx < commit_plan.size() && ok; ++sidx) {
            const LoopStep& stp = commit_plan[sidx];
            const int64_t l = stp.layer;
            const LayerView v(*wt_, l);
            if (strata::model::layer_slot_from_geometry(g, l).is_qsa() && qsa_batched) {
                ++qsa_index;
            } else if (!strata::model::layer_slot_from_geometry(g, l).is_qsa() && gdn_batched) {
                ++gdn_index;
            } else if (!strata::model::layer_slot_from_geometry(g, l).is_qsa()) {
                const int64_t gi = stp.gdn_slot;
                if (MT > kVerifyMaxT) {   // gdn_step_norm_multi takes kVerifyMaxT tokens; gdn_commit_layers takes more
                    err = "verify commit: windows past " + std::to_string(kVerifyMaxT) + " tokens (--lookup-max-t) need "
                          "the batched GDN commit (unset STRATA_COMMIT_BATCH=0, STRATA_GDN_SPLIT, STRATA_GDN_COMMIT_SPLIT=0)";
                    ok = false;
                    break;
                }
                const WeightRef* wnm = need(v, "ssm_norm.weight", err);
                if (!wnm) { ok = false; break; }
                float* state = ss.gdn_state + (size_t) (gi - ss.gdn_ord0) * gdn_floats;
                float* conv = state + strata::model::state_schema_from_geometry(g).recurrent_floats;
                const float* qkv = qkv_L_ + (size_t) gi * MT * C;
                gdn_conv_commit(conv, qkv, (int) C, commit_, cs_);
                gdn_step_norm_multi(state, h_L_ + (size_t) gi * MT * C, (int) C, gate_L_ + (size_t) gi * MT * HV,
                                    beta_L_ + (size_t) gi * MT * HV, z_, (const float*) wnm->data, EPS, y_dummy_,
                                    (int) g.ssm_k_heads, (int) HV, (int) MT, commit_, cs_,
                                    (int) MT);   // S26: t_out_begin = MT - the replay's outputs (y_dummy_) are never read
                ++gdn_index;
            } else {
                const int64_t qi = stp.qsa_slot;
                const QsaState& st = ss.qsa_states[qi];
                const WeightRef* wikn = need(v, "indexer.k_norm.weight", err);
                if (!wikn) { ok = false; break; }
                copy_from_mapped(st.idx_tail, tail_snap_ + (size_t) qi * TS, TS, cs_);
                const QsaIndexerBuffers ib{st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_block_pos,
                                           st.idx_pooled_shared ? st.page_table : nullptr,
                                           (st.idx_pooled_shared && st.shared_kv && st.shared_kv->arena)
                                               ? st.shared_kv->arena->total_pages : 0};
                if (!g_no_batch_kv) {
                    native_qsa_indexer_append_steps(idx_raw_L_ + (size_t) qi * MT * ID, commit_ + 2, 1, (int) MT, 0,
                                                    (const float*) wikn->data, EPS, ib, s, st.max_cells, rope_scaling(), cs_);
                } else {
                    for (int64_t t = 0; t < MT; ++t)
                        native_qsa_indexer_append(idx_raw_L_ + (size_t) (qi * MT + t) * ID, commit_ + 2 + t, 0,
                                                  (const float*) wikn->data, EPS, ib, s, st.max_cells,
                                                  rope_scaling(), cs_);
                }
                ++qsa_index;
            }
        }
        if (ok && ss.ple.ready() && ple_stage()) copy_indexed(ss.ple.hist, hist_snap_, HS, commit_ + 1, HS, cs_);
    } catch (const std::exception& e) {
        err = std::string("verify commit: ") + e.what();
        ok = false;
    }
    strata::rt::Graph graph = nullptr;
    const strata::rt::Error ce = strata::rt::stream_end_capture(cs_, &graph);
    if (!ok) {
        if (graph) strata::rt::graph_destroy(graph);
        return false;
    }
    if (ce != strata::rt::Ok) {
        if (graph) strata::rt::graph_destroy(graph);
        err = std::string("verify: commit capture: ") + strata::rt::error_string(ce);
        return false;
    }
    // (through the same path as the window graphs: on a full card it frees older batch layouts and retries, and the error
    // it reports is the instantiate's own)
    const bool made = instantiate_evicting(commit_exec_, graph, {}, "verify: commit instantiate: ", err, 0);
    strata::rt::graph_destroy(graph);
    return made;
}

void Verifier::stage_inputs(int T, const int32_t* tokens, int64_t pos0) {
    using namespace strata::kernels;
    const ModelGeometry& g = *g_;
    const QsaShapes s = shapes_of(g);
    int32_t* const pk = h_pos_ + (size_t) max_t_ * g.n_head;
    int32_t* const pi = pk + (size_t) max_t_ * g.n_head_kv;
    if (active_tree16_ != nullptr) {
        strata::spec::pack_tree16_dfs_ops(active_tree16_->parent, T, h_tree_parent_ + kTreeCap);
        for (int t = 0; t < T; ++t) {
            h_tok_[t] = tokens[t];
            h_tree_parent_[t] = active_tree16_->parent[t];
            h_tree_anc_[t] = active_tree16_->anc_mask[t];
            int32_t* const st = h_step_ + t * kStepCount;
            st[kStepPos] = (int32_t) (pos0 + t);
            st[kStepNKv] = (int32_t) pos0;
            st[kStepNBid] = (int32_t) (pos0 / s.idx_block);
            const int64_t wh = std::min<int64_t>(qsa_selection_width(pos0, s),
                                                 cap_ - (int64_t) (active_tree16_->depth[t] + 1));
            st[kStepWidth] = (int32_t) std::max<int64_t>(0, wh);
            const int32_t pos_t = (int32_t) (pos0 + active_tree16_->depth[t]);
            for (int64_t h = 0; h < g.n_head; ++h) h_pos_[t * g.n_head + h] = pos_t;
            for (int64_t h = 0; h < g.n_head_kv; ++h) pk[t * g.n_head_kv + h] = pos_t;
            for (int64_t h = 0; h < g.idx_q_heads; ++h) pi[t * g.idx_q_heads + h] = pos_t;
        }
    } else if (active_tree_ != nullptr) {
        strata::spec::pack_tree_dfs_ops(active_tree_->parent, T, h_tree_parent_ + kTreeCap);
        for (int t = 0; t < T; ++t) {
            h_tok_[t] = tokens[t];
            h_tree_parent_[t] = active_tree_->parent[t];
            h_tree_anc_[t] = active_tree_->anc_mask[t];
            int32_t* const st = h_step_ + t * kStepCount;
            st[kStepPos] = (int32_t) (pos0 + t);
            st[kStepNKv] = (int32_t) pos0;
            st[kStepNBid] = (int32_t) (pos0 / s.idx_block);
            const int64_t wh = std::min<int64_t>(qsa_selection_width(pos0, s),
                                                 cap_ - (int64_t) (active_tree_->depth[t] + 1));
            st[kStepWidth] = (int32_t) std::max<int64_t>(0, wh);
            const int32_t pos_t = (int32_t) (pos0 + active_tree_->depth[t]);
            for (int64_t h = 0; h < g.n_head; ++h) h_pos_[t * g.n_head + h] = pos_t;
            for (int64_t h = 0; h < g.n_head_kv; ++h) pk[t * g.n_head_kv + h] = pos_t;
            for (int64_t h = 0; h < g.idx_q_heads; ++h) pi[t * g.idx_q_heads + h] = pos_t;
        }
    } else {
        for (int t = 0; t < T; ++t) {
            h_tok_[t] = tokens[t];
            qsa_step_fill(h_step_ + t * kStepCount, pos0 + t, s);
            const int32_t pos_t = (int32_t) (pos0 + t);
            for (int64_t h = 0; h < g.n_head; ++h) h_pos_[t * g.n_head + h] = pos_t;
            for (int64_t h = 0; h < g.n_head_kv; ++h) pk[t * g.n_head_kv + h] = pos_t;
            for (int64_t h = 0; h < g.idx_q_heads; ++h) pi[t * g.idx_q_heads + h] = pos_t;
        }
    }
    if (h_cd_omega_ != nullptr) {
        const auto& la = strata::kernels::loop_adapter();
        const float om = (la.loaded() && !bypass_loaded_) ? (loop_req_set_ ? loop_cd_omega_ : la.cd_omega) : 0.0f;
        const bool th = loop_req_set_ ? loop_cd_thinking_ : la.cd_thinking;
        strata::kernels::loop_cd_fill_omega(tokens, T, om, th, la.think_start_id, la.think_end_id,
                                            loop_cd_in_thinking_, h_cd_omega_);
    }
    *(volatile uint32_t*) h_seq_ = 0;
    *(volatile uint32_t*) h_flag_ = 0;
    *(volatile uint32_t*) h_flagA_ = 0;
    *(volatile uint32_t*) h_flagB_ = 0;
    if (h_dev_skip_ != nullptr && dev_skip_n_ > 0) std::memset(h_dev_skip_, 0, dev_skip_n_ * sizeof(uint32_t));
    // the overlapped split: the next stage's graph is launched after this, and must see THIS window's raise
    if (hflag_out_h_ != nullptr) *(volatile uint32_t*) hflag_out_h_ = 0;
    if (herr_h_ != nullptr) *(volatile uint32_t*) herr_h_ = 0;
    if (hdrop_h_ != nullptr) *(volatile uint32_t*) hdrop_h_ = (g_test_drop > 0 && windows + 1 == g_test_drop) ? 1u : 0u;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    strata_store_fence();
    last_t_ = T;
    if (rs_on_ && T >= 1 && T <= 16) ++rs_win_[T];
    last_pos0_ = pos0;
    for (int t = 0; t < T; ++t) last_tokens_[t] = tokens[t];
    staged_ = true;
}

void Verifier::collect_profile() {
    strata::rt::memcpy(prof_h_.data(), prof_, prof_h_.size() * 8, strata::rt::CopyDeviceToHost);
    accumulate_profile(prof_h_.data());
}

void Verifier::accumulate_profile(const unsigned long long* stamps) {
    double before[2][kProfPer];
    std::memcpy(before, prof_sum_, sizeof before);
    accumulate_profile_inner(stamps);
    if (last_t_ >= 1 && last_t_ <= strata::kernels::kVerifyLongT) {
        if (prof_t_sum_.empty()) prof_t_sum_.assign((size_t) strata::kernels::kVerifyLongT + 1, {});
        for (int k = 0; k < 2; ++k)
            for (int i = 0; i < kProfPer; ++i) prof_t_sum_[(size_t) last_t_][k][i] += prof_sum_[k][i] - before[k][i];
        ++prof_t_win_[last_t_];
    }
}

void Verifier::accumulate_profile_inner(const unsigned long long* stamps) {
    const ModelGeometry& g = *g_;
    const int64_t L = g.n_layers;
    auto at = [&](int64_t l, int i) { return stamps[(size_t) (l * kProfPer + i)]; };
    // D8: the derived columns below read stamps the hc-read kernels write themselves or the next
    // layer's first.  A slot no kernel stamped is 0 and its unsigned difference wrapped to ~1e19 ns -
    // which is why (gap)/head/hc0 printed ~1e14 ms per window.  A missing or out-of-order stamp now
    // contributes nothing.
    const auto gap = [](unsigned long long to, unsigned long long from) {
        return (from != 0 && to != 0 && to >= from) ? (double) (to - from) : 0.0;
    };
    // only this stage's layers [lb_, le_) are ever stamped (a layer split); the head only on the last stage
    for (int64_t l = lb_; l < le_; ++l) {
        const int kind = strata::model::layer_slot_from_geometry(g, l).is_qsa() ? 1 : 0;
        unsigned long long prev = at(l, 0);
        for (int i = 1; i <= 24; ++i) {
            const unsigned long long x = at(l, i);
            if (x == 0 || x < prev) continue;
            prof_sum_[kind][i] += (double) (x - prev);
            prev = x;
        }
        {   // the FFN-side read split: 30 and 31 mark the starts of down and up, 32 ends the read
            const double n1 = gap(at(l, 30), at(l, 16)), d1 = gap(at(l, 31), at(l, 30)), u1 = gap(at(l, 32), at(l, 31));
            if (n1 > 0 && d1 > 0 && u1 > 0) {
                prof_sum_[kind][30] += n1;
                prof_sum_[kind][31] += d1;
                prof_sum_[kind][32] += u1;
                prof_sum_[kind][17] -= gap(at(l, 32), at(l, 16));
            }
            const double rt = gap(at(l, 33), at(l, 32));   // of what is left of 17: the projection + top-k
            if (u1 > 0 && rt > 0) { prof_sum_[kind][33] += rt; prof_sum_[kind][17] -= rt; }
        }
        if (l + 1 < le_) prof_sum_[kind][25] += gap(at(l + 1, 0), at(l, 24));
        const double dn = gap(at(l, 27), at(l, 0)), dd = gap(at(l, 28), at(l, 27)), du = gap(at(l, 1), at(l, 28));
        if (dn > 0 && dd > 0 && du > 0) {   // the split exists: show it split, not twice
            prof_sum_[kind][27] += dn;      // hc-read0: layer entry to down (includes any PLE work)
            prof_sum_[kind][28] += dd;      //           down
            prof_sum_[kind][29] += du;      //           up (through both halves, as before)
            prof_sum_[kind][1] -= gap(at(l, 1), at(l, 0));   // (hc-read0 shown split)
        }
    }
    if (le_ == L) prof_sum_[0][26] += gap(at(L, 1), at(L, 0));
    ++prof_windows_;
}

// 0.1.43 (STRATA_ADAPT_OVERLAP): hold the host until the adaptive tier's copies up to `layer` have landed.  The wait
// is a spin on an atomic the copy stream's host functions raise (no driver call here); 20 s is the window's own limit.
bool Verifier::adapt_gate_wait(int32_t layer, std::string& err) {
    const Clock::time_point t0 = Clock::now();
    uint32_t spins = 0;
    // each tier's counter climbs to the last layer it swaps this round, so an all-layers wait asks for that layer
    const AdaptGate& ag = *adapt_gate_;
    const int32_t want = std::min(layer, ag.last), want_peer = std::min(layer, ag.peer_last);
    const bool wait_main = ag.last >= 0 && ((size_t) layer >= ag.has.size() || ag.has[(size_t) layer] != 0);
    const bool wait_peer = ag.peer_last >= 0 && ((size_t) layer >= ag.peer_has.size() || ag.peer_has[(size_t) layer] != 0);
    bool announced = false;   // the watchdog's label is set only once the wait really starts: no cost when the copies landed
    while ((wait_main && ag.reached() < want) || (wait_peer && ag.peer_reached() < want_peer)) {
        if (!announced) {
            progress_at("verify window: waiting for the adaptive tier's copies of layer", layer);
            announced = true;
        }
        strata_cpu_pause();
        if ((++spins & 1023u) != 0) continue;
        if (Clock::now() - t0 > std::chrono::seconds(20)) {
            // the release drains the window's own streams, never the tier's copy stream: say so, and hand out the
            // gate's words and this window's GPU breadcrumbs (STRATA_VERIFY_TRACE) - the last landed layer is the
            // exact place the stream stopped, which the released window's error line alone never told (#2188's class)
            const int32_t reach = adapt_gate_->reached(), land = adapt_gate_->landed.load();
            const int32_t hl = adapt_gate_->hland != nullptr ? *adapt_gate_->hland : -2;
            if (g_trace) trace_ev("GATE-TIMEOUT", -1, layer, reach);
            std::fprintf(stderr, "strata verify: the adaptive gate waited %lld ms for layer %d: reached %d "
                                 "(atomic %d, copy signal %d) - the tier's copy stream was not drained by the release\n",
                         (long long) ms_since(t0), (int) layer, (int) reach, (int) land, (int) hl);
            if (g_trace) trace_dump(stderr);
            err = "verify: the adaptive tier's copies for layer " + std::to_string(layer) + " never landed" +
                  released_note(release_gpu_waits(5000)) +
                  " (the copy stream itself is not drained: reached " + std::to_string(reach) + " of " +
                  std::to_string(layer) + ", STRATA_VERIFY_TRACE=1 prints where the stream stopped)";
            std::fflush(stderr);
            return false;
        }
    }
    ms_gate += ms_since(t0);
    return true;
}

bool Verifier::handoff_failed(std::string& err) const {
    if (herr_h_ == nullptr || *(const volatile uint32_t*) herr_h_ == 0) return false;
    err = "verify: layer split: the hand-off into layer " + std::to_string(lb_) + " did not arrive within " +
          std::to_string(g_split_wait_ns / 1000000ull) + " ms (STRATA_SPLIT_WAIT_MS); the window was not used. "
          "STRATA_SPLIT_OVERLAP=0 runs the serial order";
    trace_ev("HANDOFF-TIMEOUT", -1, lb_, (int64_t) (g_split_wait_ns / 1000000ull));
    return true;
}

bool Verifier::chain_overlap() const {
    return next_ != nullptr && !cyclic() && hflag_out_h_ != nullptr && hflag_out_d_ != nullptr && hcount_d_ != nullptr &&
           next_->hflag_in_h_ == hflag_out_h_ && next_->device_ != device_ && !next_->ple_stage();
}

bool Verifier::prelaunch(int T, const int32_t* tokens, int64_t pos0, std::string& err) {
    const OnDevice on_device(device_);
    prelaunched_ = 0;
    sel_long_ = select_long_on() && pos0 + T >= select_long_at() ? 1 : 0;   // the variant the previous stage captured
    strata::rt::GraphExec exec_t = ar_off_ ? exec_nr_[sel_long_][T] : exec_[sel_long_][T];   // #871: the variant the previous stage refreshed
    if (T < 1 || T > max_t_ || exec_t == nullptr) { err = "verify: prelaunch before the window was captured"; return false; }
    if (released_.load()) { err = "verify: an earlier window never finished on the GPU (#267); restart the engine"; return false; }
    if (pos0 + T > ss_->qsa_states[ss_->qsa_primary()].max_cells) { err = "verify: the window runs past the context"; return false; }
    if (ss_->shared_kv && !shared_kv_prepare_write(*ss_, pos0, T, (void*) cs_, err)) return false;
    const Clock::time_point t0 = Clock::now();
    stage_inputs(T, tokens, pos0);
    if (trace_h_ != nullptr) std::memset(trace_h_, 0, trace_n_ * 8);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    trace_ev("WINDOW-PRE", -1, -1, pos0 * 16 + T);
    ms_host += ms_since(t0);
    if (h_bal_ != nullptr) std::memset(h_bal_, 0, (size_t) bal_p_.size() * 4 * 8);   // this window's stamps only
    if ((ar_on() || layer_ar_.active) && h_plan_err_ != nullptr) *(volatile uint32_t*) h_plan_err_ = 0;
    // 0.1.43: the same gate run() applies before it launches (the adaptive tier's copies land first)
    if (adapt_gate_ != nullptr && adapt_gate_->active.load(std::memory_order_acquire) && (ar_on() || layer_ar_.active) &&
        !adapt_gate_wait((int32_t) g_->n_layers, err)) return false;
    strata::dispatch::Stats::get().graph_launch(T, ar_on() ? 0 : 1);
    bp_state_.select_solo(/*is_tree=*/false, ar_off_, sel_long_, T);
    const strata::rt::Error le = strata::rt::graph_launch(exec_t, cs_);
    trace_ev("LAUNCHED", -1, -1, (int64_t) le);
    if (le != strata::rt::Ok) { err = std::string("verify: launch: ") + strata::rt::error_string(le); return false; }
    (void) strata::rt::stream_query(cs_);
    prelaunched_ = T;
    return true;
}


bool Verifier::run(int T, const int32_t* tokens, int64_t pos0, PoolMultiFn pool, void* user, int32_t* out,
                   std::string& err) {
    if (ss_ == nullptr || ss_->meta_only) {
        err = "verify: solo run() cannot execute on a metadata-only session (use run_slot_rows)";
        return false;
    }
    const bool measure = spec_measure_;
    // Clear this borrow and propagated stage borrows on every exit.
    struct ProposalBorrow {
        Verifier* verifier;
        bool active;
        ~ProposalBorrow() { if (active) verifier->set_spec_q(nullptr, 0); }
    } proposal_borrow{this, measure};
    if (measure && (T < 1 || T > strata::kernels::kVerifyMaxT ||
                    spec_nq_ < 0 || spec_nq_ > T || (spec_nq_ > 0 && spec_q_ == nullptr))) {
        err = "verify: proposal row count/pointer is invalid"; return false;
    }
    if (measure && (!head_sampling_ || sampling_.greedy || sampling_.temperature <= 0.0f)) {
        err = "verify: proposal requires sampled head"; return false;
    }
    using namespace strata::kernels;
    const OnDevice on_device(device_);
    last_batch_ = false;
    split_logits_materialized_ = false;
    bp_state_.reset_materialized();
    // a cyclic split: which hop of the itinerary this call runs (the caller enters at the first)
    const int hop = (cyclic() && !bypass_loaded_) ? (cyc_entered_ ? cyc_hop_ : 0) : -1;
    cyc_entered_ = false;
    if (hop >= 0) {
        if (hop >= (int) cyc_hops_->size() || (*cyc_hops_)[(size_t) hop].ver != this) {
            err = "verify: the cyclic split's itinerary does not start on this stage";
            return false;
        }
        cyc_visit_ = (*cyc_hops_)[(size_t) hop].visit;
        cyc_select(cyc_visit_);
    }
    const LoopVisit* cvis = hop >= 0 ? &cyc_visits_[(size_t) cyc_visit_] : nullptr;
    if (T < 1 || T > max_t_) { err = "verify: window size out of range"; return false; }
    // a layer split's hand-off buffers hold kVerifyMaxT rows
    if (T > kVerifyMaxT && (next_ != nullptr || lb_ > 0)) { err = "verify: windows past 8 tokens need one stage"; return false; }
    if (released_.load()) { err = "verify: an earlier window never finished on the GPU (#267); restart the engine"; return false; }
    const ModelGeometry& g = *g_;
    SessionState& ss = *ss_;
    if (pos0 + T > ss.qsa_states[ss.qsa_primary()].max_cells) { err = "verify: the window runs past the context"; return false; }
    // the overlapped split launched this stage's window already: keep the graph variant (#871) chosen for it then,
    // or this thread would serve the window as the other variant
    const bool pre = prelaunched_ == T;
    prelaunched_ = 0;
    if (!pre && ss.shared_kv && !shared_kv_prepare_write(ss, pos0, T, (void*) cs_, err)) return false;
    if (!pre && pre_launch_ && !pre_launch_(cs_, err)) return false;   // (a prelaunched window's was served with the first stage's)
    if (!pre) refresh_ar();
    // Layer splits keep their existing STRATA_SELECT_LONG choice on every stage.
    sel_long_ = select_graph(pos0, T, true);
    if (!capture(T, err)) return false;
    if (has_active_tree()) {
        if (!capture_commit_tree(err)) return false;
    } else {
        if (!capture_commit(err)) return false;
    }
    const bool chain = chain_overlap();
    if (chain) {   // capture the next stage's window here, on this thread, so the helper only stages and launches
        const OnDevice on_next(next_->device_);
        next_->refresh_ar();                     // #871: the variant its prelaunch and its run() will both use
        next_->sel_long_ = sel_long_;
        if (!next_->capture(T, err) || !next_->capture_commit(err)) return false;
    }
    VDBG("captured; staging\n");
    const Clock::time_point t0 = Clock::now();
    if (!pre && !staged_) stage_inputs(T, tokens, pos0);
    staged_ = false;
    const bool do_ple = ss.ple.ready() && ple_stage() && (cvis == nullptr || cvis->ple);
    uint32_t ple_rows[kVerifyLongT * PLE_N_HEADS];
    if (do_ple) {
        if (has_active_tree()) {
            const int32_t* tpar = active_tree16_ ? active_tree16_->parent : active_tree_->parent;
            for (int u = 0; u < T; ++u) {
                const int p1 = tpar[u];
                int32_t prev[2];
                if (p1 < 0) {
                    prev[0] = ss.ple_prev[0];
                    prev[1] = ss.ple_prev[1];
                } else {
                    const int p2 = tpar[p1];
                    prev[0] = (p2 < 0) ? ss.ple_prev[1] : tokens[p2];
                    prev[1] = tokens[p1];
                }
                ngram_rows(&tokens[u], prev, 1, ss.ple.consts, ple_rows + u * PLE_N_HEADS);
                ss.ple.table->prefetch_rows(ple_rows + u * PLE_N_HEADS);
            }
        } else {
            int32_t prev[2] = {ss.ple_prev[0], ss.ple_prev[1]};
            for (int t = 0; t < T; ++t) {
                ngram_rows(&tokens[t], prev, 1, ss.ple.consts, ple_rows + t * PLE_N_HEADS);
                prev[0] = prev[1];
                prev[1] = tokens[t];
                ss.ple.table->prefetch_rows(ple_rows + t * PLE_N_HEADS);
            }
        }
    }
    const bool test_stall = g_test_stall > 0 && windows + 1 == g_test_stall;   // #267 test hook (off: false)
    bool flag_raised = false;   // the PLE flag went up before the launch (early_ple_flag_mode)
    bool& graph_launched = has_active_tree()
        ? (ar_off_ ? launched_tree_nr_[sel_long_][T] : launched_tree_[sel_long_][T])
        : (ar_off_ ? launched_nr_[sel_long_][T] : launched_[sel_long_][T]);
    const bool dev_pcie_run = device_pcie_fill_active(/*batch_rec=*/false, active_tree_ != nullptr,
                                                      loop_adapter().loaded() && !bypass_loaded_);
    const bool layer_ar_ple = strata::core::layer_ar_pre_gather_ple(layer_ar_, ar_on(), do_ple);
    if (!pre && ar_on() && !test_stall && (early_ple_flag_mode() == 1 || (early_ple_flag_mode() == 2 && !graph_launched))) {
        if (do_ple) {
            const Clock::time_point tp = Clock::now();
            if (!ss.ple.table->gather_batch(ple_rows, (size_t) T, h_ple_, err)) return false;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            strata_store_fence();
            ms_host += ms_since(tp);
        }
        *(volatile uint32_t*) h_flag_ = 1;
        flag_raised = true;
    } else if (!pre && (peer_autonomous_ || dev_pcie_run || layer_ar_ple) && do_ple) {
        const Clock::time_point tp = Clock::now();
        if (!ss.ple.table->gather_batch(ple_rows, (size_t) T, h_ple_, err)) return false;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        strata_store_fence();
        ms_host += ms_since(tp);
    }
    static const bool probe_on = env_on("STRATA_LAUNCH_PROBE");
    static std::atomic<int> probe_count{0};
    const int probe_idx = probe_on && !pre ? probe_count.fetch_add(1) : -1;
    const bool probe_this = probe_idx >= 0 && probe_idx < 12;
    Clock::time_point probe_t0 = Clock::now();
    if (!pre) {
        if (trace_h_ != nullptr) std::memset(trace_h_, 0, trace_n_ * 8);   // #649: this window's breadcrumbs only
        std::atomic_thread_fence(std::memory_order_seq_cst);
        trace_ev("WINDOW", -1, -1, pos0 * 16 + T);
        ms_host += ms_since(t0);
        VDBG("staged; launching\n");
        if (h_bal_ != nullptr) std::memset(h_bal_, 0, (size_t) bal_p_.size() * 4 * 8);   // this window's stamps only
        if ((ar_on() || layer_ar_.active) && h_plan_err_ != nullptr) *(volatile uint32_t*) h_plan_err_ = 0;
        // 0.1.43: with the all-resident graph the host serves no layer, so nothing can hold a layer back: every copy first
        if (adapt_gate_ != nullptr && adapt_gate_->active.load(std::memory_order_acquire) && (ar_on() || layer_ar_.active) &&
            !adapt_gate_wait((int32_t) g.n_layers, err)) return false;
        strata::dispatch::Stats::get().graph_launch(T, ar_on() ? 0 : 1);
        const int G_launch = has_active_tree() ? 1 : (groups_[T] > 0 ? groups_[T] : 1);
        if (peer_ != nullptr && peer_->valid() && peer_autonomous_) {
            if (!peer_->launch_window(parity_, lb_, le_, T, (int) ss_->k, 1, G_launch)) {
                err = "verify: peer autonomous window launch failed";
                return false;
            }
        }
        strata::rt::GraphExec run_exec = has_active_tree()
            ? (ar_off_ ? exec_tree_nr_[sel_long_][T] : exec_tree_[sel_long_][T])
            : (ar_off_ ? exec_nr_[sel_long_][T] : exec_[sel_long_][T]);
        bp_state_.select_solo(has_active_tree(), ar_off_, sel_long_, T);
        const strata::rt::Error le = strata::rt::graph_launch(run_exec, cs_);
        trace_ev("LAUNCHED", -1, -1, (int64_t) le);
        graph_launched = true;
        if (le != strata::rt::Ok) { if (peer_autonomous_) (void) release_gpu_waits(1000); err = std::string("verify: launch: ") + strata::rt::error_string(le); return false; }
        (void) strata::rt::stream_query(cs_);
        VDBG("launched\n");
    }
    // The overlapped split: the next stage's window is staged and launched on a helper thread while this thread
    // serves this stage's layers; its graph waits on the GPU for this stage's hand-off flag.  The guard joins the
    // helper on every return, and on an early return (an error after the launch) releases the next stage's GPU
    // waits so no spin kernel outlives the window (#267).
    struct NextLaunch {
        Verifier* next = nullptr;
        std::thread th;
        bool ok = true;
        bool handed = false;
        std::string err;
        bool join(std::string& e) {
            if (th.joinable()) th.join();
            if (!ok) e = err;
            return ok;
        }
        ~NextLaunch() {
            if (th.joinable()) th.join();
            if (next != nullptr && !handed) (void) next->release_gpu_waits(5000);
        }
    } nl;
    if (chain) {
        nl.next = next_;
        nl.th = std::thread([&nl, T, tokens, pos0] { nl.ok = nl.next->prelaunch(T, tokens, pos0, nl.err); });
    }
    volatile uint32_t* const seq = h_seq_;
    volatile uint32_t* const flag = h_flag_;
    const int G = has_active_tree() ? 1 : (groups_[T] > 0 ? groups_[T] : 1);
    const int gtb[2] = {0, (T + 1) / 2}, gte[2] = {G == 2 ? (T + 1) / 2 : T, T};
    const auto run_plan = cvis != nullptr ? cvis->steps
                                          : strata::kernels::build_loop_schedule(g.n_layers, g.qsa_interval, lb_, le_,
                                                                                 bypass_loaded_);
    const int64_t steps = layer_ar_.active ? layer_ar_.step_count(G) : (int64_t) run_plan.size() * G;
    if (ar_on() && !test_stall) {
        if (flag_raised) {
            // up before the launch (early_ple_flag_mode)
        } else if (do_ple) {
            const Clock::time_point tp = Clock::now();
            if (!ss.ple.table->gather_batch(ple_rows, (size_t) T, h_ple_, err)) {
                (void) release_gpu_waits(5000);
                return false;
            }
            std::atomic_thread_fence(std::memory_order_seq_cst);
            strata_store_fence();
            *flag = 1;
            ms_host += ms_since(tp);
        } else {
            *flag = 1;
        }
    } else if (peer_autonomous_) {
        // PLE rows already gathered before graph and peer launch
    } else
    for (int64_t k = 0; k < steps; ++k) {
        const int64_t l = layer_ar_.active ? layer_ar_.layer_for_step(k, G) : run_plan[(size_t) (k / G)].layer;
        const int grp = (int) (k % G);
        const uint32_t want = (uint32_t) (k + 1);
        const Clock::time_point a = Clock::now();
        auto last_flush = a;
        uint32_t spins = 0;
        progress_at("verify window: waiting for the GPU to reach layer", l);
        const auto verify_timeout = [] {
            constexpr int kDefSec = 20;
            const char* e = std::getenv("STRATA_VERIFY_TIMEOUT_S");
            const int s = (e != nullptr && e[0] != '\0') ? std::atoi(e) : kDefSec;
            return std::chrono::seconds(s > 0 ? s : kDefSec);
        }();
        bool republished = false;
        while (*seq < want) {
            strata_cpu_pause();
            if ((++spins & 1023u) != 0) continue;
            const auto now = Clock::now();
            if (now - last_flush > std::chrono::microseconds(2000)) {
                last_flush = now;
                const strata::rt::Error q = strata::rt::stream_query(cs_);
                if (q != strata::rt::ErrorNotReady && *seq < want) {
                    trace_ev("NEVER-RANG", k, l, (int64_t) q);
                    trace_dump(stderr);
                    err = "verify: layer " + std::to_string(l) + " never rang (" +
                          (q == strata::rt::Ok ? std::string("graph finished") : std::string(strata::rt::error_string(q))) + ")";
                    return false;
                }
            }
            if (now - a > verify_timeout) {
                // #5718: before declaring an unrecoverable timeout on an alive GPU delayed by memory reclaim or
                // WC/PCIe visibility, re-publish the already-served flags with a full fence and grant a 5 s grace.
                if (!republished && want > 1) {
                    republished = true;
                    const uint32_t prev = want - 1;
                    if (h_flagA_ != nullptr && *(volatile uint32_t*) h_flagA_ >= prev) *(volatile uint32_t*) h_flagA_ = *(volatile uint32_t*) h_flagA_;
                    if (h_flagB_ != nullptr && *(volatile uint32_t*) h_flagB_ >= prev) *(volatile uint32_t*) h_flagB_ = *(volatile uint32_t*) h_flagB_;
                    if (*flag >= prev) *flag = *flag;
                    std::atomic_thread_fence(std::memory_order_seq_cst);
                    strata_store_fence();
                    (void) strata::rt::stream_query(cs_);
                    trace_ev("RETRY-PUBLISH", k, l, (int64_t) std::chrono::duration_cast<std::chrono::milliseconds>(now - a).count());
                    continue;
                }
                if (now - a <= verify_timeout + std::chrono::seconds(5)) continue;
                // #267: the caller ends the engine; no spin kernel may outlive it
                trace_ev("TIMEOUT", k, l, (int64_t) strata::rt::stream_query(cs_));
                if (g_trace) {
                    diag(stderr);   // the words and the breadcrumbs before the release ...
                    const bool drained = release_gpu_waits(5000);
                    trace_dump(stderr);   // ... and after it: did the GPU move once its waits were raised?
                    err = "verify: timed out at layer " + std::to_string(l) + released_note(drained);
                    return false;
                }
                err = "verify: timed out at layer " + std::to_string(l) + released_note(release_gpu_waits(5000));
                return false;
            }
        }
        strata_load_fence();   // the layer rang: the GPU's activations are read after it (a no-op on x86)
        const Clock::time_point b = Clock::now();
        if (dev_pcie_run && h_dev_skip_ != nullptr && (size_t) k < dev_skip_n_ &&
            ((const volatile uint32_t*) h_dev_skip_)[k] != 0u) {
            if (g_trace) trace_ev("DEV-PCIE-SKIP", k, l, (int64_t) std::chrono::duration_cast<std::chrono::microseconds>(b - a).count());
            ms_wait += std::chrono::duration<double, std::milli>(b - a).count();
            continue;
        }
        if (probe_this && k == 0)
            std::fprintf(stderr, "strata tdr-probe: window %d T=%d: the first doorbell (layer %lld) seen %.2f ms after the launch began\n", probe_idx, T,
                         (long long) l, ms_since(probe_t0));
        if (g_trace) trace_ev("RANG", k, l, (int64_t) std::chrono::duration_cast<std::chrono::microseconds>(b - a).count());
        VDBG("layer %lld rang\n", (long long) l);
        if (adapt_gate_ != nullptr && adapt_gate_->active.load(std::memory_order_acquire) && l >= 0 &&
            (((size_t) l < adapt_gate_->has.size() && adapt_gate_->has[(size_t) l] != 0) ||
             ((size_t) l < adapt_gate_->peer_has.size() && adapt_gate_->peer_has[(size_t) l] != 0)) &&
            !adapt_gate_wait((int32_t) l, err)) return false;
        cur_layer_ = want - 1;
        set_plan_slot(grp);
        sink_.host_zeroes_hits = dev_pcie_run;
        sink_.want_flag = (k == 0 && do_ple && !dev_pcie_run && !layer_ar_ple) ? 0u : want;
        sink_.peer_signals_flag = false;
        const int tb = gtb[grp], n = gte[grp] - gtb[grp];
        progress_at("verify window: the CPU experts of layer", l);
        if (remote_opt_) remote_opt_->begin(h_w_ + (size_t) tb * ss.k, tb, n);
        if (pool != nullptr)
            pool(user, h_x_ + (size_t) tb * g.n_embd, h_ids_ + (size_t) tb * ss.k, n, ss.k,
                 h_ymiss_ + (size_t) tb * ss.k * g.n_embd, l);
        if (remote_opt_) remote_opt_->end();
        VDBG("layer %lld served\n", (long long) l);
        if (g_trace) trace_ev(*(volatile uint32_t*) h_flagA_ == want ? "SERVED" : "SERVED-NO-PLAN-YET", k, l,
                              (int64_t) ms_since(b));   // aux: ms the CPU experts took
        progress_tick();
        std::atomic_thread_fence(std::memory_order_seq_cst);
        strata_store_fence();
        if (h_bal_ != nullptr) {   // set_pcie_balance: the step's plan, its CPU and its PCIe experts
            const size_t bi = (size_t) ((k / G) * 2 + grp);
            bal_ok_[bi] = *(volatile uint32_t*) h_flagA_ == want;
            bal_nc_[bi] = bal_ok_[bi] ? sink_.cpu_jobs : 0;
            bal_np_[bi] = bal_ok_[bi] ? sink_.counts[2] : 0;
            sink_.cpu_jobs = 0;
        }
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
        // Layer 1's pre(1, 0) copies h_ple_ -> ple_ after Layer 0's wait_flag_ge(m_flag_, 1).
        // By collecting PLE here at k == 0 (after publishing flagA/flagB for Layer 0 so the GPU can run
        // Layer 0's VRAM experts, and before raising *flag = 1), the NVMe PLE reads overlap with both
        // MtpDrafter::draft and Layer 0's attention + router + expert execution!
        if (k == 0 && do_ple && !dev_pcie_run && !layer_ar_ple) {
            const Clock::time_point tp = Clock::now();
            if (!ss.ple.table->gather_batch(ple_rows, (size_t) T, h_ple_, err)) return false;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            strata_store_fence();
            ms_host += ms_since(tp);
        }
        if (!(test_stall && k + 1 == steps)) {
            if (!sink_.peer_signals_flag) *flag = want;
        }
        if (h_bal_ != nullptr) bal_p_[(size_t) ((k / G) * 2 + grp)] = ms_since(b);
        ms_wait += std::chrono::duration<double, std::milli>(b - a).count();
        ms_pool += ms_since(b);
    }
    // (#646 staged the next stage's inputs here; 0.1.39b keeps the layer split's order: each stage stages its own)
    if (chain) {
        // The overlapped split: no host sync between the stages.  The next stage's GPU starts on this stage's flag;
        // this thread goes straight to serving the next stage's layers, and syncs this stage once the chain is done.
        if (!nl.join(err)) return false;
        nl.handed = true;
        ++windows;
        if (tap_fwd_landing_ != nullptr) forward_stage_taps(T, true);
        const bool ok = next_->run(T, tokens, pos0, pool, next_user_, out, err);
        const OnDevice back(device_);
        const strata::rt::Error se = strata::rt::stream_sync(cs_);
        if (copy_used_) {
            strata::rt::stream_sync(copy_);
            copy_used_ = false;
        }
        if (!ok) return false;
        if (se != strata::rt::Ok) { err = std::string("verify: ") + strata::rt::error_string(se); return false; }
        if (handoff_failed(err)) return false;   // a middle stage of three or more: its own hand-in
        if ((ar_on() || layer_ar_.active) && h_plan_err_ != nullptr && *(volatile uint32_t*) h_plan_err_ != 0) {   // #871, as below
            *(volatile uint32_t*) h_plan_err_ = 0;
            err = "verify: the all-resident plan met an expert that is not in VRAM (the residency table changed during the window)";
            return false;
        }
        commit_pending_ = false;
        if (prof_on_ && G == 1) collect_profile();
        if (tap_split_ && !batch_rec_) tap_write(T, tokens, pos0);   // the chain is synced: every stage's taps are final
        return true;
    }
    progress_at("verify window: waiting for the GPU to finish the window (flags A/B/M raised)", (int64_t) T);
    // #267: a window the GPU never finishes (a spin kernel that never sees its flag) holds the host here; the stall
    // watchdog then releases every verifier's GPU waits (release_live_verifiers) before it ends the engine, so no
    // spin kernel outlives the process - the case that left Windows GPUs "lost" until a power cycle.  The wait
    // itself stays a blocking sync: a cudaStreamQuery poll here cost IQ3_S ~3% decode (a core calling the driver
    // beside the expert workers).
    trace_ev("SYNC", -1, -1, 0);
    const strata::rt::Error se = strata::rt::stream_sync(cs_);
    trace_ev("SYNCED", -1, -1, (int64_t) se);
    if (se != strata::rt::Ok) { err = std::string("verify: ") + strata::rt::error_string(se); return false; }
    if (handoff_failed(err)) return false;   // a stale hand-off: nothing of this window is used
    if ((ar_on() || layer_ar_.active) && h_plan_err_ != nullptr && *(volatile uint32_t*) h_plan_err_ != 0) {   // #871: refresh_ar saw the table whole
        *(volatile uint32_t*) h_plan_err_ = 0;
        err = "verify: the all-resident plan met an expert that is not in VRAM (the residency table changed during the window)";
        return false;
    }
    commit_pending_ = false;
    progress_at("verify window: waiting for the expert copies", (int64_t) T);
    if (copy_used_) {
        strata::rt::stream_sync(copy_);   // no host function of this window may raise flag B in the next one
        copy_used_ = false;
    }
    if (h_bal_ != nullptr && !all_resident_ && !bal_paused_) pcie_balance_window(steps, G);
    if (prof_on_ && G == 1) collect_profile();   // the window's GPU stage stamps
    // ---- a sampled or penalized request: the head's sampling again, host-side so its parameters are this call's
    // own (a captured kernel would replay the same draws forever).  Row t's draw is Philox(seed, pos0 + t): tied to
    // the POSITION it samples, not to how the text was cut into windows, so a seed replays the same text whatever
    // the drafts were. Exact: a rejected row's draw is discarded, and no kept decision depends on a reused draw.
    if (cvis != nullptr && !cvis->head) {   // a cyclic visit before the last: the next hop reads its hand-off
        if (cvis->owner_first) ++windows;
        Verifier* nv = (*cyc_hops_)[(size_t) hop + 1].ver;
        nv->cyc_hop_ = hop + 1;
        nv->cyc_entered_ = true;
        if (!nv->run(T, tokens, pos0, pool, user, out, err)) return false;
        if (hop == 0 && tap_split_ && !batch_rec_) tap_write(T, tokens, pos0);
        return true;
    }
    if (cvis == nullptr && le_ < g.n_layers) {   // a layer split's earlier stage: the hand-off is written (synced above)
        ++windows;
        if (tap_fwd_landing_ != nullptr) forward_stage_taps(T, false);
        if (next_ != nullptr && !next_->run(T, tokens, pos0, pool, next_user_, out, err)) return false;
        // a layer split's first stage owns STRATA_TAP_FILE: it writes once the rest of the chain has run
        if (tap_split_ && !batch_rec_) tap_write(T, tokens, pos0);
        return true;
    }
    // ---- 4-1/4-2: serve's token mask (token_mask.hpp), all of the window's mask rows.  The mask is applied to
    // the head logits BEFORE the request's sampler runs, so every pick reads the masked distribution: plain
    // sampling and the greedy argmax directly, and the STRATA_SPEC_PROB path through sample_tokens_spec - that
    // path judges the drafts by rejection sampling against THESE logits, so the same accept rule the free MTP
    // path uses applies to the masked target automatically (a draft the mask forbids has masked probability 0
    // and is always rejected; the residual is drawn from the masked distribution).  Host-side for now: D2H the
    // mask's rows, set the outside tokens to kMaskedLogit, H2D them back - the row-0 dance of mask=1 widened.
    // tmask_ holds tmask_rows_ rows of tmask_words_ words (the MKN layout); row t is words + t * n_words.
    const bool tmask_on = tmask_ != nullptr && head_logits_ != nullptr && n_vocab_ > 0;
    const int tmask_rows = tmask_on ? std::min(tmask_rows_ > 0 ? tmask_rows_ : 1, T) : 0;   // 2-arg call: 1 row
    if (tmask_on) {
        ensure_full_logits(T, false);
        ensure_head_logits(T, false);
        const size_t row_bytes = (size_t) n_vocab_ * sizeof(float);
        const size_t bytes = (size_t) tmask_rows * row_bytes;
        tmask_row_.resize((size_t) tmask_rows * n_vocab_);
        if (strata::rt::memcpy_async(tmask_row_.data(), head_logits_, bytes, strata::rt::CopyDeviceToHost, cs_) != strata::rt::Ok ||
            strata::rt::stream_sync(cs_) != strata::rt::Ok) {
            err = "verify: reading the head logits for the token mask failed";
            return false;
        }
        for (int t = 0; t < tmask_rows; ++t)
            if (mask_apply_row(tmask_row_.data() + (size_t) t * n_vocab_, n_vocab_,
                               tmask_ + (int64_t) t * tmask_words_, tmask_words_) == 0) {
                err = "verify: the token mask allows no token (row " + std::to_string(t) + ")";
                return false;
            }
        if (strata::rt::memcpy_async(head_logits_, tmask_row_.data(), bytes, strata::rt::CopyHostToDevice, cs_) != strata::rt::Ok) {
            err = "verify: writing the masked head logits failed";
            return false;
        }
    }
    const bool sampled = !sampling_.greedy && sampling_.temperature > 0.0f;
    if (head_sampling_ && (sampled || hist_d_ != nullptr || sampling_.logit_bias != nullptr)) {
        ensure_full_logits(T, false);
        ensure_head_logits(T, false);
        SamplerParams sp = sampling_;
        sp.counter = (uint64_t) pos0;
        // STRATA_SPEC_PROB: the drafter's q lists for this window, judged by rejection sampling (spec_prob.hpp)
        bool judged = false;
        if (sampled && (measure || (spec_q_ != nullptr && spec_nq_ > 0 && T > 1)) && T <= kVerifyMaxT) {
            if (d_spec_ == nullptr &&
                strata::rt::malloc((void**) &d_spec_, (size_t) kVerifyMaxT * (1 + strata::core::kSpecQStride) * sizeof(int32_t)) !=
                    strata::rt::Ok) {
                (void) strata::rt::last_error();
                d_spec_ = nullptr;
            }
            if (d_spec_ != nullptr) {
                const int nq = measure ? spec_nq_ : std::min(spec_nq_, T - 1);
                int32_t* d_q = d_spec_ + kVerifyMaxT;
                if ((T == 1 || strata::rt::memcpy_async(d_spec_, tokens + 1, (size_t) (T - 1) * sizeof(int32_t), strata::rt::CopyHostToDevice, cs_) ==
                        strata::rt::Ok) &&
                    (nq == 0 || strata::rt::memcpy_async(d_q, spec_q_, (size_t) nq * strata::core::kSpecQStride * sizeof(int32_t),
                                               strata::rt::CopyHostToDevice, cs_) == strata::rt::Ok))
                    judged = measure
                        ? sample_tokens_proposal(head_logits_, T, (int) n_vocab_, hist_d_, hist_len_, sp,
                                                 d_spec_, d_q, nq, m_out_, cs_)
                        : sample_tokens_spec(head_logits_, T, (int) n_vocab_, hist_d_, hist_len_, sp,
                                             d_spec_, d_q, nq, m_out_, cs_);
            }
        }
        spec_q_ = nullptr;
        spec_nq_ = 0;
        if (measure && !judged) {
            (void) strata::rt::stream_sync(cs_);
            err = "verify: proposal sampler unavailable or allocation/copy/launch failed";
            return false;
        }
        if (judged) ++spec_windows;
        else sample_tokens(head_logits_, T, (int) n_vocab_, hist_d_, hist_len_, sp, m_out_, cs_);
        if (strata::rt::stream_sync(cs_) != strata::rt::Ok) {   // m_out_ is the mapped h_out_: synced, it is readable
            err = "verify: the head sampling failed";
            return false;
        }
    } // <- head sampling ends here
    if (tmask_on) {   // 4-2: the mask's rows read the masked logits above.  A sampled/penalized request was
                      // already picked there; a greedy one (or a window whose head sampling is off) picks here,
                      // with the request's own sampler - the masked argmax for greedy, exact per row.
        if (!(head_sampling_ && (sampled || hist_d_ != nullptr))) {
            SamplerParams msp = sampling_;
            msp.counter = (uint64_t) pos0;
            sample_tokens(head_logits_, tmask_rows, (int) n_vocab_, hist_d_, hist_len_, msp, m_out_, cs_);
            if (strata::rt::stream_sync(cs_) != strata::rt::Ok) {
                err = "verify: the masked head sampling failed";
                return false;
            }
        }
        {   // the sampler's inverse-CDF can fall past the allowed tokens on rounding: never emit a masked one
            volatile int32_t* o = (volatile int32_t*) h_out_;
            for (int t = 0; t < tmask_rows; ++t) {
                if (mask_allows(tmask_ + (int64_t) t * tmask_words_, tmask_words_, o[t])) continue;
                const int32_t best = mask_argmax(tmask_row_.data() + (size_t) t * n_vocab_, n_vocab_,
                                                 tmask_ + (int64_t) t * tmask_words_, tmask_words_);
                static bool said = false;
                if (!said) { said = true; std::fprintf(stderr, "strata serve: token mask: row %d: the sampler picked %d outside the mask; took %d (the best allowed)\n", t, (int) o[t], (int) best); }
                o[t] = best;
            }
        }
        // 4-3 (the part Phase 4 may only point at): the host rewrites above land in the MAPPED h_out_ before
        // run()'s `out[t] = h_out_[t]` copy a few lines below, so the caller - generate.cpp's adoption loop, the
        // emitted text and the next window's mtp.draft()/chain_launch input, all read after run() returns -
        // sees the post-mask picks.  The sites that read h_out_/m_out_ WITHOUT this block are pl_finish() (the
        // pipelined window: no mask block at all - safe today only because generate.cpp forces a masked
        // request serial, pl_serial(req_mask)) and run_slots/run_slot_rows (the batch path, which never takes
        // the mask).  If a later change pipelines or batches a masked window, the next window's MTP draft
        // computation must not read m_out_/head_logits_ before these host writes are ordered - that ordering
        // guarantee is Phase 5's (t_272c470b), not to be fixed here.
    }
    if (measure) {
        for (int t = 0; t < T; ++t)
            if (((volatile int32_t*) h_out_)[t] == strata::core::proposal::kProposalSamplerErrorToken) {
                err = "verify: invalid proposal candidate or zero NULL residual";
                return false;
            }
    }
    for (int t = 0; t < T; ++t) out[t] = ((volatile int32_t*) h_out_)[t];
    if (tap_file_ != nullptr && !batch_rec_) tap_write(T, tokens, pos0);
    note_nonfinite(T, nullptr);
    // STRATA_LOGITS_DUMP=<path> (debug tap, off by default): the window's logits as the sampler saw them, written
    // AFTER the window (the stream is synchronised above and the graph capture is over, so a plain copy is legal -
    // the same place STRATA_DBG_NAN copies from).  One record is
    // {int32 magic, int32 T, int32 n_vocab, int32 record, int64 position}, then T * n_vocab FP32 rows; row 0 is
    // the window's first position (the last prompt token of a prefill), which is what a KL comparison wants.
    if (const char* logits_path = std::getenv("STRATA_LOGITS_DUMP")) {
        static std::FILE* lf = std::fopen(logits_path, "wb");
        static int32_t lrec = 0;
        if (lf != nullptr) {
            ensure_full_logits(T, true);
            ensure_head_logits(T, true);
            std::vector<float> h((size_t) T * (size_t) n_vocab_);
            const strata::rt::Error le = strata::rt::memcpy(h.data(), head_logits_, h.size() * sizeof(float), strata::rt::CopyDeviceToHost);
            if (le == strata::rt::Ok) {
                const int32_t hdr[4] = {0x53474F4C /*"LOGS"*/, T, (int32_t) n_vocab_, lrec++};
                const int64_t hpos = pos0;
                std::fwrite(hdr, sizeof hdr, 1, lf);
                std::fwrite(&hpos, sizeof hpos, 1, lf);
                std::fwrite(h.data(), sizeof(float), h.size(), lf);
                std::fflush(lf);
            } else {
                static bool said = false;
                if (!said) {
                    said = true;
                    std::fprintf(stderr, "strata verify: STRATA_LOGITS_DUMP copy failed: %s\n", strata::rt::error_string(le));
                    (void) strata::rt::last_error();
                }
            }
        }
    }
    if (static const bool dbg = std::getenv("STRATA_DBG_NAN") != nullptr; dbg) {   // debug: the first non-finite head
        static bool reported = false;
        if (!reported) {
            ensure_full_logits(T, true);
            ensure_head_logits(T, true);
            std::vector<float> h((size_t) T * (size_t) n_vocab_);
            strata::rt::memcpy(h.data(), head_logits_, h.size() * 4, strata::rt::CopyDeviceToHost);
            for (int t = 0; t < T && !reported; ++t) {
                int64_t bad = 0;
                for (int64_t v = 0; v < n_vocab_; ++v) bad += !std::isfinite(h[(size_t) t * n_vocab_ + v]);
                if (bad) {
                    reported = true;
                    std::fprintf(stderr, "strata dbg: verify window at position %lld, row %d: %lld of %lld logits non-finite "
                                         "(token out %d)\n", (long long) pos0, t, (long long) bad, (long long) n_vocab_, out[t]);
                }
            }
        }
    }
    VDBG("window done\n");
    if (megakernel_stall_take()) {
        megakernel_off();
        if (hop >= 0) {   // the replay is this hop's, not the itinerary's first
            cyc_hop_ = hop;
            cyc_entered_ = true;
        }
        return run(T, tokens, pos0, pool, user, out, err);
    }
    if (cvis == nullptr || cvis->owner_first) ++windows;
    progress_at("decode");
    progress_beat();
    return true;
}

bool Verifier::megakernel_stall_take() {
    if (h_mk_stall_ == nullptr) return false;
    const unsigned w = *(volatile unsigned*) h_mk_stall_;
    if (w == 0u) return false;
    std::fprintf(stderr, "strata verify: STRATA_MEGAKERNEL: phase %u stalled on CUDA%d (WDDM/occupancy guard); "
                         "disabling megakernel and replaying window with plain kernels\n", w - 1u, device_);
    *(volatile unsigned*) h_mk_stall_ = 0u;
    return true;
}

void Verifier::megakernel_off() {
    g_mk_off.store(true, std::memory_order_relaxed);
    const OnDevice on(device_);
    if (cs_) (void) strata::rt::stream_sync(cs_);
    mk_in_graph_ = false;
    {
        bool any_tree = false;
        for (int s = 0; s < 2 && !any_tree; ++s)
            for (int t = 0; t <= strata::spec::TreePlan::kMaxT; ++t)
                if (exec_tree_[s][t] != nullptr || exec_tree_nr_[s][t] != nullptr) { any_tree = true; break; }
        if (!any_tree) {
            solo_layer_ar_captured_ = false;
            solo_layer_ar_active_ = false;
            solo_layer_ar_mask_ = 0;
        }
    }
    const bool was_bypass = bypass_loaded_;
    if (was_bypass) select_loop_bypass(false);
    for (auto& row : exec_)
        for (auto& e : row)
            if (e != nullptr) { (void) strata::rt::graph_exec_destroy(e); e = nullptr; }
    for (auto& row : exec_nr_)
        for (auto& e : row)
            if (e != nullptr) { (void) strata::rt::graph_exec_destroy(e); e = nullptr; }
    for (size_t v = 0; v < cyc_graphs_.size(); ++v) {
        if ((int) v == cyc_loaded_) { cyc_graphs_[v] = CycGraphs{}; continue; }
        for (auto* tab : {&cyc_graphs_[v].exec, &cyc_graphs_[v].exec_nr})
            for (auto& row : *tab)
                for (auto& e : row)
                    if (e != nullptr) { (void) strata::rt::graph_exec_destroy(e); e = nullptr; }
    }
    for (auto* tab : {&bypass_graphs_.exec, &bypass_graphs_.exec_nr})
        for (auto& row : *tab)
            for (auto& e : row)
                if (e != nullptr) { (void) strata::rt::graph_exec_destroy(e); e = nullptr; }
    if (was_bypass) select_loop_bypass(true);
}

// set_pcie_balance: each stamped step's times into the model's fits (PcieModel::sample), solved once a window.
void Verifier::pcie_balance_window(int64_t steps, int G) {
    const volatile unsigned long long* st = h_bal_;
    PcieModel& M = *bal_;
    for (int64_t k = 0; k < steps; ++k) {
        const size_t i = (size_t) ((k / G) * 2 + k % G);
        if (!bal_ok_[i]) continue;
        const unsigned long long ta = st[4 * i], tb = st[4 * i + 1], tw = st[4 * i + 2];
        if (ta == 0 || tb < ta || tw < tb || tw - ta > 1000000000ull) continue;   // not stamped in this window
        M.sample(bal_nc_[i], bal_np_[i], bal_p_[i], (double) (tw - ta) * 1e-6);
    }
    M.solve();
}

void Verifier::set_plan_slot(int grp) {
    const int64_t cap = sink_.cap;
    int32_t* base = h_plan_ + (size_t) grp * (size_t) plan_i32_;
    const int64_t i32 = 4 + (cap + 1) + cap + cap;
    const int64_t ptr_off = (i32 + 1) & ~1ll;
    sink_.counts = base;
    sink_.start = base + 4;
    sink_.dst = sink_.start + cap + 1;
    sink_.tok = sink_.dst + cap;
    sink_.ptr = (unsigned long long*) (base + ptr_off);
    sink_.ptr2 = sink_.ptr + cap;
    sink_.start2 = base + ptr_off + 4 * cap;
    sink_.dst2 = (unsigned long long*) (base + dst2_off_);
    const int G = last_batch_ ? 1 : (groups_[last_t_] > 0 ? groups_[last_t_] : 1);
    const int64_t per = G == 2 ? staging_blobs_ / 2 : staging_blobs_;
    sink_.staging = (unsigned long long) (staging_ + (size_t) (grp * per) * strata::kernels::cpu::expert_layout().max_blob);
    sink_.device_hits_only = !last_batch_ && device_hits_active();
    sink_.host_zeroes_hits = false;
    sink_.staging_cap = per;
    const int tb = G == 2 && grp == 1 ? (last_t_ + 1) / 2 : 0;
    // STRATA_P2P_DECODE_SCATTER=1 (opt-in; #6023 had it always on): the decode peer writes its experts' outputs straight into this
    // buffer over P2P (expert_pool_dispatch_multi); unset, they come back through the host as before.
    static const bool p2p_scatter = [] {
        const char* v = std::getenv("STRATA_P2P_DECODE_SCATTER");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    sink_.hit_out_dev = (p2p_scatter && hit_out_ != nullptr && ss_ != nullptr && g_ != nullptr)
                            ? hit_out_ + (size_t) tb * ss_->k * g_->n_embd
                            : nullptr;
}

// Flag B only rises: a host function of an earlier layer may run after a later layer already raised it directly.
void Verifier::raise_flag(uint32_t* flag, uint32_t value) { strata::core::flag_raise_max(flag, value); }

// Flag B for layer `want - 1`, behind every copy queued on the copy stream (PR #5096, @AlanJager).  The counter only
// rises and the graph waits for "flag B >= layer + 1", so raising it on the spot for a layer with nothing to copy
// releases an earlier layer (or the other token group of a split window) whose uploads are still in flight.
void Verifier::raise_flag_b_ordered(uint32_t want) {
    FlagSet& fs = flag_sets_[(want - 1) % (sizeof flag_sets_ / sizeof flag_sets_[0])];
    const strata::rt::Error e = strata::core::raise_flag_b_ordered(copy_used_, copy_, &fs, h_flagB_, want, m_flagB_);
    if (e != strata::rt::Ok) {
        // The flag was not raised: the consumers must not be released to staging that is still being written.
        std::fprintf(stderr, "strata DMA: ordered flag B completion failed: %s\n", strata::rt::error_string(e));
        std::fflush(stderr);
        release_gpu_waits(5000);
        std::abort();
    }
}

// Plan v0.3 P6: the PCIe share by DMA.  The copy engine moves the blobs while the CPU computes its own share and the
// GPU its VRAM experts; a host function raises flag B when they have landed (the graph waits for it before the PCIe
// groups).  Staging is split between the two token groups of a split window.
void Verifier::fetch_dma(void* ctx, const uint8_t* const* src, int n, size_t bytes) {
    Verifier* v = (Verifier*) ctx;
    const uint32_t want = v->cur_layer_ + 1;
    if (n <= 0) { v->raise_flag_b_ordered(want); return; }   // an empty plan stays behind the copies already queued
    v->copy_used_ = true;
    uint8_t* stage = (uint8_t*) v->sink_.staging;                  // this group's half in a split window
    // STRATA_DMA_BATCH (midhatn's #807, F12): the group's independent uploads (staging or direct dst2 cache-slot
    // admissions) go through copy_expert_blobs, which checks every submission result and fails closed so flag B never
    // releases consumers to expert weights that were not copied.
    const int batch_mode = strata::core::dma_batch_mode();
    const auto copied = strata::core::copy_expert_blobs(stage, src, n, bytes, v->copy_, batch_mode, v->sink_.dst2);
    if (copied != strata::rt::Ok) {
        std::fprintf(stderr, "strata DMA: expert upload failed: %s\n", strata::rt::error_string(copied));
        std::fflush(stderr);
        v->release_gpu_waits(5000);
        std::abort();
    }
    v->raise_flag_b_ordered(want);   // copy_used_ is set: the host function runs after this group's uploads
}

void Verifier::publish_plan(void* ctx) {
    Verifier* v = (Verifier*) ctx;
    strata_store_fence();
    *(volatile uint32_t*) v->h_flagA_ = v->cur_layer_ + 1;
}

void Verifier::ensure_head_logits(int T, bool sync) const {
    if (!bp_state_.needs_materialize() || T < 1 ||
        head_ == nullptr || !head_->loaded() || head_mixed_ == nullptr || head_logits_ == nullptr)
        return;
    const OnDevice on_device(device_);
    const int64_t N = g_->n_embd;
    // Materialize in chunks of xq_'s full capacity (min(max_t_, kVerifyMaxT)) rather than kFusedGrMaxT (=8),
    // avoiding redundant ceil(T/8)x output.weight reads on wide non-greedy windows.
    const int step = std::max(1, std::min(max_t_, strata::kernels::kVerifyMaxT));
    for (int h0 = 0; h0 < T; h0 += step) {
        const int HT = std::min(T - h0, step);
        strata::kernels::native_quantize_q8_1(head_mixed_ + (size_t) h0 * N, xq_, (int) N, HT, cs_);
        strata::kernels::native_mmvq(head_->type(), head_->weights(), xq_,
                                     head_logits_ + (size_t) h0 * (size_t) n_vocab_,
                                     (int) N, (int) n_vocab_, HT, cs_);
    }
    if (sync) (void) strata::rt::stream_sync(cs_);
    bp_state_.mark_materialized();
}

bool Verifier::window_logprobs(const int32_t* targets, int T, int64_t pos0, int32_t extra_id, std::FILE* out,
                               std::string& err) {
    if (next_ != nullptr) return next_->window_logprobs(targets, T, pos0, extra_id, out, err);
    const OnDevice on_device(device_);
    if (head_logits_ == nullptr || n_vocab_ <= 0 || T <= 0 || targets == nullptr || out == nullptr) {
        err = "window_logprobs: no head logits for this window";
        return false;
    }
    ensure_head_logits(T, true);
    ensure_full_logits(T, true);
    // run() synchronized cs_ before returning, so the head of this window is complete
    std::vector<float> h((size_t) T * (size_t) n_vocab_);
    if (strata::rt::memcpy(h.data(), head_logits_, h.size() * sizeof(float), strata::rt::CopyDeviceToHost) != strata::rt::Ok) {
        err = "window_logprobs: the head logits copy failed";
        return false;
    }
    // STRATA_FORCE_FAULT=<m>:<bias> (test only, off by default, no output): adds <bias> to the logit of every token id divisible by <m>
    // before the rows are scored, so the token-forcing checker (tools/force_check.py) can be shown to reject a faulty build
    {
        static const std::pair<int64_t, float> fault = [] {
            const char* v = std::getenv("STRATA_FORCE_FAULT");
            long long m = 0;
            float b = 0.0f;
            if (v != nullptr && std::sscanf(v, "%lld:%f", &m, &b) == 2 && m > 0) return std::make_pair((int64_t) m, b);
            return std::make_pair((int64_t) 0, 0.0f);
        }();
        if (fault.first > 0)
            for (int t = 0; t < T; ++t)
                for (int64_t v = 0; v < n_vocab_; v += fault.first) h[(size_t) t * (size_t) n_vocab_ + (size_t) v] += fault.second;
    }
    for (int t = 0; t < T; ++t) {
        const float* row = h.data() + (size_t) t * (size_t) n_vocab_;
        const int32_t tgt = targets[t];
        if (tgt < 0 || (int64_t) tgt >= n_vocab_) continue;
        int64_t top = 0;
        for (int64_t v = 1; v < n_vocab_; ++v)
            if (row[v] > row[top]) top = v;
        const double maxv = row[top];
        const bool has_extra = extra_id >= 0 && (int64_t) extra_id < n_vocab_;
        double sum = 0.0, sum_without = 0.0;   // the second skips extra_id: no cancellation when it holds ~all mass
        for (int64_t v = 0; v < n_vocab_; ++v) {
            const double e = std::exp((double) row[v] - maxv);
            sum += e;
            if (v != (int64_t) extra_id) sum_without += e;
        }
        const double lse = maxv + std::log(sum);
        const double extra = has_extra ? (double) row[extra_id] - lse : NAN;
        const double without = has_extra && tgt != extra_id && sum_without > 0.0
                                   ? (double) row[tgt] - (maxv + std::log(sum_without)) : NAN;
        std::fprintf(out, "%lld\t%d\t%.9f\t%lld\t%.9f\t%d\t%.9f\t%.9f", (long long) (pos0 + t), (int) tgt,
                     (double) row[tgt] - lse, (long long) top, maxv - lse, (int) (top == (int64_t) tgt), extra,
                     without);
        // STRATA_LOGPOS_TOPK=K: the K most likely tokens and their log-probabilities too (`id:logprob`), for a
        // top-k comparison with another engine on the same tokens (docs/UNSLOTH_Q4.md)
        static const int topk = [] {
            const char* v = std::getenv("STRATA_LOGPOS_TOPK");
            return v != nullptr ? std::max(0, std::min(256, std::atoi(v))) : 0;
        }();
        if (topk > 0) {
            std::vector<int32_t> order((size_t) n_vocab_);
            for (int64_t v = 0; v < n_vocab_; ++v) order[(size_t) v] = (int32_t) v;
            std::partial_sort(order.begin(), order.begin() + topk, order.end(),
                              [&](int32_t a, int32_t b) { return row[a] > row[b]; });
            for (int j = 0; j < topk; ++j)
                std::fprintf(out, "\t%d:%.6f", order[(size_t) j], (double) row[order[(size_t) j]] - lse);
        }
        std::fprintf(out, "\n");
    }
    std::fflush(out);
    return true;
}

namespace { bool g_commit_async = false, g_split_commit_async = false; }
void Verifier::set_commit_async(bool on) { g_commit_async = on && std::getenv("STRATA_COMMIT_SYNC") == nullptr; }
void Verifier::set_split_commit_async(bool on) { g_split_commit_async = on; }

bool Verifier::run_tree(int T, const strata::spec::TreePlan& tree, int64_t pos0, PoolMultiFn pool, void* user,
                        int32_t* out, std::string& err) {
    if (T < 2 || T > strata::spec::TreePlan::kMaxT || T > tree.T) {
        err = "verify: run_tree T out of range [2, 8]";
        return false;
    }
    if (next_ != nullptr || lb_ > 0) {
        err = "verify: run_tree requires a single-GPU verifier";
        return false;
    }
    if (ss_->ple.ready() &&
        ((ss_->ple.w.key_bf16 == nullptr && ss_->ple.w.key_native_data == nullptr) ||
         ss_->ple.w.value_bf16 == nullptr)) {
        err = "verify: run_tree requires BF16 or native PLE key and BF16 value weights";
        return false;
    }
    struct Guard {
        const strata::spec::TreePlan*& slot;
        ~Guard() { slot = nullptr; }
    } g{active_tree_};
    active_tree_ = &tree;
    return run(T, tree.tok, pos0, pool, user, out, err);
}

bool Verifier::capture_commit_tree(std::string& err) {
    if (commit_tree_exec_ != nullptr) return true;
    using namespace strata::kernels;
    const ModelGeometry& g = *g_;
    SessionState& ss = *ss_;
    const QsaShapes s = shapes_of(g);
    const int64_t N = g.n_embd, C = g.ssm_conv_channels, HV = g.ssm_v_heads, ID = g.idx_key_dim, MT = max_t_;
    const uint64_t gdn_floats = (uint64_t) strata::model::state_schema_from_geometry(g).recurrent_layer_floats();
    const int64_t TS = (s.idx_block - 1) * ID;
    const int64_t HS = (int64_t) NG_HIST * NG_HC_DIM;

    if (strata::rt::stream_begin_capture(cs_, strata::rt::CaptureModeThreadLocal) != strata::rt::Ok) {
        err = "verify: begin tree commit capture failed";
        return false;
    }
    bool ok = true;
    try {
        copy_i32_from_mapped(d_tree_commit_, m_tree_commit_, 64, cs_);
        copy_i32_from_mapped(commit_, m_commit_, 2 + MT, cs_);
        int64_t n_gdn = 0, n_qsa = 0;
        for (int64_t l = lb_; l < le_; ++l) (strata::model::layer_slot_from_geometry(g, l).is_qsa() ? n_qsa : n_gdn) += 1;

        if (n_gdn > 0) {
            gdn_tree_commit_layers(
                ss.gdn_state, (int64_t) gdn_floats,
                (int64_t) strata::model::state_schema_from_geometry(g).recurrent_floats,
                qkv_L_, MT * C, h_L_, MT * C, gate_L_, beta_L_, MT * HV,
                (int) C, (int) g.ssm_k_heads, (int) HV, (int) n_gdn, d_tree_commit_, cs_);
        }
        if (n_qsa > 0) {
            QsaTreeKvLayers kvl{};
            QsaIndexerLayers il{};
            int nq = 0;
            int64_t mc = -1;
            for (int64_t l = lb_, qi = 0; l < le_; ++l) {
                if (!strata::model::layer_slot_from_geometry(g, l).is_qsa()) continue;
                const WeightRef* wikn = need(LayerView(*wt_, l), "indexer.k_norm.weight", err);
                if (!wikn || nq >= QsaTreeKvLayers::kMax || nq >= QsaIndexerLayers::kMax) { ok = false; break; }
                const QsaState& st = ss.qsa_states[qi];
                mc = st.max_cells;
                kvl.k_pool[nq] = st.k_pool; kvl.v_pool[nq] = st.v_pool;
                kvl.k_q[nq] = st.k_q; kvl.v_q[nq] = st.v_q;
                kvl.k_scale[nq] = st.k_scale; kvl.v_scale[nq] = st.v_scale;
                kvl.k_q4[nq] = st.k_q4; kvl.v_q4[nq] = st.v_q4;
                kvl.page_table[nq] = st.page_table;
                kvl.host[nq] = st.host;
                kvl.mode[nq] = st.kv_hybrid ? 3 : (st.kv_q4 ? 2 : (st.kv_int8 ? 1 : 0));

                il.gamma[nq] = (const float*) wikn->data;
                il.tail_src[nq] = tail_snap_ + (size_t) qi * TS;
                il.tail[nq] = st.idx_tail; il.dead[nq] = st.idx_dead;
                il.pooled[nq] = st.idx_pooled; il.block_pos[nq] = st.idx_block_pos;
                il.page_table[nq] = st.idx_pooled_shared ? st.page_table : nullptr;
                il.pooled_pages[nq] = (st.idx_pooled_shared && st.shared_kv && st.shared_kv->arena)
                                          ? st.shared_kv->arena->total_pages : 0;
                ++nq;
                ++qi;
            }
            if (ok && nq > 0) {
                qsa_tree_compact_kv_layers(kvl, nq, s, d_tree_commit_, cs_);
                qsa_tree_compact_idx_raw_layers(idx_raw_L_, MT * ID, (int) ID, nq, d_tree_commit_, cs_);
                native_qsa_indexer_append_steps_layers(idx_raw_L_, MT * ID, commit_ + 2, 1,
                                                       (int) MT, 0, EPS, il, nq, s, mc, rope_scaling(), cs_);
            }
        }
        if (ok && ss.ple.ready() && ple_stage()) {
            copy_indexed(ss.ple.hist, hist_snap_, HS, commit_ + 1, HS, cs_);
        }
        if (ok && tap_dev_ != nullptr && !tap_layers_.empty()) {
            tap_tree_compact(tap_dev_, (int64_t) tap_layers_.size() * N, d_tree_commit_, cs_);
        }
        if (ok && R_ != nullptr && strata::core::r9700_q4_draft_active()) {
            tap_tree_compact(R_, (int64_t) g.hc * N, d_tree_commit_, cs_);
        }
    } catch (const std::exception& e) {
        err = std::string("verify tree commit: ") + e.what();
        ok = false;
    }
    strata::rt::Graph graph = nullptr;
    const strata::rt::Error ce = strata::rt::stream_end_capture(cs_, &graph);
    if (!ok) {
        if (graph) strata::rt::graph_destroy(graph);
        return false;
    }
    if (ce != strata::rt::Ok) {
        if (graph) strata::rt::graph_destroy(graph);
        err = std::string("verify: tree commit capture: ") + strata::rt::error_string(ce);
        return false;
    }
    const bool made = instantiate_evicting(commit_tree_exec_, graph, {}, "verify: tree commit instantiate: ", err, 0);
    strata::rt::graph_destroy(graph);
    return made;
}

bool Verifier::run_tree16(int T, const strata::spec::TreePlan16& tree, int64_t pos0, PoolMultiFn pool, void* user,
                          int32_t* out, std::string& err) {
    if (!strata::core::r9700_q4_active() && !strata::core::kqp_draft_active()) {
        err = "verify: run_tree16 requires STRATA_R9700_Q4=1 on gfx1201 or STRATA_KQP_CUDA=1 on CUDA";
        return false;
    }
    if (T < 2 || T > strata::spec::TreePlan16::kMaxT || T > max_t_ || T > tree.T) {
        err = "verify: tree16 width out of range";
        return false;
    }
    if (T <= strata::spec::TreePlan::kMaxT && tree.is_linear_prefix(T)) {
        return run(T, tree.tok, pos0, pool, user, out, err);
    }
    if (tree.is_linear_prefix(T)) {
        return run(T, tree.tok, pos0, pool, user, out, err);
    }
    struct Guard16 {
        const strata::spec::TreePlan16*& slot;
        ~Guard16() { slot = nullptr; }
    } guard{active_tree16_};
    active_tree16_ = &tree;
    return run(T, tree.tok, pos0, pool, user, out, err);
}

bool Verifier::commit_tree16(const int32_t* path, int n_keep, std::string& err) {
    const OnDevice on_device(device_);
    if (!strata::core::r9700_q4_active() && !strata::core::kqp_draft_active()) {
        err = "verify: commit_tree16 requires STRATA_R9700_Q4=1 on gfx1201 or STRATA_KQP_CUDA=1 on CUDA";
        return false;
    }
    if (n_keep < 1 || n_keep > last_t_ || n_keep > kTreeCap || path == nullptr) {
        err = "verify: tree16 commit count out of range";
        return false;
    }
    if (!capture_commit_tree(err)) return false;
    const Clock::time_point t0 = Clock::now();
    h_tree_commit_[0] = n_keep;
    h_tree_commit_[1] = (int32_t) last_pos0_;
    for (int k = 0; k < kTreeCap; ++k)
        h_tree_commit_[2 + k] = (k < n_keep) ? path[k] : 0;
    h_commit_[0] = n_keep;
    h_commit_[1] = path[n_keep - 1];
    for (int t = 0; t < max_t_; ++t)
        h_commit_[2 + t] = t < n_keep ? (int32_t) (last_pos0_ + t) : -1;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    const strata::rt::Error le = strata::rt::graph_launch(commit_tree_exec_, cs_);
    if (le != strata::rt::Ok) {
        err = std::string("verify: tree16 commit launch: ") + strata::rt::error_string(le);
        return false;
    }
    const bool non_linear_taps = (tap_dev_ != nullptr && !tap_layers_.empty() && path[n_keep - 1] != n_keep - 1);
    if (!g_commit_async || next_ != nullptr || non_linear_taps) {
        const strata::rt::Error se = strata::rt::stream_sync(cs_);
        if (se != strata::rt::Ok) {
            err = std::string("verify: tree16 commit: ") + strata::rt::error_string(se);
            return false;
        }
    } else {
        const strata::rt::Error re = strata::rt::event_record(commit_done_, cs_);
        if (re != strata::rt::Ok) {
            err = std::string("verify: tree16 commit event: ") + strata::rt::error_string(re);
            return false;
        }
        (void) strata::rt::stream_query(cs_);
        commit_pending_ = true;
    }
    if (ple_stage()) {
        for (int k = 0; k < n_keep; ++k) {
            ss_->ple_prev[0] = ss_->ple_prev[1];
            ss_->ple_prev[1] = last_tokens_[path[k]];
        }
    }
    if (h_cd_omega_ != nullptr) {
        int32_t kept_toks[kTreeCap];
        for (int k = 0; k < n_keep; ++k) kept_toks[k] = last_tokens_[path[k]];
        const auto& la = strata::kernels::loop_adapter();
        loop_cd_in_thinking_ = strata::kernels::loop_think_state_after(
            kept_toks, n_keep, la.think_start_id, la.think_end_id, loop_cd_in_thinking_);
    }
    ms_commit += ms_since(t0);
    return true;
}

bool Verifier::commit_tree(const int32_t* path, int n_keep, std::string& err) {
    const OnDevice on_device(device_);
    if (n_keep < 1 || n_keep > last_t_ || n_keep > strata::spec::TreePlan::kMaxT || path == nullptr) {
        err = "verify: tree commit count out of range";
        return false;
    }
    if (!capture_commit_tree(err)) return false;
    const Clock::time_point t0 = Clock::now();
    h_tree_commit_[0] = n_keep;
    h_tree_commit_[1] = (int32_t) last_pos0_;
    for (int k = 0; k < strata::spec::TreePlan::kMaxT; ++k)
        h_tree_commit_[2 + k] = (k < n_keep) ? path[k] : 0;
    h_commit_[0] = n_keep;
    h_commit_[1] = path[n_keep - 1];
    for (int t = 0; t < max_t_; ++t)
        h_commit_[2 + t] = t < n_keep ? (int32_t) (last_pos0_ + t) : -1;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    const strata::rt::Error le = strata::rt::graph_launch(commit_tree_exec_, cs_);
    if (le != strata::rt::Ok) {
        err = std::string("verify: tree commit launch: ") + strata::rt::error_string(le);
        return false;
    }
    // If non-linear path compacted tap_dev_, sync before DFlash2's separate stream reads tap_dev_.
    const bool non_linear_taps = (tap_dev_ != nullptr && !tap_layers_.empty() && path[n_keep - 1] != n_keep - 1);
    if (!g_commit_async || next_ != nullptr || non_linear_taps) {
        const strata::rt::Error se = strata::rt::stream_sync(cs_);
        if (se != strata::rt::Ok) {
            err = std::string("verify: tree commit: ") + strata::rt::error_string(se);
            return false;
        }
    } else {
        const strata::rt::Error re = strata::rt::event_record(commit_done_, cs_);
        if (re != strata::rt::Ok) {
            err = std::string("verify: tree commit event: ") + strata::rt::error_string(re);
            return false;
        }
        (void) strata::rt::stream_query(cs_);
        commit_pending_ = true;
    }
    if (ple_stage()) {
        for (int k = 0; k < n_keep; ++k) {
            ss_->ple_prev[0] = ss_->ple_prev[1];
            ss_->ple_prev[1] = last_tokens_[path[k]];
        }
    }
    if (h_cd_omega_ != nullptr) {
        int32_t kept_toks[strata::spec::TreePlan::kMaxT];
        for (int k = 0; k < n_keep; ++k) kept_toks[k] = last_tokens_[path[k]];
        const auto& la = strata::kernels::loop_adapter();
        loop_cd_in_thinking_ = strata::kernels::loop_think_state_after(
            kept_toks, n_keep, la.think_start_id, la.think_end_id, loop_cd_in_thinking_);
    }
    ms_commit += ms_since(t0);
    return true;
}

bool Verifier::commit(int n_keep, std::string& err) {
    if (ss_ == nullptr || ss_->meta_only) {
        err = "verify: solo commit() cannot execute on a metadata-only session (use commit_slot_prefixes)";
        return false;
    }
    const OnDevice on_device(device_);
    if (n_keep < 1 || n_keep > last_t_) { err = "verify: commit count out of range"; return false; }
    if (!capture_commit(err)) return false;
    const Clock::time_point t0 = Clock::now();
    h_commit_[0] = n_keep;
    h_commit_[1] = n_keep - 1;
    for (int t = 0; t < max_t_; ++t) h_commit_[2 + t] = t < n_keep ? (int32_t) (last_pos0_ + t) : -1;
    if (last_t_ == 1 && !always_publish_ && one_token_self_commit() && !STRATA_QFUSE_BLOCKS_SELF_COMMIT()) {
        // a one-token window has advanced the state itself (record_window): no commit graph. (Not with STRATA_QFUSE: its windows
        // do not self-commit, see `self_commit` there - skipping the commit here left the GDN state and the indexer tail one token behind.)
    } else {
        std::atomic_thread_fence(std::memory_order_seq_cst);
        // STRATA_COMMIT_TIMING=1 (measurement only): the commit graph's GPU time, from an event pair around it (read at the
        // next commit, when the pair has long completed); printed every 300 commits
        static struct CommitTiming {
            bool on = false, pending = false;
            strata::rt::Event b = nullptr, e = nullptr;
            double ms = 0;
            int64_t n = 0;
            CommitTiming() { const char* v = std::getenv("STRATA_COMMIT_TIMING"); on = v != nullptr && v[0] == '1'; }
        } ct;
        if (ct.on && ct.b == nullptr &&
            (strata::rt::event_create(&ct.b) != strata::rt::Ok || strata::rt::event_create(&ct.e) != strata::rt::Ok)) { ct.on = false; (void) strata::rt::last_error(); }
        if (ct.on && ct.pending) {
            float ms = 0;
            if (strata::rt::event_sync(ct.e) == strata::rt::Ok && strata::rt::event_elapsed_time(&ms, ct.b, ct.e) == strata::rt::Ok) { ct.ms += ms; ++ct.n; }
            ct.pending = false;
            if (ct.n > 0 && ct.n % 300 == 0)
                std::fprintf(stderr, "strata verify: commit graph %.3f ms GPU on average over %lld commits\n", ct.ms / (double) ct.n,
                             (long long) ct.n);
        }
        if (ct.on) strata::rt::event_record(ct.b, cs_);
        const strata::rt::Error le = strata::rt::graph_launch(commit_exec_, cs_);
        if (ct.on) { strata::rt::event_record(ct.e, cs_); ct.pending = true; }
        if (le != strata::rt::Ok) { err = std::string("verify: commit launch: ") + strata::rt::error_string(le); return false; }
        // set_commit_async: no wait here - the next window runs on the same stream after it, and the drafter (its own
        // stream) reads only this window's final rows and its own K/V. h_commit_ is next written after the next window's
        // results are read, i.e. after this graph has run.  Everything else waits on commit_done_ (wait_commit).
        // A layer split's stages too when set_split_commit_async (STRATA_SPLIT_COMMIT_ASYNC=1): a stage's graph writes
        // only its own layers' state (and the PLE history, on the stage with layer 1), never a hand-off or the final
        // rows, on the stage's own stream - which its next window follows, and run() syncs before the next stage
        // starts.  Each stage records its own event; wait_commit walks them all.
        if (!g_commit_async || (next_ != nullptr && !g_split_commit_async)) {
            const strata::rt::Error se = strata::rt::stream_sync(cs_);
            if (se != strata::rt::Ok) { err = std::string("verify: commit: ") + strata::rt::error_string(se); return false; }
        } else {
            const strata::rt::Error re = strata::rt::event_record(commit_done_, cs_);
            if (re != strata::rt::Ok) { err = std::string("verify: commit event: ") + strata::rt::error_string(re); return false; }
            (void) strata::rt::stream_query(cs_);
            commit_pending_ = true;
        }
    }
    if (ple_stage())   // stages that share one session must advance it once
        for (int t = 0; t < n_keep; ++t) {
            ss_->ple_prev[0] = ss_->ple_prev[1];
            ss_->ple_prev[1] = last_tokens_[t];
        }
    if (h_cd_omega_ != nullptr) {
        const auto& la = strata::kernels::loop_adapter();
        loop_cd_in_thinking_ = strata::kernels::loop_think_state_after(
            last_tokens_, n_keep, la.think_start_id, la.think_end_id, loop_cd_in_thinking_);
    }
    ms_commit += ms_since(t0);
    return next_ == nullptr || next_->commit(n_keep, err);
}

bool Verifier::commit_deferred() const {
    if (last_t_ < 1) return false;
    const bool self = last_batch_
        ? batch_self_commits(last_rows_, last_t_)
        : (last_t_ == 1 && !always_publish_ && one_token_self_commit() && !STRATA_QFUSE_BLOCKS_SELF_COMMIT());   // as commit() above
    return !self && (next_ == nullptr || next_->commit_deferred());
}

bool Verifier::wait_commit(std::string& err) {
    if (commit_pending_) {
        const OnDevice on_device(device_);
        commit_pending_ = false;
        const strata::rt::Error se = strata::rt::event_sync(commit_done_);
        if (se != strata::rt::Ok) { err = std::string("verify: commit: ") + strata::rt::error_string(se); return false; }
    }
    return next_ == nullptr || next_->wait_commit(err);
}


// ================================ BATCH WINDOWS (see init_slots) ================================

}  // namespace strata::core
