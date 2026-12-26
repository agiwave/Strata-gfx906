// src/core/verify_batch.cpp - Verifier 的批量窗口图捕获/执行/提交（从 verify.cpp 拆出）。
#include "verify_internal.hpp"

namespace strata::core {

bool Verifier::init_slots(const std::vector<SessionState*>& slots, std::string& err) {
    const OnDevice on_device(device_);
    if (g_ == nullptr || ss_ == nullptr) { err = "verify: init_slots before init"; return false; }
    if (slots.empty()) {
        err = "verify: init_slots needs at least one session";
        return false;
    }
    if (cyclic()) {
        err = "verify: batch windows do not run on a cyclic layer split";
        return false;
    }
    for (SessionState* x : slots) {
        if (x == nullptr || x->layer_lo != ss_->layer_lo || x->layer_hi != ss_->layer_hi ||
            x->max_cells != ss_->max_cells || x->gdn_ord0 != ss_->gdn_ord0 || x->qsa_ord0 != ss_->qsa_ord0) {
            err = "verify: a slot's session is not carved like the stage's own (layer range, context)";
            return false;
        }
    }
    if (batch_gdn_deferred_on()) {
        for (size_t i = 0; i < slots.size(); ++i) {
            for (size_t j = 0; j < i; ++j)
                if (slots[i] == slots[j] || (slots[i]->gdn_alloc > 0 && slots[i]->gdn_state == slots[j]->gdn_state)) {
                    err = "verify: deferred GDN requires independent batch slot states"; return false;
                }
        }
        for (SessionState* x : slots) {
            if (x == ss_) { err = "verify: deferred GDN requires separate batch slot sessions"; return false; }
            if (!x->init_gdn_deferred(*g_, device_, err)) return false;
        }
        if (!g_batch_gdn_groups || !g_batch_self_commit)
            std::fprintf(stderr, "strata verify: deferred GDN needs STRATA_BATCH_GDN_GROUPS=1 and "
                                 "STRATA_BATCH_SELF_COMMIT=1 for the one-row fast path\n");
    }
    const strata::kernels::QsaShapes s = shapes_of(*g_);
    const int64_t S = (int64_t) slots.size(), CB = 2 + max_t_;
    const int64_t TS = (s.idx_block - 1) * g_->idx_key_dim, nQ = g_->n_qsa_layers();
    void* d = nullptr;
    if (!mapped((size_t) (S * CB * 4 + 16), (void**) &h_commitb_, (void**) &m_commitb_)) {
        err = "verify: the batch commit staging failed";
        return false;
    }
    const uint64_t a = ((uint64_t) S * CB * 4 + 255) & ~255ull;
    if (strata::rt::malloc(&d, a + (uint64_t) S * std::max<int64_t>(nQ, 1) * TS * 4) != strata::rt::Ok) {
        err = "verify: the batch buffers do not fit";
        return false;
    }
    arena_b_ = d;
    commitb_ = (int32_t*) d;
    tail_snap_b_ = (float*) ((uint8_t*) d + a);
    slots_ = slots;
    slot_sp_.assign(slots.size(), sampling_);   // greedy until set_slot_sampling
    slot_bias_dev_.assign(slots.size(), nullptr);
    slot_tail_.assign(slots.size(), {});
    std::fprintf(stderr, "strata verify: batch windows of up to %lld sequences (layers [%lld, %lld))%s\n", (long long) S,
                 (long long) lb_, (long long) le_, g_batch_self_commit ? ", one-row windows keep their rows" : "");
    if (g_batch_attn_rows || g_batch_gdn_groups) {   // #2234: which are on, and when attention cannot use its own
        bool streamed = false;   // a slot whose KV streams (kv_mode 1) keeps the per-row attention launches
        for (const SessionState* x : slots)
            for (int64_t j = 0; j < x->qsa_alloc && !streamed; ++j)
                streamed = x->qsa_states[x->qsa_ord0 + j].kv_mode == 1;
        std::fprintf(stderr, "strata verify: batch rows in one launch: attention %s (STRATA_BATCH_ATTN_ROWS), "
                     "GDN %s (STRATA_BATCH_GDN_GROUPS)%s\n", g_batch_attn_rows ? "on" : "off",
                     g_batch_gdn_groups ? "on" : "off",
                     g_batch_attn_rows && streamed ? "; the KV streams (--kv-resident), so attention keeps one launch "
                                                     "per row" : "");
    }
    return true;
}

static bool try_graph_exec_update(strata::rt::GraphExec exec, strata::rt::Graph graph) {
    // ACE 不提供图执行体原地更新；返回 false 让调用方销毁后重新实例化。
    (void) exec; (void) graph;
    return false;
}

bool Verifier::record_batch_window_graph(const int* rows, int S, int hbase, strata::rt::Graph& graph, std::string& err) {
    graph = nullptr;
    if (strata::rt::stream_begin_capture(cs_, strata::rt::CaptureModeThreadLocal) != strata::rt::Ok) {
        err = "verify: begin batch capture failed";
        return false;
    }
    batch_rec_ = true;
    row_base_ = hbase;
    for (int t = 0; t < S; ++t) brow_[t] = rows[t];
    std::string rerr;
    sel_long_ = 0;   // batch rows: the one-CTA select
    const bool ok = record_window(S, cs_, rerr);
    batch_rec_ = false;
    row_base_ = 0;
    const strata::rt::Error ce = strata::rt::stream_end_capture(cs_, &graph);
    if (!ok || ce != strata::rt::Ok) {
        if (graph) {
            strata::rt::graph_destroy(graph);
            graph = nullptr;
        }
        err = !ok ? rerr : std::string("verify: end batch capture: ") + strata::rt::error_string(ce);
        return false;
    }
    return true;
}

bool Verifier::capture_batch(const int* rows, int S, int hbase, std::string& err) {
    const auto bk = bkey(rows, S, hbase);
    strata::rt::GraphExec& ex = exec_bm_[bk];
    if (ex != nullptr) return true;
    strata::rt::Graph graph = nullptr;
    if (!record_batch_window_graph(rows, S, hbase, graph, err)) return false;
    const bool made = instantiate_evicting(ex, graph, bk, "verify: batch instantiate: ", err);
    strata::rt::graph_destroy(graph);
    if (!made) return false;
    if (last_rec_bitplane_ >= 0)
        bp_state_.record_batch(bk, last_rec_bitplane_ != 0);
    if (strata::rt::graph_upload(ex, cs_) != strata::rt::Ok || strata::rt::stream_sync(cs_) != strata::rt::Ok)
        (void) strata::rt::last_error();   // only a warm-up: the first launch uploads it (see capture)
    std::string list;
    for (int t = 0; t < S; ++t) list += (t ? "," : "") + std::to_string(rows[t]);
    std::fprintf(stderr, "strata verify: captured the batch window over slots %s\n", list.c_str());
    return true;
}

bool Verifier::capture_batch_single_slot(const int* rows, int S, int hbase, std::string& err) {
    const auto skey = strata::program::batch_direct_slot::make_single_slot_graph_key(S, hbase, ar_off_);
    SingleSlotGraphEntry& entry = single_slot_bm_[skey];
    if (entry.exec != nullptr &&
        (entry.layer_ar_active != layer_ar_.active ||
         (layer_ar_.active && entry.layer_ar_mask != layer_ar_.mask))) {
        if (strata::rt::stream_sync(cs_) != strata::rt::Ok) {
            err = "verify: synchronizing before single-slot layer-AR graph refresh failed";
            return false;
        }
        (void) strata::rt::graph_exec_destroy(entry.exec);
        entry.exec = nullptr;
        entry.slot = -1;
        entry.bitplane = -1;
    }
    const int slot = rows[0];
    const std::vector<int> empty_keep;
    const auto res = strata::program::batch_direct_slot::execute_single_slot_graph_transition<strata::rt::GraphExec, strata::rt::Graph>(
        entry.exec, entry.slot, slot,
        [&]() -> bool {
            if (strata::rt::stream_sync(cs_) != strata::rt::Ok) {
                err = "verify: synchronizing before single-slot graph update failed";
                return false;
            }
            return true;
        },
        [&](strata::rt::Graph& graph) -> bool { return record_batch_window_graph(rows, S, hbase, graph, err); },
        [&](strata::rt::Graph graph) { (void) strata::rt::graph_destroy(graph); },
        [&](strata::rt::GraphExec exec, strata::rt::Graph graph) -> bool { return try_graph_exec_update(exec, graph); },
        [&](strata::rt::GraphExec exec) { (void) strata::rt::graph_exec_destroy(exec); },
        [&](strata::rt::GraphExec& exec, strata::rt::Graph graph) -> bool {
            return instantiate_evicting(exec, graph, empty_keep, "verify: single-slot batch instantiate: ",
                                        err, -1, 0, &skey);
        },
        [&]() { graphs_made_counter().fetch_add(1, std::memory_order_relaxed); },
        [&](strata::rt::GraphExec exec) {
            if (strata::rt::graph_upload(exec, cs_) != strata::rt::Ok || strata::rt::stream_sync(cs_) != strata::rt::Ok)
                (void) strata::rt::last_error();
        });
    if (!res.ok) return false;
    if (!res.cache_hit) {
        entry.bitplane = (int8_t) last_rec_bitplane_;
        entry.layer_ar_active = layer_ar_.active;
        entry.layer_ar_mask = layer_ar_.mask;
    }
    if (res.instantiated_new) {
        std::fprintf(stderr, "strata verify: captured reusable single-slot batch window (S=%d, slot %d%s)\n",
                     S, slot, res.destroyed_prior ? ", replaced after update mismatch" : "");
    }
    return true;
}

bool Verifier::record_commit_batch_graph(const int* rows, int S, int hbase, strata::rt::Graph& graph, std::string& err) {
    (void) hbase;
    graph = nullptr;
    using namespace strata::kernels;
    const ModelGeometry& g = *g_;
    const QsaShapes s = shapes_of(g);
    const int64_t C = g.ssm_conv_channels, HV = g.ssm_v_heads, ZV = g.ssm_value_dim, ID = g.idx_key_dim, MT = max_t_;
    const int64_t CB = 2 + MT, nQ = g.n_qsa_layers();
    const uint64_t gdn_floats = (uint64_t) strata::model::state_schema_from_geometry(g).recurrent_layer_floats();
    const int64_t TS = (s.idx_block - 1) * ID;
    const int64_t HS = (int64_t) NG_HIST * NG_HC_DIM;
    if (strata::rt::stream_begin_capture(cs_, strata::rt::CaptureModeThreadLocal) != strata::rt::Ok) {
        err = "verify: begin batch commit capture failed";
        return false;
    }
    bool ok = true;
    try {
        bool commit_slots_unique = true;
        for (int t = 0; t < S && commit_slots_unique;) {
            const int first = t;
            while (t < S && rows[t] == rows[first]) ++t;
            for (int u = 0; u < first; ++u)
                if (rows[u] == rows[first]) { commit_slots_unique = false; break; }
        }
        for (int t = 0; t < S; ++t)
            if (t == 0 || rows[t] != rows[t - 1])
                copy_i32_from_mapped(commitb_ + (size_t) rows[t] * CB, m_commitb_ + (size_t) rows[t] * CB, CB, cs_);
        int64_t qsa_index = 0, gdn_index = 0;
        for (int64_t l = 0; l < lb_; ++l) (strata::model::layer_slot_from_geometry(g, l).is_qsa() ? qsa_index : gdn_index) += 1;
        const uint64_t gdn_conv_off = (uint64_t) strata::model::state_schema_from_geometry(g).recurrent_floats;
        bool fused = false;
        for (int64_t l = lb_; l < le_ && ok; ++l) {
            const LayerView v(*wt_, l);
            if (!strata::model::layer_slot_from_geometry(g, l).is_qsa()) {
                if (fused) continue;
                const WeightRef* wnm = need(v, "ssm_norm.weight", err);
                if (!wnm) { ok = false; break; }
                // STRATA_BATCH_GDN_GROUPS=1: commit all slot runs (up to kVerifyMaxT groups, any multi-token width!) in ONE launch!
                int n_gdn_grp = 0;
                for (int t = 0; t < S;) {
                    const int first = t;
                    while (t < S && rows[t] == rows[first]) ++t;
                    ++n_gdn_grp;
                }
                bool grp_commit = g_batch_gdn_groups && commit_slots_unique && n_gdn_grp > 0 &&
                                  n_gdn_grp <= strata::kernels::kGdnGroupsMax;
                if (grp_commit && !nv8211_batch_wide()) {   // REVIEW-NV M3: 0.1.75.1 grouped only one-row runs, at most 8
                    grp_commit = S <= 8;
                    for (int t = 1; grp_commit && t < S; ++t) grp_commit = rows[t] != rows[t - 1];
                }
                // the one-launch conv commit (gdn_conv_commit_groups) is the KQP parallel / AMD batch switches'; off: STRATA_BATCH_WIDE_GROUPS=1 or one gdn_conv_commit per slot
                const bool kqp_conv_grp = grp_commit && strata::core::kqp_parallel_or_amd_batch();
                constexpr bool grp_conv_commit = false;
                strata::kernels::GdnGroups gg;
                strata::kernels::GdnConvCommitGroups ccg;
                for (int t = 0; t < S;) {
                    const int first = t;
                    while (t < S && rows[t] == rows[first]) ++t;
                    SessionState& sx = *slots_[(size_t) rows[first]];
                    const int32_t* keep = commitb_ + (size_t) rows[first] * CB;
                    sx.flush_gdn_deferred_layer(gdn_index, cs_);
                    float* state = sx.gdn_state + (size_t) (gdn_index - sx.gdn_ord0) * gdn_floats;
                    float* conv = state + gdn_conv_off;
                    if (kqp_conv_grp) {
                        ccg.conv[ccg.n] = conv;
                        ccg.keep[ccg.n] = keep;
                        ccg.first[ccg.n] = first;
                        ++ccg.n;
                    } else if (!grp_conv_commit) {
                        gdn_conv_commit(conv, qkv_L_ + (size_t) gdn_index * MT * C + (size_t) first * C,
                                        (int) C, keep, cs_);
                    }
                    if (grp_commit) {
                        gg.state[gg.n] = state;
                        gg.keep[gg.n] = keep;
                        gg.first[gg.n] = first;
                        gg.ntok[gg.n] = t - first;
                        ++gg.n;
                        continue;
                    }
                    gdn_step_norm_multi(state, h_L_ + (size_t) gdn_index * MT * C + (size_t) first * C, (int) C,
                                        gate_L_ + (size_t) gdn_index * MT * HV + (size_t) first * HV,
                                        beta_L_ + (size_t) gdn_index * MT * HV + (size_t) first * HV,
                                        z_ + (size_t) first * ZV, (const float*) wnm->data, EPS,
                                        y_dummy_ + (size_t) first * ZV, (int) g.ssm_k_heads,
                                        (int) HV, t - first, keep, cs_,
                                        t - first > 1 ? t - first : 0);   // a 1-row group keeps the 0.1.39 kernel
                }
                if (ccg.n > 0)
                    gdn_conv_commit_groups(ccg, qkv_L_ + (size_t) gdn_index * MT * C, (int) C, cs_);
                if (gg.n > 0) {
                    gdn_step_norm_groups(gg, h_L_ + (size_t) gdn_index * MT * C, (int) C,
                                         gate_L_ + (size_t) gdn_index * MT * HV, beta_L_ + (size_t) gdn_index * MT * HV,
                                         z_, (const float*) wnm->data, EPS, y_dummy_, (int) g.ssm_k_heads, (int) HV, true,
                                         cs_, true);
                }
                ++gdn_index;
            } else {
                const WeightRef* wikn = need(v, "indexer.k_norm.weight", err);
                if (!wikn) { ok = false; break; }
                bool qsa_commit_grouped = false;
                if (g_batch_gdn_groups && nv8211_batch_wide() && strata::core::kqp_parallel_or_amd_batch() &&
                    !strata::kernels::e12_decode::e12_decode_enabled()) {   // the grouped indexer commit is the KQP switches' (disabled under E12 so shadows stay in sync); off: the per-slot appends of 0.2.33
                    bool any_paged = false;
                    for (int t = 0; t < S && !any_paged;) {
                        const int first = t;
                        while (t < S && rows[t] == rows[first]) ++t;
                        any_paged = slots_[(size_t) rows[first]]->qsa_states[qsa_index].idx_pooled_shared;
                    }
                    if (!any_paged) {
                        strata::kernels::QsaIndexerCommitGroups cg{};
                        for (int t = 0; t < S;) {
                            const int first = t;
                            while (t < S && rows[t] == rows[first]) ++t;
                            const QsaState& st = slots_[(size_t) rows[first]]->qsa_states[qsa_index];
                            auto& gr = cg.group[cg.ng++];
                            gr.buffers = QsaIndexerBuffers{st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_block_pos};
                            gr.tail_src = tail_snap_b_ + ((size_t) rows[first] * nQ + qsa_index) * TS;
                            gr.pos = commitb_ + (size_t) rows[first] * CB + 2;
                            gr.first = first;
                            gr.ntok = t - first;
                            gr.max_cells = (int) st.max_cells;
                            if (cg.ng == strata::kernels::QsaIndexerCommitGroups::kMax) {
                                native_qsa_indexer_commit_groups(idx_raw_L_ + (size_t) qsa_index * MT * ID,
                                                                 (const float*) wikn->data, EPS, cg, s, rope_scaling(), cs_);
                                cg = strata::kernels::QsaIndexerCommitGroups{};
                            }
                        }
                        if (cg.ng > 0)
                            native_qsa_indexer_commit_groups(idx_raw_L_ + (size_t) qsa_index * MT * ID,
                                                             (const float*) wikn->data, EPS, cg, s, rope_scaling(), cs_);
                        qsa_commit_grouped = true;
                    }
                }
                if (!qsa_commit_grouped)
                for (int t = 0; t < S;) {
                    const int first = t;
                    while (t < S && rows[t] == rows[first]) ++t;
                    const QsaState& st = slots_[(size_t) rows[first]]->qsa_states[qsa_index];
                    copy_from_mapped(st.idx_tail, tail_snap_b_ + ((size_t) rows[first] * nQ + qsa_index) * TS,
                                     TS, cs_);
                    const QsaIndexerBuffers ib{st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_block_pos,
                                               st.idx_pooled_shared ? st.page_table : nullptr,
                                               (st.idx_pooled_shared && st.shared_kv && st.shared_kv->arena)
                                                   ? st.shared_kv->arena->total_pages : 0};
                    for (int u = first; u < t; ++u)
                        native_qsa_indexer_append(idx_raw_L_ + (size_t) (qsa_index * MT + u) * ID,
                                                  commitb_ + (size_t) rows[first] * CB + 2 + (u - first),
                                                  0, (const float*) wikn->data, EPS, ib, s, st.max_cells,
                                                  rope_scaling(), cs_);
                }
                ++qsa_index;
            }
        }
        if (ok && ss_->ple.ready() && ple_stage())
            for (int t = 0; t < S;) {
                const int first = t;
                while (t < S && rows[t] == rows[first]) ++t;
                copy_indexed(slots_[(size_t) rows[first]]->ple_hist, hist_snap_ + (size_t) first * HS,
                             HS, commitb_ + (size_t) rows[first] * CB + 1, HS, cs_);
            }
    } catch (const std::exception& e) {
        err = std::string("verify batch commit: ") + e.what();
        ok = false;
    }
    const strata::rt::Error ce = strata::rt::stream_end_capture(cs_, &graph);
    if (!ok) {
        if (graph) {
            strata::rt::graph_destroy(graph);
            graph = nullptr;
        }
        return false;
    }
    if (ce != strata::rt::Ok) {
        if (graph) {
            strata::rt::graph_destroy(graph);
            graph = nullptr;
        }
        err = std::string("verify: batch commit capture: ") + strata::rt::error_string(ce);
        return false;
    }
    return true;
}

bool Verifier::capture_commit_batch(const int* rows, int S, int hbase, std::string& err) {
    if (batch_self_commits(rows, S)) return true;   // the window keeps its rows: no commit graph
    strata::rt::GraphExec& cex = commit_bm_[bkey(rows, S, hbase)];
    if (cex != nullptr) return true;
    strata::rt::Graph graph = nullptr;
    if (!record_commit_batch_graph(rows, S, hbase, graph, err)) return false;
    const bool made = instantiate_evicting(cex, graph, bkey(rows, S, hbase), "verify: batch commit instantiate: ", err);
    strata::rt::graph_destroy(graph);
    return made;
}

bool Verifier::capture_commit_batch_single_slot(const int* rows, int S, int hbase, std::string& err) {
    if (batch_self_commits(rows, S)) return true;   // the window keeps its rows: no commit graph
    const auto skey = strata::program::batch_direct_slot::make_single_slot_graph_key(S, hbase, ar_off_);
    SingleSlotGraphEntry& entry = single_slot_commit_bm_[skey];
    const int slot = rows[0];
    const std::vector<int> empty_keep;
    const auto res = strata::program::batch_direct_slot::execute_single_slot_graph_transition<strata::rt::GraphExec, strata::rt::Graph>(
        entry.exec, entry.slot, slot,
        [&]() -> bool {
            if (strata::rt::stream_sync(cs_) != strata::rt::Ok) {
                err = "verify: synchronizing before single-slot commit graph update failed";
                return false;
            }
            return true;
        },
        [&](strata::rt::Graph& graph) -> bool { return record_commit_batch_graph(rows, S, hbase, graph, err); },
        [&](strata::rt::Graph graph) { (void) strata::rt::graph_destroy(graph); },
        [&](strata::rt::GraphExec exec, strata::rt::Graph graph) -> bool { return try_graph_exec_update(exec, graph); },
        [&](strata::rt::GraphExec exec) { (void) strata::rt::graph_exec_destroy(exec); },
        [&](strata::rt::GraphExec& exec, strata::rt::Graph graph) -> bool {
            return instantiate_evicting(exec, graph, empty_keep, "verify: single-slot batch commit instantiate: ",
                                        err, -1, 0, &skey);
        },
        [&]() { graphs_made_counter().fetch_add(1, std::memory_order_relaxed); },
        [&](strata::rt::GraphExec) {});
    return res.ok;
}

// ---- STRATA_PIPED_MTP: commits after the verdict (see the header)

bool Verifier::init_deferred_commit(int rows, std::string& err) {
    const OnDevice on_device(device_);
    if (slots_.empty()) { err = "verify: init_deferred_commit before init_slots"; return false; }
    if (rows < 1) { err = "verify: init_deferred_commit needs at least one row"; return false; }
    const ModelGeometry& g = *g_;
    const uint64_t R = (uint64_t) rows, C = (uint64_t) g.ssm_conv_channels, HV = (uint64_t) g.ssm_v_heads;
    const uint64_t ID = (uint64_t) g.idx_key_dim;
    const uint64_t nG = (uint64_t) std::max<int64_t>(g.n_gdn_layers(), 1), nQ = (uint64_t) std::max<int64_t>(g.n_qsa_layers(), 1);
    const uint64_t HS = (uint64_t) strata::kernels::NG_HIST * strata::kernels::NG_HC_DIM;
    const uint64_t CB = 2 + (uint64_t) max_t_, nS = (uint64_t) slots_.size();
    const uint64_t floats[6] = {nG * R * C, nG * R * C, nG * R * HV, nG * R * HV, nQ * R * ID, R * HS};
    uint64_t bytes = (nS * CB * 4 + 255) & ~255ull;
    for (uint64_t f : floats) bytes += (f * 4 + 255) & ~255ull;
    if (strata::rt::malloc(&dc_arena_, bytes) != strata::rt::Ok) {
        err = "verify: the saved commit rows (" + std::to_string(bytes >> 20) + " MiB) do not fit";
        return false;
    }
    uint8_t* p = (uint8_t*) dc_arena_;
    commitd_ = (int32_t*) p;
    p += (nS * CB * 4 + 255) & ~255ull;
    float** dst[6] = {&dc_qkv_, &dc_h_, &dc_gate_, &dc_beta_, &dc_idx_, &dc_hist_};
    for (int i = 0; i < 6; ++i) {
        *dst[i] = (float*) p;
        p += (floats[i] * 4 + 255) & ~255ull;
    }
    if (!mapped((size_t) (nS * CB * 4 + 16), (void**) &h_commitd_, (void**) &m_commitd_)) {
        err = "verify: the deferred commit staging failed";
        return false;
    }
    dc_rows_ = rows;
    std::fprintf(stderr, "strata verify: pipelined batch windows commit after the verdict (layers [%lld, %lld), %d rows, "
                         "%.1f MiB saved rows)\n", (long long) lb_, (long long) le_, rows, (double) bytes / 1048576.0);
    return true;
}

bool Verifier::capture_deferred(const int* rows, int S, int hbase, std::string& err) {
    using namespace strata::kernels;
    const auto key = bkey(rows, S, hbase);
    const auto dkey = bkey_deferred(rows, S, hbase);
    strata::rt::GraphExec& sex = save_bm_[dkey];
    strata::rt::GraphExec& cex = dcommit_bm_[dkey];
    if (sex != nullptr && cex != nullptr) return true;
    const ModelGeometry& g = *g_;
    const QsaShapes s = shapes_of(g);
    const int64_t C = g.ssm_conv_channels, HV = g.ssm_v_heads, ZV = g.ssm_value_dim, ID = g.idx_key_dim, MT = max_t_;
    const int64_t R = dc_rows_, CB = 2 + MT, nQ = g.n_qsa_layers();
    const uint64_t gdn_floats = (uint64_t) strata::model::state_schema_from_geometry(g).recurrent_layer_floats();
    const int64_t TS = (s.idx_block - 1) * ID;
    const int64_t HS = (int64_t) NG_HIST * NG_HC_DIM;
    const bool ple = ss_->ple.ready() && ple_stage();
    auto layer_index = [&](int64_t& qsa_index, int64_t& gdn_index) {
        qsa_index = gdn_index = 0;
        for (int64_t l = 0; l < lb_; ++l) (strata::model::layer_slot_from_geometry(g, l).is_qsa() ? qsa_index : gdn_index) += 1;
    };
    auto finish = [&](strata::rt::GraphExec& ex, bool ok, const char* what) {
        strata::rt::Graph graph = nullptr;
        const strata::rt::Error ce = strata::rt::stream_end_capture(cs_, &graph);
        if (!ok || ce != strata::rt::Ok) {
            if (graph) strata::rt::graph_destroy(graph);
            if (ok) err = std::string(what) + strata::rt::error_string(ce);
            return false;
        }
        const bool made = instantiate_evicting(ex, graph, key, what, err);
        strata::rt::graph_destroy(graph);
        return made;
    };
    // the save: the window's rows [0, S) of the scratch the commit replays -> the group's saved rows [hbase, +S)
    if (sex == nullptr) {
        if (strata::rt::stream_begin_capture(cs_, strata::rt::CaptureModeThreadLocal) != strata::rt::Ok) {
            err = "verify: begin save capture failed";
            return false;
        }
        bool ok = true;
        int64_t qsa_index = 0, gdn_index = 0;
        layer_index(qsa_index, gdn_index);
        auto copy = [&](float* dst, const float* src, int64_t n) {
            ok = ok && strata::rt::memcpy_async(dst, src, (size_t) n * sizeof(float), strata::rt::CopyDeviceToDevice, cs_) == strata::rt::Ok;
        };
        for (int64_t l = lb_; l < le_; ++l) {
            if (!strata::model::layer_slot_from_geometry(g, l).is_qsa()) {
                copy(dc_qkv_ + (size_t) (gdn_index * R + hbase) * C, qkv_L_ + (size_t) gdn_index * MT * C, S * C);
                copy(dc_h_ + (size_t) (gdn_index * R + hbase) * C, h_L_ + (size_t) gdn_index * MT * C, S * C);
                copy(dc_gate_ + (size_t) (gdn_index * R + hbase) * HV, gate_L_ + (size_t) gdn_index * MT * HV, S * HV);
                copy(dc_beta_ + (size_t) (gdn_index * R + hbase) * HV, beta_L_ + (size_t) gdn_index * MT * HV, S * HV);
                ++gdn_index;
            } else {
                copy(dc_idx_ + (size_t) (qsa_index * R + hbase) * ID, idx_raw_L_ + (size_t) qsa_index * MT * ID, S * ID);
                ++qsa_index;
            }
        }
        if (ple) copy(dc_hist_ + (size_t) hbase * HS, hist_snap_, S * HS);
        if (!finish(sex, ok, "verify: save capture: ")) {
            if (ok && err.empty()) err = "verify: save capture failed";
            return false;
        }
    }
    // the commit: as capture_commit_batch, replaying the saved rows; the accepted prefixes come from commitd_
    if (cex == nullptr) {
        if (strata::rt::stream_begin_capture(cs_, strata::rt::CaptureModeThreadLocal) != strata::rt::Ok) {
            err = "verify: begin deferred commit capture failed";
            return false;
        }
        bool ok = true;
        try {
            for (int t = 0; t < S; ++t)
                if (t == 0 || rows[t] != rows[t - 1])
                    copy_i32_from_mapped(commitd_ + (size_t) rows[t] * CB, m_commitd_ + (size_t) rows[t] * CB, CB, cs_);
            int64_t qsa_index = 0, gdn_index = 0;
            layer_index(qsa_index, gdn_index);
            for (int64_t l = lb_; l < le_ && ok; ++l) {
                const LayerView v(*wt_, l);
                if (!strata::model::layer_slot_from_geometry(g, l).is_qsa()) {
                    const WeightRef* wnm = need(v, "ssm_norm.weight", err);
                    if (!wnm) { ok = false; break; }
                    for (int t = 0; t < S;) {
                        const int first = t;
                        while (t < S && rows[t] == rows[first]) ++t;
                        SessionState& sx = *slots_[(size_t) rows[first]];
                        const int32_t* keep = commitd_ + (size_t) rows[first] * CB;
                        sx.flush_gdn_deferred_layer(gdn_index, cs_);
                        float* state = sx.gdn_state + (size_t) (gdn_index - sx.gdn_ord0) * gdn_floats;
                        float* conv = state + strata::model::state_schema_from_geometry(g).recurrent_floats;
                        const int64_t row = gdn_index * R + hbase + first;
                        gdn_conv_commit(conv, dc_qkv_ + (size_t) row * C, (int) C, keep, cs_);
                        // z only feeds the norm's output, which the commit discards (y_dummy_): the window scratch will do
                        gdn_step_norm_multi(state, dc_h_ + (size_t) row * C, (int) C, dc_gate_ + (size_t) row * HV,
                                            dc_beta_ + (size_t) row * HV, z_ + (size_t) first * ZV,
                                            (const float*) wnm->data, EPS, y_dummy_ + (size_t) first * ZV,
                                            (int) g.ssm_k_heads, (int) HV, t - first, keep, cs_,
                                            t - first > 1 ? t - first : 0);
                    }
                    ++gdn_index;
                } else {
                    const WeightRef* wikn = need(v, "indexer.k_norm.weight", err);
                    if (!wikn) { ok = false; break; }
                    for (int t = 0; t < S;) {
                        const int first = t;
                        while (t < S && rows[t] == rows[first]) ++t;
                        const QsaState& st = slots_[(size_t) rows[first]]->qsa_states[qsa_index];
                        copy_from_mapped(st.idx_tail, tail_snap_b_ + ((size_t) rows[first] * nQ + qsa_index) * TS, TS, cs_);
                        const QsaIndexerBuffers ib{st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_block_pos,
                                                   st.idx_pooled_shared ? st.page_table : nullptr,
                                                   (st.idx_pooled_shared && st.shared_kv && st.shared_kv->arena)
                                                       ? st.shared_kv->arena->total_pages : 0};
                        for (int u = first; u < t; ++u)
                            native_qsa_indexer_append(dc_idx_ + (size_t) (qsa_index * R + hbase + u) * ID,
                                                      commitd_ + (size_t) rows[first] * CB + 2 + (u - first), 0,
                                                      (const float*) wikn->data, EPS, ib, s, st.max_cells,
                                                      rope_scaling(), cs_);
                    }
                    ++qsa_index;
                }
            }
            if (ok && ple)
                for (int t = 0; t < S;) {
                    const int first = t;
                    while (t < S && rows[t] == rows[first]) ++t;
                    copy_indexed(slots_[(size_t) rows[first]]->ple_hist, dc_hist_ + (size_t) (hbase + first) * HS, HS,
                                 commitd_ + (size_t) rows[first] * CB + 1, HS, cs_);
                }
        } catch (const std::exception& e) {
            err = std::string("verify deferred commit: ") + e.what();
            ok = false;
        }
        if (!finish(cex, ok, "verify: deferred commit capture: ")) {
            if (ok && err.empty()) err = "verify: deferred commit capture failed";
            return false;
        }
    }
    return true;
}

bool Verifier::batch_launch_rows(const int* rows, int S, int hbase, const int32_t* tokens, const int64_t* pos,
                                 std::string& err) {
    const OnDevice on_device(device_);
    split_logits_materialized_ = false;
    bp_state_.reset_materialized();
    if (dc_rows_ < 1) { err = "verify: batch_launch_rows without init_deferred_commit"; return false; }
    if (b_running_) { err = "verify: batch_launch_rows while this stage is busy"; return false; }
    if (S < 1 || hbase < 0 || hbase + S > dc_rows_) { err = "verify: a pipelined window outside the saved rows"; return false; }
    if (pre_launch_ && !pre_launch_(cs_, err)) return false;
    staging_deferred_ = true;
    const bool staged = stage_batch(rows, S, hbase, tokens, pos, err);
    staging_deferred_ = false;
    if (!staged || !capture_deferred(rows, S, hbase, err)) return false;
    const auto key = bkey(rows, S, hbase);
    const auto dkey = bkey_deferred(rows, S, hbase);
    bp_state_.select_batch(key);
    strata::rt::Error le = strata::rt::graph_launch(exec_bm_[key], cs_);
    if (le == strata::rt::Ok) le = strata::rt::graph_launch(save_bm_[dkey], cs_);   // the rows the commit replays, kept for it
    if (le != strata::rt::Ok) { err = std::string("verify: batch launch: ") + strata::rt::error_string(le); return false; }
    (void) strata::rt::stream_query(cs_);
    const int64_t steps = ar_on() ? 0 : (layer_ar_.active ? layer_ar_.step_count(1) : (le_ - lb_));
    ring_now();
    b_state_.store(strata::core::batch_state_pack(steps, 0), std::memory_order_release);
    b_running_.store(true, std::memory_order_release);   // last: an external server reads the rest after it
    return true;
}

bool Verifier::batch_commit_rows(const int* rows, int S, int hbase, const int* keep, const int32_t* tokens,
                                 const int64_t* pos, std::string& err) {
    const OnDevice on_device(device_);
    const auto it = dcommit_bm_.find(bkey_deferred(rows, S, hbase));
    if (it == dcommit_bm_.end() || it->second == nullptr) { err = "verify: a deferred commit without its window"; return false; }
    const int64_t CB = 2 + max_t_;
    // Each slot's accepted prefix.  The graph reads it from mapped memory when it runs; this slot's entry is written
    // again only at its next verdict, which comes after its next window has passed this stage - behind this commit.
    for (int t = 0; t < S;) {
        const int first = t;
        while (t < S && rows[t] == rows[first]) ++t;
        const int n = keep[rows[first]];
        if (n < 1 || n > t - first) { err = "verify: accepted prefix is outside its slot group"; return false; }
        int32_t* c = h_commitd_ + (size_t) rows[first] * CB;
        c[0] = n;
        c[1] = n - 1;
        for (int64_t j = 0; j < max_t_; ++j) c[2 + j] = j < n ? (int32_t) pos[first + j] : -1;
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    const strata::rt::Error le = strata::rt::graph_launch(it->second, cs_);
    if (le != strata::rt::Ok) { err = std::string("verify: deferred commit launch: ") + strata::rt::error_string(le); return false; }
    (void) strata::rt::stream_query(cs_);
    if (ple_stage())   // the host's side of the commit (the hash's last two tokens), the accepted rows only
        for (int t = 0; t < S;) {
            const int first = t;
            while (t < S && rows[t] == rows[first]) ++t;
            SessionState& sx = *slots_[(size_t) rows[first]];
            for (int u = first; u < first + keep[rows[first]]; ++u) {
                sx.ple_prev[0] = sx.ple_prev[1];
                sx.ple_prev[1] = tokens[u];
            }
        }
    return true;
}

bool Verifier::evict_batch_graph(const std::vector<int>& keep, bool& evicted, std::string& err,
                                 const strata::program::batch_direct_slot::SingleSlotGraphKey* keep_single) {
    evicted = false;
    auto old = exec_bm_.end();
    uint64_t oldest = UINT64_MAX;
    for (auto it = exec_bm_.begin(); it != exec_bm_.end(); ++it) {
        if (it->first == keep) continue;
        const auto u = bm_used_.find(it->first);
        const uint64_t t = u == bm_used_.end() ? 0 : u->second;
        if (t < oldest) { oldest = t; old = it; }
    }
    if (old == exec_bm_.end()) {
        bool have_victim = false;
        strata::program::batch_direct_slot::SingleSlotGraphKey old_skey{};
        uint64_t soldest = UINT64_MAX;
        auto consider = [&](const strata::program::batch_direct_slot::SingleSlotGraphKey& k, strata::rt::GraphExec ex) {
            if (ex == nullptr) return;
            if (keep_single != nullptr && k == *keep_single) return;
            const auto u = single_slot_used_.find(k);
            const uint64_t t = u == single_slot_used_.end() ? 0 : u->second;
            if (!have_victim || t < soldest) {
                soldest = t;
                old_skey = k;
                have_victim = true;
            }
        };
        for (const auto& kv : single_slot_bm_) consider(kv.first, kv.second.exec);
        for (const auto& kv : single_slot_commit_bm_) consider(kv.first, kv.second.exec);
        if (!have_victim) return true;
        if (strata::rt::stream_sync(cs_) != strata::rt::Ok) {
            err = "verify: synchronizing before single-slot graph eviction failed";
            return false;
        }
        auto sb = single_slot_bm_.find(old_skey);
        if (sb != single_slot_bm_.end()) {
            if (sb->second.exec) strata::rt::graph_exec_destroy(sb->second.exec);
            single_slot_bm_.erase(sb);
        }
        auto sc = single_slot_commit_bm_.find(old_skey);
        if (sc != single_slot_commit_bm_.end()) {
            if (sc->second.exec) strata::rt::graph_exec_destroy(sc->second.exec);
            single_slot_commit_bm_.erase(sc);
        }
        single_slot_used_.erase(old_skey);
        evicted = true;
        return true;
    }
    if (strata::rt::stream_sync(cs_) != strata::rt::Ok) {
        err = "verify: synchronizing before batch graph eviction failed";
        return false;
    }
    const auto old_key = old->first;
    if (old->second) strata::rt::graph_exec_destroy(old->second);
    exec_bm_.erase(old);
    bm_used_.erase(old_key);
    bp_state_.erase_batch(old_key);
    auto commit_old = commit_bm_.find(old_key);
    if (commit_old != commit_bm_.end()) {
        if (commit_old->second) strata::rt::graph_exec_destroy(commit_old->second);
        commit_bm_.erase(commit_old);
    }
    evicted = true;
    return true;
}

bool Verifier::drop_window_graphs(int& dropped, std::string& err) {
    dropped = 0;
    if (prelaunched_ != 0) {
        err = "verify: a prelaunched window is pending; its graph cannot be dropped";
        return false;
    }
    if (strata::rt::stream_sync(cs_) != strata::rt::Ok) {
        err = "verify: synchronizing before dropping the window graphs failed";
        return false;
    }
    const bool was_bypass = bypass_loaded_;
    if (was_bypass) select_loop_bypass(false);
    auto drop_bank = [&](CycGraphs& bank, bool destroy) {
        for (int s = 0; s < 2; ++s)
            for (int t = 0; t <= strata::kernels::kVerifyLongT; ++t) {
                if (destroy) {
                    for (strata::rt::GraphExec* e : {&bank.exec[s][t], &bank.exec_nr[s][t]})
                        if (*e != nullptr) {
                            (void) strata::rt::graph_exec_destroy(*e);
                            *e = nullptr;
                            ++dropped;
                        }
                } else {
                    bank.exec[s][t] = bank.exec_nr[s][t] = nullptr;
                }
                bank.launched[s][t] = bank.launched_nr[s][t] = false;
            }
        bank.bp_solo.clear_all();
    };
    for (int s = 0; s < 2; ++s)
        for (int t = 0; t <= strata::kernels::kVerifyLongT; ++t) {
            for (strata::rt::GraphExec* e : {&exec_[s][t], &exec_nr_[s][t]})
                if (*e != nullptr) {
                    (void) strata::rt::graph_exec_destroy(*e);
                    *e = nullptr;
                    ++dropped;
                }
            launched_[s][t] = launched_nr_[s][t] = false;   // the next graph of that size is a cold first launch again
        }
    bp_state_.clear_solo_linear();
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
    for (size_t v = 0; v < cyc_graphs_.size(); ++v) drop_bank(cyc_graphs_[v], (int) v != cyc_loaded_);
    drop_bank(bypass_graphs_, true);
    if (was_bypass) select_loop_bypass(true);
    for (auto& kv : single_slot_bm_) {
        if (kv.second.exec != nullptr) {
            (void) strata::rt::graph_exec_destroy(kv.second.exec);
            ++dropped;
        }
    }
    single_slot_bm_.clear();
    for (auto& kv : single_slot_commit_bm_) {
        if (kv.second.exec != nullptr) {
            (void) strata::rt::graph_exec_destroy(kv.second.exec);
            ++dropped;
        }
    }
    single_slot_commit_bm_.clear();
    single_slot_used_.clear();
    return true;
}

bool Verifier::evict_window_graph(int keep_t, bool& evicted, std::string& err) {
    evicted = false;
    if (no_window_eviction_ || keep_t < 1) return true;
    bool have[strata::kernels::kWindowMaxT + 1] = {};
    const int top = std::min<int>(max_t_, strata::kernels::kWindowMaxT);
    for (int t = 1; t <= top; ++t) have[t] = (ar_off_ ? exec_nr_[sel_long_][t] : exec_[sel_long_][t]) != nullptr;
    const int victim = strata::core::pick_window_victim(have, top, keep_t, prelaunched_);
    if (victim == 0) return true;
    if (strata::rt::stream_sync(cs_) != strata::rt::Ok) {
        err = "verify: synchronizing before window graph eviction failed";
        return false;
    }
    strata::rt::GraphExec& e = ar_off_ ? exec_nr_[sel_long_][victim] : exec_[sel_long_][victim];
    strata::rt::graph_exec_destroy(e);
    e = nullptr;
    (ar_off_ ? launched_nr_ : launched_)[sel_long_][victim] = false;   // the next graph of that size is a cold first launch again
    bp_state_.clear_solo_entry(ar_off_, sel_long_, victim);
    evicted = true;
    return true;
}

// STRATA_GRAPH_PRIO: the capture-time notes.  A fork note keeps cs's current tail (the node the branch's first kernel
// will depend on); a tail note keeps a priority stream's current tail and the priority its nodes should run at
// (1 = the device's highest, -1 = its lowest).  No-ops with the switch off, outside a capture, and on HIP / Metal.
void Verifier::note_prio_fork(strata::rt::Stream from) {
    (void) from;
}

void Verifier::note_prio_tail(strata::rt::Stream on, int prio) {
    (void) on; (void) prio;
}

// STRATA_GRAPH_PRIO: what priorities the captured kernel nodes carry (a histogram, logged once per window graph).  If the
// capture copied none from the streams (design 1's R1: some drivers read back 0 everywhere), each priority stream's
// nodes are found by walking its noted tails back to the noted forks and the attribute is set per node.
void Verifier::apply_node_priorities(strata::rt::Graph graph, int T) {
    (void) graph; (void) T;
}

bool Verifier::instantiate_evicting(strata::rt::GraphExec& ex, strata::rt::Graph graph, const std::vector<int>& key,
                                   const char* what, std::string& err, int keep_t, unsigned long long flags,
                                   const strata::program::batch_direct_slot::SingleSlotGraphKey* keep_single) {
    // #997: every layout of active slots keeps its own graph pair (20-30 MiB each on an L40S), and with an expert cache
    // sized to the reserve the next window graph - a batch layout or a one-request window captured on first use - can
    // find no VRAM left: free the least recently used layouts until it fits (they are captured again when needed)
    // (into a local: what a failed instantiate leaves in the output is not specified, and `ex` is a member that
    // capture() reads as "captured" when it is not null)
    capture_oom_ = false;
    graphs_made_counter().fetch_add(1, std::memory_order_relaxed);
    strata::rt::GraphExec got = nullptr;
    strata::rt::Error ie = strata::rt::graph_instantiate(&got, graph, flags);
    // Never evict a working graph to instantiate the optional split top-k graph.
    if (ie == strata::rt::ErrorMemory && keep_t > 0 && split_topk_at_ && sel_long_) {
        capture_oom_ = true;
        (void) strata::rt::last_error();
        return false;
    }
    int freed = 0;
    for (bool evicted = true; ie == strata::rt::ErrorMemory && evicted;) {
        (void) strata::rt::last_error();
        if (!evict_batch_graph(key, evicted, err, keep_single)) return false;
        if (evicted) {
            ++freed;
            ie = strata::rt::graph_instantiate(&got, graph, flags);
        }
    }
    if (freed > 0)
        std::fprintf(stderr, "strata verify: no VRAM for a new window graph: freed the graphs of %d older batch slot "
                             "layouts, %zu kept (a larger --vram-reserve-mib keeps more)\n",
                     freed, exec_bm_.size() + single_slot_bm_.size());
    // #3702: a single-request window with nothing of a batch left to free: free the graphs of other window sizes
    int freed_sizes = 0;
    for (bool evicted = true; ie == strata::rt::ErrorMemory && evicted && keep_t > 0;) {
        (void) strata::rt::last_error();
        if (!evict_window_graph(keep_t, evicted, err)) return false;
        if (evicted) {
            ++freed_sizes;
            ie = strata::rt::graph_instantiate(&got, graph, flags);
        }
    }
    if (freed_sizes > 0)
        std::fprintf(stderr, "strata verify: no VRAM for the %d-token window graph: freed the graphs of %d other window "
                             "sizes (they are captured again when used; a larger --vram-reserve-mib or "
                             "--vram-reserve-later-mib keeps them)\n", keep_t, freed_sizes);
    if (ie != strata::rt::Ok) {
        capture_oom_ = ie == strata::rt::ErrorMemory;
        if (capture_oom_) (void) strata::rt::last_error();
        got = nullptr;
        err = std::string(what) + strata::rt::error_string(ie);
        return false;
    }
    ex = got;
    return true;
}

bool Verifier::prepare(int T, bool& no_vram, std::string& err, int64_t pos0) {
    no_vram = false;
    if (T < 1 || T > max_t_) { err = "verify: window size out of range"; return false; }
    if (next_ != nullptr || lb_ > 0) return true;
    const OnDevice on_device(device_);
    refresh_ar();
    // A lookup can follow a window of another width or a different conversation.
    if (split_topk_at_) sel_long_ = select_graph(pos0, T, false);
    if ((ar_off_ ? exec_nr_[sel_long_][T] : exec_[sel_long_][T]) != nullptr) return true;
    capture_oom_ = false;
    if (capture(T, err)) return true;
    no_vram = capture_oom_;
    return false;
}

bool Verifier::stage_batch(const int* rows, int S, int hbase, const int32_t* tokens, const int64_t* pos,
                           std::string& err, bool allow_ple_overlap) {
    using namespace strata::kernels;
    // the row layout: a slot may own a contiguous group of rows (--batch-mtp), also across the stages of a layer split,
    // whose hand-off buffers hold kVerifyNarrowT rows, or set_handoff_rows' (a stage that hands rows on or takes them); a
    // batch window keeps kVerifyMaxT rows (the row tables below) when max_t is longer (--lookup-max-t)
    if (const char* why = batch_rows_error(rows, S, pos, (int) slots_.size(), std::min(max_t_, kVerifyMaxT), hbase,
                                           next_ != nullptr || lb_ > 0, handoff_rows_ > 0 ? handoff_rows_ : kVerifyNarrowT)) {
        err = why;
        return false;
    }
    batch_ple_pending_ = false;
    if (released_.load()) { err = "verify: an earlier window never finished on the GPU (#267); restart the engine"; return false; }
    const ModelGeometry& g = *g_;
    for (int t = 0; t < S; ++t) {
        SessionState& sx = *slots_[(size_t) rows[t]];
        if (pos[t] < 0 || pos[t] + 1 > sx.max_cells) {
            err = "verify: slot " + std::to_string(rows[t]) + " runs past its context";
            return false;
        }
        if (sx.shared_kv && !shared_kv_prepare_write(sx, pos[t], 1, (void*) cs_, err)) return false;
    }
    refresh_ar();
    // --batch-mtp only (limit 0 = 0.1.39: no eviction): slot rotation creates new layouts; bound the captured graph
    // pairs, evicting the least recently used layout.  Without a limit the same eviction frees VRAM for a capture.
    const bool single_slot_cache = use_single_slot_cache(rows, S);
    const auto single_slot_key = strata::program::batch_direct_slot::make_single_slot_graph_key(S, hbase, ar_off_);
    if (single_slot_cache) {
        single_slot_used_[single_slot_key] = ++bm_tick_;
        if (!capture_batch_single_slot(rows, S, hbase, err) ||
            (!staging_deferred_ && !capture_commit_batch_single_slot(rows, S, hbase, err)))
            return false;
    } else {
        const auto key = bkey(rows, S, hbase);
        bool evicted = false;
        if (batch_graph_limit_ > 0 && exec_bm_.find(key) == exec_bm_.end() && exec_bm_.size() >= batch_graph_limit_ &&
            !evict_batch_graph(key, evicted, err))
            return false;
        bm_used_[key] = ++bm_tick_;
        // (a pipelined window that commits after the verdict has its own commit graph: capture_deferred)
        if (!capture_batch(rows, S, hbase, err) || (!staging_deferred_ && !capture_commit_batch(rows, S, hbase, err)))
            return false;
    }
    const Clock::time_point t0 = Clock::now();
    const QsaShapes s = shapes_of(g);
    for (int t = 0; t < S; ++t) {
        h_tok_[t] = tokens[t];
        qsa_step_fill(h_step_ + t * kStepCount, pos[t], s);
        for (int64_t h = 0; h < g.n_head; ++h) h_pos_[t * g.n_head + h] = (int32_t) pos[t];
        int32_t* pk = h_pos_ + (size_t) max_t_ * g.n_head;
        int32_t* pi = pk + (size_t) max_t_ * g.n_head_kv;
        for (int64_t h = 0; h < g.n_head_kv; ++h) pk[t * g.n_head_kv + h] = (int32_t) pos[t];
        for (int64_t h = 0; h < g.idx_q_heads; ++h) pi[t * g.idx_q_heads + h] = (int32_t) pos[t];
    }
    if (ss_->ple.ready() && ple_stage()) {
        uint32_t ple_rows[kVerifyMaxT * PLE_N_HEADS];   // (not `rows`: that is the slots of the window's rows)
        for (int t = 0; t < S; ++t) {
            const SessionState& sx = *slots_[(size_t) rows[t]];
            int32_t prev[2] = {sx.ple_prev[0], sx.ple_prev[1]};
            if (t > 0 && rows[t] == rows[t - 1]) {
                prev[0] = t > 1 && rows[t - 2] == rows[t] ? tokens[t - 2] : sx.ple_prev[1];
                prev[1] = tokens[t - 1];
            }
            ngram_rows(&tokens[t], prev, 1, ss_->ple.consts, ple_rows + t * PLE_N_HEADS);
        }
        static const bool overlap = env_on("STRATA_BATCH_PLE_OVERLAP");
        if (overlap && allow_ple_overlap && ar_on() && lb_ == 0 && le_ >= g.n_layers && next_ == nullptr &&
            (peer_ == nullptr || !peer_->valid()) && !peer_autonomous_ && early_ple_flag_mode() == 0) {
            batch_ple_rows_.assign(ple_rows, ple_rows + (size_t) S * PLE_N_HEADS);
            batch_ple_pending_ = true;
        } else if (!ss_->ple.table->gather_batch(ple_rows, (size_t) S, h_ple_, err)) return false;
    }
    // Each slot owns a contiguous group. The default commit keeps all its rows; speculative
    // decoding may change the prefix length after comparing the draft with these picks.
    const int64_t CB = 2 + max_t_;
    for (int t = 0; t < S;) {
        const int first = t;
        while (t < S && rows[t] == rows[first]) ++t;
        int32_t* c = h_commitb_ + (size_t) rows[first] * CB;
        c[0] = t - first;
        c[1] = t - first - 1;
        for (int64_t j = 0; j < max_t_; ++j)
            c[2 + j] = j < t - first ? (int32_t) pos[first + j] : -1;
    }
    *(volatile uint32_t*) h_seq_ = 0;
    *(volatile uint32_t*) h_flag_ = 0;
    *(volatile uint32_t*) h_flagA_ = 0;
    *(volatile uint32_t*) h_flagB_ = 0;
    if ((ar_on() || layer_ar_.active) && h_plan_err_ != nullptr) *(volatile uint32_t*) h_plan_err_ = 0;
    if (h_dev_skip_ != nullptr && dev_skip_n_ > 0) std::memset(h_dev_skip_, 0, dev_skip_n_ * sizeof(uint32_t));
    std::atomic_thread_fence(std::memory_order_seq_cst);
    strata_store_fence();
    if (adapt_gate_ != nullptr && adapt_gate_->active.load(std::memory_order_acquire) && (ar_on() || layer_ar_.active) &&
        !adapt_gate_wait((int32_t) g.n_layers, err)) return false;
    last_t_ = S;
    for (int t = 0; t < S; ++t) last_rows_[t] = rows[t];
    row_base_ = hbase;   // the graphs' key (and nothing else) reads it until the next stage_batch
    last_batch_ = true;
    last_batch_single_slot_ = single_slot_cache;
    last_batch_skey_ = single_slot_key;
    for (int t = 0; t < S; ++t) { last_tokens_[t] = tokens[t]; last_pos_b_[t] = pos[t]; }
    ms_host += ms_since(t0);
    return true;
}

bool Verifier::run_slots(int S, const int32_t* tokens, const int64_t* pos, PoolMultiFn pool, void* user, int32_t* out,
                         std::string& err) {
    int rows[strata::kernels::kVerifyMaxT] = {};
    for (int t = 0; t < S && t < strata::kernels::kVerifyMaxT; ++t) rows[t] = t;
    return run_slot_rows(rows, S, tokens, pos, pool, user, out, err);
}

bool Verifier::run_slot_rows(const int* rows, int S, const int32_t* tokens, const int64_t* pos, PoolMultiFn pool,
                             void* user, int32_t* out, std::string& err) {
    using namespace strata::kernels;
    if (batch_commit_pending_ && !commit_slot_prefixes_wait(err)) return false;
    const OnDevice on_device(device_);
    split_logits_materialized_ = false;
    bp_state_.reset_materialized();
    const ModelGeometry& g = *g_;
    if (pre_launch_ && !pre_launch_(cs_, err)) return false;
    if (!stage_batch(rows, S, 0, tokens, pos, err, true)) return false;
    strata::rt::GraphExec run_exec = nullptr;
    if (last_batch_single_slot_) {
        const auto it = single_slot_bm_.find(last_batch_skey_);
        if (it == single_slot_bm_.end() || it->second.exec == nullptr || it->second.slot != rows[0]) {
            err = "verify: single-slot batch graph missing for slot " + std::to_string(rows[0]);
            return false;
        }
        run_exec = it->second.exec;
        bp_state_.select_single_slot(it->second.bitplane);
    } else {
        const auto bk = bkey(rows, S, 0);
        run_exec = exec_bm_[bk];
        bp_state_.select_batch(bk);
    }
    const strata::rt::Error le = strata::rt::graph_launch(run_exec, cs_);
    if (le != strata::rt::Ok) { err = std::string("verify: batch launch: ") + strata::rt::error_string(le); return false; }
    (void) strata::rt::stream_query(cs_);
    volatile uint32_t* const seq = h_seq_;
    volatile uint32_t* const flag = h_flag_;
    const bool dev_pcie_batch = device_pcie_fill_active(/*batch_rec=*/true, /*tree_rec=*/false, /*loop_on=*/false);
    const int64_t steps = layer_ar_.active ? layer_ar_.step_count(1) : (le_ - lb_);
    // #646: a stage whose every expert is resident plans on the device and raises no host doorbells, so the
    // per-layer spin below has nothing to wait for: without the PLE flag the graph finishes with the ring silent
    // ("verify batch: layer K never rang (graph finished)" - K is that stage's first layer), and with it the graph
    // sits on the PLE wait until the 20 s timeout.  As run() does: raise the PLE flag the graph's first wait reads,
    // let the graph run to the end, and skip the host's per-layer service (there is nothing to serve).
    // #646 + #871: the skip is per-window (ar_on), not per-process (all_resident_): a stage that was 100%
    // resident at init takes the doorbell graph while a prompt loan/shrink/swap is in flight (ar_off_), and that
    // graph waits on host doorbells the skipped service never raises (GPU at 100%, host in the sync below).
    if (ar_on()) {
        if (ss_->ple.ready() && ple_stage()) {
            if (batch_ple_pending_) {
                const Clock::time_point tp = Clock::now();
                bool ok = false;
                try {
                    ok = ss_->ple.table->gather_batch(batch_ple_rows_.data(), (size_t) S, h_ple_, err);
                } catch (const std::exception& e) {
                    err = std::string("verify batch: PLE gather: ") + e.what();
                } catch (...) {
                    err = "verify batch: PLE gather failed";
                }
                const double gather_ms = ms_since(tp);
                ms_host += gather_ms;
                batch_ple_pending_ = false;
                if (prof_on_) std::fprintf(stderr, "strata verify: batch PLE overlap gather %.3f ms (%d rows)\n", gather_ms, S);
                if (!ok) {
                    err += released_note(release_gpu_waits(5000));
                    return false;
                }
            }
            std::atomic_thread_fence(std::memory_order_seq_cst);
            strata_store_fence();
            *flag = 1;
        }
        const strata::rt::Error se = strata::rt::stream_sync(cs_);
        if (se != strata::rt::Ok) { err = std::string("verify batch: ") + strata::rt::error_string(se); return false; }
        strata::rt::stream_sync(copy_);
        if (h_plan_err_ != nullptr && *(volatile uint32_t*) h_plan_err_ != 0) {
            *(volatile uint32_t*) h_plan_err_ = 0;
            err = "verify batch: the all-resident plan met an expert that is not in VRAM (the residency table changed during the window)";
            return false;
        }
        if (prof_on_) collect_profile();
        ++windows;
        if (le_ < g.n_layers) return next_ == nullptr || next_->run_slot_rows(rows, S, tokens, pos, pool, next_user_, out, err);
        if (!sample_rows(S, err)) return false;
        for (int t = 0; t < S; ++t) out[t] = ((volatile int32_t*) h_out_)[t];
        note_nonfinite(S, last_pos_b_);
        progress_at("decode");
        progress_beat();
        return true;
    }
    for (int64_t k = 0; k < steps; ++k) {
        const int64_t l = layer_ar_.active ? layer_ar_.layer_for_step(k, 1) : (lb_ + k);
        const uint32_t want = (uint32_t) (k + 1);
        const Clock::time_point a = Clock::now();
        auto last_flush = a;
        uint32_t spins = 0;
        progress_at("verify batch: waiting for the GPU to reach layer", l);
        while (*seq < want) {
            strata_cpu_pause();
            if ((++spins & 1023u) != 0) continue;
            const auto now = Clock::now();
            if (now - last_flush > std::chrono::microseconds(2000)) {
                last_flush = now;
                const strata::rt::Error q = strata::rt::stream_query(cs_);
                if (q != strata::rt::ErrorNotReady && *seq < want) {
                    err = "verify batch: layer " + std::to_string(l) + " never rang (" +
                          (q == strata::rt::Ok ? std::string("graph finished") : std::string(strata::rt::error_string(q))) + ")";
                    return false;
                }
            }
            if (now - a > std::chrono::seconds(20)) {
                err = "verify batch: timed out at layer " + std::to_string(l) + released_note(release_gpu_waits(5000));
                return false;
            }
        }
        strata_load_fence();   // as above, for the batch loop's wait
        const Clock::time_point b = Clock::now();
        if (dev_pcie_batch && h_dev_skip_ != nullptr && (size_t) k < dev_skip_n_ &&
            ((const volatile uint32_t*) h_dev_skip_)[k] != 0u) {
            if (g_trace) trace_ev("DEV-PCIE-SKIP", k, l, (int64_t) std::chrono::duration_cast<std::chrono::microseconds>(b - a).count());
            ms_wait += std::chrono::duration<double, std::milli>(b - a).count();
            continue;
        }
        cur_layer_ = want - 1;
        set_plan_slot(0);
        sink_.host_zeroes_hits = dev_pcie_batch;
        progress_at("verify batch: the CPU experts of layer", l);
        // The recorded graph consumes the helper mask and weighted sum just as
        // the solo graph does. Reset both and supply this layer's routing weights.
        if (remote_opt_) remote_opt_->begin(h_w_, 0, S);
        if (pool != nullptr) pool(user, h_x_, h_ids_, S, ss_->k, h_ymiss_, l);
        if (remote_opt_) remote_opt_->end();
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
        *flag = want;
        ms_wait += std::chrono::duration<double, std::milli>(b - a).count();
        ms_pool += ms_since(b);
    }
    const strata::rt::Error se = strata::rt::stream_sync(cs_);
    if (se != strata::rt::Ok) { err = std::string("verify batch: ") + strata::rt::error_string(se); return false; }
    strata::rt::stream_sync(copy_);
    if (layer_ar_.active && h_plan_err_ != nullptr && *(volatile uint32_t*) h_plan_err_ != 0) {
        *(volatile uint32_t*) h_plan_err_ = 0;
        err = "verify batch: the per-layer resident plan met an expert that is not in VRAM (the residency table changed during the window)";
        return false;
    }
    if (prof_on_) collect_profile();
    ++windows;
    if (le_ < g.n_layers) return next_ == nullptr || next_->run_slot_rows(rows, S, tokens, pos, pool, next_user_, out, err);
    if (!sample_rows(S, err)) return false;
    for (int t = 0; t < S; ++t) out[t] = ((volatile int32_t*) h_out_)[t];
    note_nonfinite(S, last_pos_b_);
    progress_at("decode");
    progress_beat();
    return true;
}

bool Verifier::commit_slots(std::string& err) {
    std::vector<int> keep(slots_.size(), 0);
    for (int t = 0; t < last_t_; ++t) ++keep[(size_t) last_rows_[t]];
    return commit_slot_prefixes(keep.data(), err);
}

bool Verifier::run_slot_rows_nohead(const int* rows, int S, const int32_t* tokens, const int64_t* pos, std::string& err) {
    (void) rows; (void) S; (void) tokens; (void) pos;
    err = "verify: run_slot_rows_nohead is Metal-only";
    return false;
}

void Verifier::zero_slot(int b) {
    (void) b;
}

bool Verifier::metal_mtp_ready() const {
    return false;
}

bool Verifier::metal_mtp_draft_slots(int A, const int* slots, const int* first_row, const int* keep,
                                     const int32_t* tok_rows, const int64_t* pos0, int max_steps, int32_t* out_drafts,
                                     float* out_probs, float min_p, int* out_n, std::string& err) {
    (void) A; (void) slots; (void) first_row; (void) keep; (void) tok_rows; (void) pos0; (void) max_steps;
    (void) out_drafts; (void) out_probs; (void) min_p; (void) out_n;
    err = "verify: metal_mtp_draft_slots is Metal-only";
    return false;
}

void Verifier::metal_mtp_reset_slot(int b) {
    (void) b;
}

bool Verifier::commit_slot_prefixes_async(const int* keep, std::string& err) {
    if (batch_commit_pending_ && !commit_slot_prefixes_wait(err)) return false;
    const OnDevice on_device(device_);
    if (!last_batch_ || last_t_ < 1) { err = "verify: commit_slots without a batch window"; return false; }
    const int S = last_t_;
    batch_commit_t0_ = Clock::now();
    const int64_t CB = 2 + max_t_;
    // One prefix per slot: rejected draft rows must not enter recurrent state.
    for (int t = 0; t < S;) {
        const int first = t;
        while (t < S && last_rows_[t] == last_rows_[first]) ++t;
        const int n = keep[last_rows_[first]];
        if (n < 1 || n > t - first) {
            err = "verify: accepted prefix is outside its slot group";
            return false;
        }
        int32_t* c = h_commitb_ + (size_t) last_rows_[first] * CB;
        c[0] = n;
        c[1] = n - 1;
        for (int j = 0; j < max_t_; ++j)
            c[2 + j] = j < n ? (int32_t) last_pos_b_[first + j] : -1;
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    const bool need_sync = !batch_self_commits(last_rows_, S);
    if (need_sync) {   // (else the window has kept its rows)
        strata::rt::GraphExec commit_exec = nullptr;
        if (last_batch_single_slot_) {
            const auto cit = single_slot_commit_bm_.find(last_batch_skey_);
            if (cit == single_slot_commit_bm_.end() || cit->second.exec == nullptr || cit->second.slot != last_rows_[0]) {
                err = "verify: single-slot batch commit graph missing for slot " + std::to_string(last_rows_[0]);
                return false;
            }
            commit_exec = cit->second.exec;
        } else {
            commit_exec = commit_bm_[bkey(last_rows_, S, row_base_)];
        }
        const strata::rt::Error le = strata::rt::graph_launch(commit_exec, cs_);
        if (le != strata::rt::Ok) { err = std::string("verify: batch commit launch: ") + strata::rt::error_string(le); return false; }
        (void) strata::rt::stream_query(cs_);   // kick the command buffer so commit overlaps immediately with drafting
    }
    if (ple_stage())
        for (int t = 0; t < S;) {
            const int first = t;
            while (t < S && last_rows_[t] == last_rows_[first]) ++t;
            SessionState& sx = *slots_[(size_t) last_rows_[first]];
            for (int u = first; u < first + keep[last_rows_[first]]; ++u) {
                sx.ple_prev[0] = sx.ple_prev[1];
                sx.ple_prev[1] = last_tokens_[u];
            }
        }
    batch_commit_pending_ = true;
    batch_commit_need_sync_ = need_sync;
    return next_ == nullptr || next_->commit_slot_prefixes_async(keep, err);
}

bool Verifier::commit_slot_prefixes_wait(std::string& err) {
    if (batch_commit_pending_) {
        const OnDevice on_device(device_);
        const bool need_sync = batch_commit_need_sync_;
        batch_commit_pending_ = false;
        batch_commit_need_sync_ = false;
        if (need_sync) {
            const strata::rt::Error se = strata::rt::stream_sync(cs_);
            if (se != strata::rt::Ok) {
                err = std::string("verify: batch commit: ") + strata::rt::error_string(se);
                if (next_ != nullptr) { std::string ign; (void) next_->commit_slot_prefixes_wait(ign); }
                return false;
            }
        }
        ms_commit += ms_since(batch_commit_t0_);
    }
    return next_ == nullptr || next_->commit_slot_prefixes_wait(err);
}

bool Verifier::commit_slot_prefixes(const int* keep, std::string& err) {
    if (!commit_slot_prefixes_async(keep, err)) return false;
    return commit_slot_prefixes_wait(err);
}

bool Verifier::set_slot_logit_bias(int slot, const std::vector<float>& bias, std::string& err) {
    if (next_ && !next_->set_slot_logit_bias(slot, bias, err)) return false;
    if (le_ >= 0 && le_ < g_->n_layers) return true;
    if (slot < 0 || slot >= (int) slot_bias_dev_.size()) return true;
    const OnDevice on_device(device_);
    if (bias.empty()) {
        if (slot_bias_dev_[(size_t) slot]) strata::rt::free(slot_bias_dev_[(size_t) slot]);
        slot_bias_dev_[(size_t) slot] = nullptr;
        slot_sp_[(size_t) slot].logit_bias = nullptr;
        return true;
    }
    if (bias.size() != (size_t) n_vocab_) { err = "logit_bias vocabulary size mismatch"; return false; }
    const size_t bytes = bias.size() * sizeof(float);
    if (slot_bias_dev_[(size_t) slot] == nullptr) {
        float* d = nullptr;
        if (strata::rt::malloc((void**) &d, bytes) != strata::rt::Ok) { err = "cannot allocate the slot's logit_bias"; return false; }
        slot_bias_dev_[(size_t) slot] = d;
    }
    if (strata::rt::memcpy(slot_bias_dev_[(size_t) slot], bias.data(), bytes, strata::rt::CopyHostToDevice) != strata::rt::Ok) { err = "cannot upload the slot's logit_bias"; return false; }
    slot_sp_[(size_t) slot].logit_bias = slot_bias_dev_[(size_t) slot];
    return true;
}

// One batch row's draw inputs: 0 = the row keeps the window's argmax token (a plain greedy slot), 1 = draw it with `sp` (+ `hist` / `hlen`), -1 = error.
// Row t of the last window feeds last_tokens_[t] into slot last_rows_[t]; the penalty-history row is the slot's reply tail plus its tokens in this window up to t
// (slot_penalty_rows), staged on the device like a solo window's.
int Verifier::slot_row_draw(int S, int t, strata::kernels::SamplerParams& sp, const int32_t*& hist, int& hlen, std::vector<int32_t>& hrows,
                            std::string& err) {
    constexpr int kSlotHistMax = 4096;   // serve's kPenaltyWindowCap
    sp = slot_sp_[(size_t) last_rows_[t]];
    const bool pen = sp.penalty_last_n > 0 && (sp.penalty_repeat != 1.0f || sp.penalty_freq != 0.0f || sp.penalty_present != 0.0f);
    const bool bias = sp.logit_bias != nullptr;
    hist = nullptr;
    hlen = 0;
    if ((sp.greedy || sp.temperature <= 0.0f) && !pen && !bias) return 0;   // a plain greedy slot keeps the window's argmax token untouched
    sp.counter = (uint64_t) last_pos_b_[t];   // Philox(seed, position): the solo window's draw for this position
    if (!pen) { sp.penalty_last_n = 0; return 1; }
    std::vector<const int32_t*> tails(slots_.size(), nullptr);
    std::vector<int64_t> n_tails(slots_.size(), 0);
    for (size_t b = 0; b < slots_.size() && b < slot_tail_.size(); ++b) { tails[b] = slot_tail_[b].data(); n_tails[b] = (int64_t) slot_tail_[b].size(); }
    hlen = std::min(sp.penalty_last_n, kSlotHistMax);
    const size_t need = (size_t) S * (size_t) hlen;
    hrows.assign(need, -1);
    strata::kernels::slot_penalty_rows(last_rows_, last_tokens_, S, tails.data(), n_tails.data(), hlen, hrows.data());
    const OnDevice on_hist(device_);
    if (slot_hist_cap_ < need) {
        if (slot_hist_d_ != nullptr) strata::rt::free(slot_hist_d_);
        slot_hist_d_ = nullptr;
        if (strata::rt::malloc((void**) &slot_hist_d_, need * sizeof(int32_t)) != strata::rt::Ok) { err = "verify batch: the penalty-history allocation failed"; return -1; }
        slot_hist_cap_ = need;
    }
    if (strata::rt::memcpy_async(slot_hist_d_ + (size_t) t * (size_t) hlen, hrows.data() + (size_t) t * (size_t) hlen, (size_t) hlen * sizeof(int32_t),
                        strata::rt::CopyHostToDevice, cs_) != strata::rt::Ok)
    { err = "verify batch: the penalty-history copy failed"; return -1; }
    hist = slot_hist_d_ + (size_t) t * (size_t) hlen;
    return 1;
}

bool Verifier::sample_rows(int S, std::string& err) {
    const OnDevice on_device(device_);
    using strata::kernels::SamplerSlotRow;
    constexpr int kSlotHistMax = 4096;
    std::vector<SamplerSlotRow> draws;
    draws.reserve(S);
    int max_hlen = 0;
    for (int t = 0; t < S; ++t) {
        auto sp = slot_sp_[(size_t) last_rows_[t]];
        const bool pen = sp.penalty_last_n > 0 && (sp.penalty_repeat != 1.0f || sp.penalty_freq != 0.0f || sp.penalty_present != 0.0f);
        if ((sp.greedy || sp.temperature <= 0.0f) && !pen && !sp.logit_bias) continue;
        sp.counter = (uint64_t) last_pos_b_[t];
        if (!pen) sp.penalty_last_n = 0;
        else max_hlen = std::max(max_hlen, std::min(sp.penalty_last_n, kSlotHistMax));
        SamplerSlotRow row{}; row.params = sp; row.logits_row = t; row.out_idx = t;
        draws.push_back(row);
    }
    if (draws.empty()) return true;
    std::vector<int32_t> hrows_fallback;
    if (max_hlen > 0) {
        std::vector<const int32_t*> tails(slots_.size(), nullptr);
        std::vector<int64_t> n_tails(slots_.size(), 0);
        for (size_t b = 0; b < slots_.size() && b < slot_tail_.size(); ++b) {
            tails[b] = slot_tail_[b].data(); n_tails[b] = (int64_t) slot_tail_[b].size();
        }
        const size_t need = (size_t) S * (size_t) max_hlen;
        int32_t* hbuf = nullptr;
        if (strata::core::kqp_amd_sampler()) {
            if (slot_hist_h_cap_ < need) {
                if (slot_hist_h_) { strata::rt::free_host(slot_hist_h_); slot_hist_h_ = nullptr; slot_hist_h_cap_ = 0; }
                if (strata::rt::host_alloc((void**) &slot_hist_h_, need * sizeof(int32_t), strata::rt::HostAllocDefault) == strata::rt::Ok) {
                    slot_hist_h_cap_ = need;
                } else {
                    (void) strata::rt::last_error();
                }
            }
            if (slot_hist_h_ != nullptr && slot_hist_h_cap_ >= need) {
                std::fill_n(slot_hist_h_, need, -1);
                hbuf = slot_hist_h_;
            }
        }
        if (hbuf == nullptr) {
            hrows_fallback.assign(need, -1);
            hbuf = hrows_fallback.data();
        }
        strata::kernels::slot_penalty_rows(last_rows_, last_tokens_, S, tails.data(), n_tails.data(), max_hlen, hbuf);
        if (slot_hist_cap_ < need) {
            if (slot_hist_d_) strata::rt::free(slot_hist_d_);
            slot_hist_d_ = nullptr; slot_hist_cap_ = 0;
            if (strata::rt::malloc((void**) &slot_hist_d_, need * sizeof(int32_t)) != strata::rt::Ok) {
                err = "verify batch: the penalty-history allocation failed"; return false;
            }
            slot_hist_cap_ = need;
        }
        if (strata::rt::memcpy_async(slot_hist_d_, hbuf, need * sizeof(int32_t), strata::rt::CopyHostToDevice, cs_) != strata::rt::Ok) {
            err = "verify batch: the penalty-history copy failed"; return false;
        }
        for (auto& row : draws) if (row.params.penalty_last_n > 0) {
            row.history = slot_hist_d_ + (size_t) row.logits_row * max_hlen; row.history_len = max_hlen;
        }
    }
    ensure_full_logits(S, false);
    ensure_head_logits(S, false);
    std::vector<SamplerSlotRow> sampled;
    sampled.reserve(draws.size());
    for (const auto& row : draws) {
        if (row.params.greedy || strata::kernels::sampler_temperature_greedy(row.params.temperature))
            strata::kernels::sample_tokens(head_logits_ + (size_t) row.logits_row * n_vocab_, 1, (int) n_vocab_,
                                          row.history, row.history_len, row.params, m_out_ + row.out_idx, cs_);
        else sampled.push_back(row);
    }
    if (!sampled.empty() && !strata::kernels::sample_tokens_slots(head_logits_, (int) n_vocab_, sampled.data(),
                                                                  (int) sampled.size(), m_out_, cs_)) {
        for (const auto& row : sampled)
            strata::kernels::sample_tokens(head_logits_ + (size_t) row.logits_row * n_vocab_, 1, (int) n_vocab_,
                                          row.history, row.history_len, row.params, m_out_ + row.out_idx, cs_);
    }
    if (strata::rt::stream_sync(cs_) != strata::rt::Ok) { err = "verify batch: the row sampling failed"; return false; }
    return true;
}

bool Verifier::batch_repack_rows(const int* rows, int S, int hbase, const int* source, int old_S,
                                 bool handoff, bool deferred, std::string& err) {
    const OnDevice on_device(device_);
    if (b_running_ || S < 1 || S >= old_S || old_S > max_t_ || hbase < 0 ||
        (handoff && (!hand_out_ || hbase + old_S > (handoff_rows_ ? handoff_rows_ : strata::kernels::kVerifyNarrowT))) ||
        (deferred && hbase + old_S > dc_rows_)) {
        err = "verify: invalid pipeline compaction";
        return false;
    }
    for (int t = 0; t < S; ++t) {
        if (source[t] < 0 || source[t] >= old_S || (t && source[t - 1] >= source[t]) ||
            rows[t] < 0 || rows[t] >= (int) slots_.size()) {
            err = "verify: invalid pipeline survivor row";
            return false;
        }
    }
    const ModelGeometry& g = *g_;
    strata::rt::Error status = strata::rt::Ok;
    auto copy = [&](float* dst, const float* src, int64_t width) {
        if (status == strata::rt::Ok)
            status = strata::rt::memcpy_async(dst, src, (size_t) width * sizeof(float), strata::rt::CopyDefault, cs_);
    };
    if (deferred) {
        // A replay from stage zero would snapshot an already advanced indexer tail / PLE history.
        // Keep the original verdict inputs instead. Only the commit graph for the smaller layout
        // will run; its saved rows have a fixed stride per layer, and the tail is keyed by slot.
        if (!capture_deferred(rows, S, hbase, err)) return false;
        auto compact = [&](float* data, int64_t layer, int64_t width) {
            float* base = data + (layer * dc_rows_ + hbase) * width;
            for (int i = 0; i < S; ++i)
                if (source[i] != i) copy(base + i * width, base + source[i] * width, width);
        };
        int64_t qi = 0, gi = 0;
        for (int64_t l = 0; l < le_; ++l) {
            if (strata::model::layer_slot_from_geometry(g, l).is_qsa()) {
                if (l >= lb_) compact(dc_idx_, qi, g.idx_key_dim);
                ++qi;
            } else {
                if (l >= lb_) {
                    compact(dc_qkv_, gi, g.ssm_conv_channels);
                    compact(dc_h_, gi, g.ssm_conv_channels);
                    compact(dc_gate_, gi, g.ssm_v_heads);
                    compact(dc_beta_, gi, g.ssm_v_heads);
                }
                ++gi;
            }
        }
        if (ss_->ple.ready() && ple_stage())
            compact(dc_hist_, 0, (int64_t) strata::kernels::NG_HIST * strata::kernels::NG_HC_DIM);
    }
    if (handoff) {
        // Only the last completed stage still has a live handoff. It can be mapped host
        // memory or peer VRAM. Use one idle residual row as scratch for overlapping moves.
        float* hand = hand_out_ + hbase * handoff_floats(g);
        batch_repack_handoff(old_S, S, source, g.n_embd, g.hc, [&](int64_t dst, int64_t src, int64_t width) {
            copy(R_, hand + src, width);
            copy(hand + dst, R_, width);
        });
    }
    if (strata::rt::stream_sync(cs_) != strata::rt::Ok || status != strata::rt::Ok) {
        err = "verify: compacting a drained pipeline window failed";
        return false;
    }
    return true;
}

bool Verifier::batch_launch(int base, int S, const int32_t* tokens, const int64_t* pos, std::string& err) {
    int rows[strata::kernels::kVerifyMaxT] = {};
    for (int t = 0; t < S && t < strata::kernels::kVerifyMaxT; ++t) rows[t] = base + t;
    return batch_launch_selected(rows, S, base, tokens, pos, err);
}

bool Verifier::batch_launch_selected(const int* rows, int S, int hbase, const int32_t* tokens,
                                     const int64_t* pos, std::string& err) {
    const OnDevice on_device(device_);
    split_logits_materialized_ = false;
    bp_state_.reset_materialized();
    if (b_running_) { err = "verify: batch_launch while this stage is busy"; return false; }
    if (pre_launch_ && !pre_launch_(cs_, err)) return false;
    if (!stage_batch(rows, S, hbase, tokens, pos, err)) return false;
    strata::rt::GraphExec run_exec = nullptr;
    strata::rt::GraphExec commit_exec = nullptr;
    if (last_batch_single_slot_) {
        const auto it = single_slot_bm_.find(last_batch_skey_);
        if (it == single_slot_bm_.end() || it->second.exec == nullptr || it->second.slot != rows[0]) {
            err = "verify: single-slot batch graph missing for slot " + std::to_string(rows[0]);
            return false;
        }
        run_exec = it->second.exec;
        bp_state_.select_single_slot(it->second.bitplane);
        if (!batch_self_commits(rows, S)) {
            const auto cit = single_slot_commit_bm_.find(last_batch_skey_);
            if (cit == single_slot_commit_bm_.end() || cit->second.exec == nullptr || cit->second.slot != rows[0]) {
                err = "verify: single-slot batch commit graph missing for slot " + std::to_string(rows[0]);
                return false;
            }
            commit_exec = cit->second.exec;
        }
    } else {
        const auto bk = bkey(rows, S, hbase);
        run_exec = exec_bm_[bk];
        bp_state_.select_batch(bk);
        if (!batch_self_commits(rows, S)) commit_exec = commit_bm_[bk];
    }
    strata::rt::Error le = strata::rt::graph_launch(run_exec, cs_);
    if (le == strata::rt::Ok && commit_exec != nullptr)   // (else the window has kept its rows itself)
        le = strata::rt::graph_launch(commit_exec, cs_);   // right behind it: every row is kept
    if (le != strata::rt::Ok) { err = std::string("verify: batch launch: ") + strata::rt::error_string(le); return false; }
    (void) strata::rt::stream_query(cs_);
    if (ple_stage())   // the host's side of the commit (the hash's last two tokens)
        for (int t = 0; t < S; ++t) {
            SessionState& sx = *slots_[(size_t) rows[t]];
            sx.ple_prev[0] = sx.ple_prev[1];
            sx.ple_prev[1] = tokens[t];
        }
    const int64_t steps = ar_on() ? 0 : (layer_ar_.active ? layer_ar_.step_count(1) : (le_ - lb_));
    ring_now();
    b_state_.store(strata::core::batch_state_pack(steps, 0), std::memory_order_release);
    b_running_.store(true, std::memory_order_release);   // last: an external server reads the rest after it
    return true;
}

int Verifier::batch_serve(PoolMultiFn pool, void* user) {
    if (!b_running_.load(std::memory_order_acquire)) return 1;
    volatile uint32_t* const seq = h_seq_;
    // #646: an all-resident stage's graph raises no host doorbells (see run_slot_rows): nothing to serve per layer,
    // except the PLE flag, which the graph's first wait reads and only the host can raise (the same raise
    // run_slot_rows makes).  Per-window (ar_on): with a loan in flight the doorbell graph needs the per-layer service.
    if (ar_on() && ss_->ple.ready() && ple_stage()) {
        std::atomic_thread_fence(std::memory_order_seq_cst);
        strata_store_fence();
        *h_flag_ = 1;
    }
    for (;;) {
        // the window's row count and schedule are read after b_state_: with external serving the window this call
        // began on can have finished and the next one been launched meanwhile, and batch_launch writes its rows
        // and layer_ar_ (stage_batch) before atomically publishing (steps, 0) in b_state_
        const uint64_t st = b_state_.load(std::memory_order_acquire);
        const int64_t steps = strata::core::batch_state_steps(st);
        const int64_t k = strata::core::batch_state_k(st);
        if (k >= steps || ar_on()) break;
        const uint32_t want = (uint32_t) (k + 1);
        if (*seq < want) return 0;
        strata_load_fence();
        const bool dev_pcie_batch = device_pcie_fill_active(/*batch_rec=*/true, /*tree_rec=*/false, /*loop_on=*/false);
        const int64_t l = layer_ar_.active ? layer_ar_.layer_for_step(k, 1) : (lb_ + k);
        if (dev_pcie_batch && h_dev_skip_ != nullptr && (size_t) k < dev_skip_n_ &&
            ((const volatile uint32_t*) h_dev_skip_)[k] != 0u) {
            if (g_trace) trace_ev("DEV-PCIE-SKIP", k, l, 0);
            ring_now();
            b_state_.fetch_add(1ull, std::memory_order_release);
            continue;
        }
        const int S = last_t_;
        const Clock::time_point b = Clock::now();
        cur_layer_ = want - 1;
        set_plan_slot(0);
        sink_.host_zeroes_hits = dev_pcie_batch;
        if (remote_opt_) remote_opt_->begin(h_w_, 0, S);
        if (pool != nullptr) pool(user, h_x_, h_ids_, S, ss_->k, h_ymiss_, l);
        if (remote_opt_) remote_opt_->end();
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
        *(volatile uint32_t*) h_flag_ = want;
        ms_pool += ms_since(b);
        ring_now();
        b_state_.fetch_add(1ull, std::memory_order_release);
    }
    return 1;
}

int Verifier::batch_poll(PoolMultiFn pool, void* user, std::string& err) {
    if (!b_running_) return 1;
    auto step_layer = [&](int64_t k) -> int64_t {
        return layer_ar_.active ? layer_ar_.layer_for_step(k, 1) : (lb_ + k);
    };
    // set_external_serve: another thread serves the doorbells (batch_serve) and this one only checks for a window that
    // will not finish, as below: its graph ended (or failed) with a layer still to ring, or no layer rang for 20 s.
    // The stream query can wait for the driver's lock while a read's call holds it; the doorbells go on meanwhile.
    // The served count is read before the query and the ring count after it: a layer served in between rang first.
    if (ext_serve_.load(std::memory_order_acquire) && !ar_on()) {
        const uint64_t st = b_state_.load(std::memory_order_acquire);
        const int64_t steps = strata::core::batch_state_steps(st);
        const int64_t k = strata::core::batch_state_k(st);
        if (k < steps) {
            const auto now = Clock::now();
            if (now - last_ring() <= std::chrono::milliseconds(2) || now - ext_checked_ < std::chrono::milliseconds(1))
                return 0;
            ext_checked_ = now;   // (at most one query a millisecond: pump calls this in a loop)
            const OnDevice on_device(device_);
            const strata::rt::Error q = strata::rt::stream_query(cs_);
            if (q != strata::rt::ErrorNotReady && *(volatile uint32_t*) h_seq_ < (uint32_t) (k + 1)) {
                err = "verify batch: layer " + std::to_string(step_layer(k)) + " never rang (" +
                      (q == strata::rt::Ok ? std::string("graph finished") : std::string(strata::rt::error_string(q))) + ")";
                b_running_ = false;
                return -1;
            }
            if (now - last_ring() > std::chrono::seconds(20)) {
                err = "verify batch: timed out at layer " + std::to_string(step_layer(k)) +
                      released_note(release_gpu_waits(5000));
                b_running_ = false;
                return -1;
            }
            return 0;
        }
    }
    const OnDevice on_device(device_);
    const int S = last_t_;
    // the layers that have rung so far (batch_serve); with one still to ring: did the graph finish without it, or
    // has it waited too long?
    if (!batch_serve(pool, user)) {
        const auto now = Clock::now();
        if (now - last_ring() > std::chrono::milliseconds(2)) {
            const strata::rt::Error q = strata::rt::stream_query(cs_);
            const int64_t k_cur = strata::core::batch_state_k(b_state_.load(std::memory_order_acquire));
            if (q != strata::rt::ErrorNotReady && *(volatile uint32_t*) h_seq_ < (uint32_t) (k_cur + 1)) {
                err = "verify batch: layer " + std::to_string(step_layer(k_cur)) + " never rang (" +
                      (q == strata::rt::Ok ? std::string("graph finished") : std::string(strata::rt::error_string(q))) + ")";
                b_running_ = false;
                return -1;
            }
            if (now - last_ring() > std::chrono::seconds(20)) {
                err = "verify batch: timed out at layer " + std::to_string(step_layer(k_cur)) +
                      released_note(release_gpu_waits(5000));
                b_running_ = false;
                return -1;
            }
        }
        return 0;
    }
    const strata::rt::Error q = strata::rt::stream_query(cs_);
    if (q == strata::rt::ErrorNotReady) return 0;
    if (q != strata::rt::Ok) { err = std::string("verify batch: ") + strata::rt::error_string(q); b_running_ = false; return -1; }
    const strata::rt::Error qc = strata::rt::stream_query(copy_);   // no host function of this window may raise flag B in the next
    if (qc == strata::rt::ErrorNotReady) return 0;
    if ((ar_on() || layer_ar_.active) && h_plan_err_ != nullptr && *(volatile uint32_t*) h_plan_err_ != 0) {
        *(volatile uint32_t*) h_plan_err_ = 0;
        err = "verify batch: the resident plan met an expert that is not in VRAM (the residency table changed during the window)";
        b_running_ = false;
        return -1;
    }
    if (prof_on_) collect_profile();
    if (last_stage()) {
        if (!sample_rows(S, err)) { b_running_ = false; return -1; }
        for (int t = 0; t < S; ++t) b_out_[t] = ((volatile int32_t*) h_out_)[t];
        note_nonfinite(S, last_pos_b_);
    }
    ++windows;
    b_running_ = false;
    progress_beat();
    return 1;
}

// #879: STRATA_NAN_GUARD=0 turns the guard off (no kernel is recorded; the graphs are captured once, so it is read once)
bool Verifier::nan_guard_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_NAN_GUARD");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
}

namespace {
// STRATA_NAN_INJECT=<n>[,<n>...] (debug): the windows (counted from 1 over the process) the guard reports as non-finite
const std::vector<long long>& nan_inject_list() {
    static const std::vector<long long> list = [] {
        std::vector<long long> v;
        if (const char* e = std::getenv("STRATA_NAN_INJECT"))
            for (const char* q = e; *q != 0;) {
                char* end = nullptr;
                const long long n = std::strtoll(q, &end, 10);
                if (end == q) break;
                if (n > 0) v.push_back(n);
                q = *end == ',' ? end + 1 : end;
            }
        return v;
    }();
    return list;
}
std::atomic<long long> g_nf_windows{0};
}  // namespace

void Verifier::note_nonfinite(int T, const int64_t* pos_b) {
    nf_row_ = -1;
    nf_pos_ = -1;
    nf_mask_ = 0;
    if (!nan_guard_on() || h_nf_ == nullptr || !last_stage()) return;   // (a stage without the head checks nothing)
    if (h_nf_ != nullptr) {
        const volatile uint32_t* f = h_nf_;
        for (int t = 0; t < T && t < strata::kernels::kVerifyMaxT; ++t)
            for (int b = 0; b < strata::kernels::kNonfiniteBlocks; ++b)
                if (f[t * strata::kernels::kNonfiniteBlocks + b] != 0) { nf_mask_ |= 1u << t; break; }
    }
    const std::vector<long long>& inject = nan_inject_list();
    if (!inject.empty()) {
        const long long k = g_nf_windows.fetch_add(1) + 1;
        if (nf_mask_ == 0 && std::find(inject.begin(), inject.end(), k) != inject.end()) {
            nf_mask_ = 1u;
            std::fprintf(stderr, "strata verify: STRATA_NAN_INJECT: window %lld reported as non-finite\n", k);
        }
    }
    for (int t = 0; t < T && nf_row_ < 0; ++t)
        if ((nf_mask_ >> t) & 1u) nf_row_ = t;
    if (nf_row_ >= 0) nf_pos_ = pos_b != nullptr ? pos_b[nf_row_] : last_pos0_ + nf_row_;
}

void Verifier::ensure_full_logits(int T, bool sync) const {
    if (split_logits_materialized_ || head_ == nullptr || !head_->is_split() || T <= 0 || T > head_->max_split_t()) return;
    const OnDevice on_device(device_);
    head_->materialize_logits(head_logits_, T, cs_);
    if (sync) (void) strata::rt::stream_sync(cs_);
    split_logits_materialized_ = true;
}

bool Verifier::copy_logits(int t, float* host) const {
    if (next_ != nullptr) return next_->copy_logits(t, host);   // a layer split: the head is on the last stage
    if (head_logits_ == nullptr || host == nullptr || t < 0 || n_vocab_ <= 0) return false;
    ensure_full_logits(last_t_, true);
    ensure_head_logits(last_t_, true);
    return strata::rt::memcpy(host, head_logits_ + (size_t) t * (size_t) n_vocab_, (size_t) n_vocab_ * sizeof(float),
                      strata::rt::CopyDeviceToHost) == strata::rt::Ok;
}


}  // namespace strata::core
