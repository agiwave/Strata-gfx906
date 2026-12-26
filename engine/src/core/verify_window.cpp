// src/core/verify_window.cpp - Verifier::record_window（从 verify.cpp 拆出）。
#include "verify_internal.hpp"

namespace strata::core {

bool Verifier::record_window(int T, strata::rt::Stream cs, std::string& err) {
    using namespace strata::kernels;
    last_rec_bitplane_ = -1;
    const ModelGeometry& g = *g_;
    const WeightTable& wt = *wt_;
    SessionState& ss = *ss_;
    const int64_t N = g.n_embd, HC = g.hc, K = ss.k, C = g.ssm_conv_channels, ZV = g.ssm_value_dim;
    const int64_t HV = g.ssm_v_heads, HK = g.ssm_k_heads, NH = g.n_head, HD = g.head_dim, NKV = g.n_head_kv;
    const int64_t IQ = g.idx_q_heads, ID = g.idx_key_dim, NE = g.n_expert, MT = max_t_;
    const QsaShapes s = shapes_of(g);
    const GrShapes gs{g.n_embd, g.hc, g.hc_lr};
    const uint64_t gdn_floats = (uint64_t) strata::model::state_schema_from_geometry(g).recurrent_layer_floats();
    const int64_t HS = (int64_t) NG_HIST * NG_HC_DIM;
    const int64_t TS = (s.idx_block - 1) * ID;
    const bool ple_on = ss.ple.ready() && ple_stage();
    auto Rt = [&](int t) { return R_ + (size_t) t * HC * N; };
    // a batch window is one group; a window past kVerifyMaxT tokens is always two (--lookup-max-t: each group holds
    // at most kVerifyMaxT, what the per-group kernels and the CPU experts take)
    const int G = ((split_ && T >= 2) || T > kVerifyMaxT) && !batch_rec_ && !tree_rec_ ? 2 : 1;
    // Pipelined windows must wait for the host verdict/snapshot fence before mutating state.
    const bool self_commit = T == 1 && !always_publish_ && !batch_rec_ && !STRATA_QFUSE_BLOCKS_SELF_COMMIT() && one_token_self_commit();   // see Verifier::commit
    static const bool dec_batch = [] { const char* v = std::getenv("STRATA_DEC_BATCH"); return v == nullptr || std::atoi(v) != 0; }();
    // A batch window's rows that belong to one slot (its token, then its proposals: --batch-mtp, the pipelined groups'
    // drafts) take the solo window's launches over that run: the K/V and indexer appends, the block scores, the top-k,
    // a streamed K/V's resolve and the attention once per run instead of once per row.  They are the same kernels with
    // n rows instead of 1, as the solo window runs them over its rows.  Opt-in (#5864, off until the two-card
    // measurement): STRATA_BATCH_SLOT_RUNS=1; unset, row by row, as before.
    static const bool slot_runs_env = [] { const char* v = std::getenv("STRATA_BATCH_SLOT_RUNS"); return v != nullptr && std::atoi(v) != 0; }();
    const bool slot_runs = batch_rec_ && dec_batch && slot_runs_env;
    // the end of the run of rows of row `first`'s slot in [first, end) (one row when the runs are off)
    auto run_end = [&](int first, int end, bool on) {
        int t = first + 1;
        while (on && t < end && brow_[t] == brow_[first]) ++t;
        return t;
    };
    // fork 34a35db: the GDN gates and the QSA indexer beside the projections (STRATA_SIDE_MIXER=1; 0 / unset = in line)
    const bool loop_on = loop_adapter().loaded() && !bypass_loaded_;
    const int side_mixer_mode = loop_on ? 0 : g_side_mixer();
    const bool side_mixer = side_mixer_mode >= 1;
    const bool batch_side = batch_rec_ && batch_side_mixer_on();
    const bool side_proj = side_mixer_mode >= 2 && (!batch_rec_ || batch_side);   // fork b063c13: the GDN gate projection, the QSA queries
    auto branch = [&](strata::rt::Event e, strata::rt::Stream from, strata::rt::Stream to, const char* what) {
        if (to == side_) note_prio_fork(from);   // STRATA_GRAPH_PRIO: where the high-priority branch leaves cs
        if (strata::rt::event_record(e, from) == strata::rt::Ok && strata::rt::stream_wait_event(to, e, 0) == strata::rt::Ok) return true;
        err = std::string("verify: the mixer branch could not ") + what;
        return false;
    };
    // a batch window's rows each read their own slot's indexer: in line unless STRATA_BATCH_SIDE_MIXER=1
    const bool sidem = side_mixer && (!batch_rec_ || batch_side);
    auto stamp = [&](int64_t l, int i, int grp) {
        if (prof_on_ && grp == 0) gpu_stamp(prof_, (int) (l * kProfPer + i), cs);
        if (trace_m_ != nullptr) gpu_stamp(trace_m_, (int) ((l * kProfPer + i) * 2 + grp), cs);   // #649
    };
    const int tb_[2] = {0, (T + 1) / 2}, te_[2] = {G == 2 ? (T + 1) / 2 : T, T};
    // S26 STRATA_LFUSE=1: where the shared expert's gate / scale fusions apply (the paths they replace are the ones taken)
    auto gr_read=[](const FusedGrArgs* a,int n,float* scratch,void* stream,
                    unsigned long long* stamps=nullptr,int index=0) {
        return fused_gr_read_multi(a,n,scratch,stream,stamps,index);
    };
    const bool wide_lfuse = strata::core::wide_lfuse_16_enabled();
    const int lfuse_max_n = strata::core::wide_lfuse_16_max_n(strata::kernels::kVerifyMaxT, wide_lfuse);
    const int sh_w64_min_t =
        0;
    auto lfuse_on = [&](int n) {
        return g_lfuse() && ar_on() && native_moe_combine_enabled() && dec_batch && (n > 1 || strata::core::q4_opt_enabled()) && n <= lfuse_max_n &&
               !strata::core::wide_lfuse_16_blocked_by_sh_w64_tc(n, sh_w64_min_t) &&
               shared_expert_native_bf16_enabled();
    };
    bool sg_gated_[2] = {false, false};   // per group: the combine applies the shared gate
    bool moe_ac_done_[2] = {false, false}; // per group: R9700 fused atomic combine into bo_
    if (!batch_rec_ && !tree_rec_) groups_[T] = G;
    // Programmatic dependent launch (pdl.hpp; sm_90+, opt-in: STRATA_DF_PDL=1): the window's quantizations and dense
    // projections may start while the kernel before them finishes, loading their weights before they wait for its
    // output.  Only a launch whose predecessors in the graph are all kernels gets programmatic edges; every value is
    // the same as without them.
    const bool dev_hits = !batch_rec_ && device_hits_active();
    const bool dev_pcie_loop_block = loop_on;
    const bool dev_pcie = device_pcie_fill_active(batch_rec_, tree_rec_, dev_pcie_loop_block);
    const int dev_pcie_per = (int) (G == 2 ? staging_blobs_ / 2 : staging_blobs_);
    const int dev_pcie_max_m = dev_pcie
        ? strata::core::device_pcie_fill_max_m_env(std::getenv("STRATA_DEVICE_PCIE_FILL_MAX_M"), dev_pcie_per)
        : 0;
    constexpr bool pcie_ov_metal = false;
    const bool pcie_fetch_ov = strata::core::pcie_fetch_overlap_active(
        pcie_fetch_overlap_, pcie_ov_metal, ar_on(), dev_hits, sink_.pcie_mode,
        pcie_cs_ != nullptr && pcie_fork_ != nullptr && pcie_join_ != nullptr,
        m_bal_ != nullptr, prof_on_);
    const int pcie_fetch_ctas = pcie_fetch_ov
        ? strata::core::pcie_fetch_overlap_ctas_env(std::getenv("STRATA_PCIE_OVERLAP_CTAS"))
        : 0;
    static const bool tail_renorm_env = route_tail_renorm_env_on(std::getenv("STRATA_ROUTE_TAIL_RENORM"));
    const bool batch_pdl =
        batch_rec_ && strata::core::q4_opt_enabled() && (ar_on() || device_hits_active());
    const bool pdl_on = G == 1 && pdl_supported() &&
        (std::getenv("STRATA_DF_PDL") != nullptr || ((ar_on() || dev_hits) && !batch_rec_) || batch_pdl);
    struct PdlScope {
        bool prev;
        explicit PdlScope(bool on) : prev(pdl_scope()) { pdl_scope() = on; }
        ~PdlScope() { pdl_scope() = prev; }
    } pdl_window(pdl_on);
    const bool layer_ar_active = layer_ar_.active && !ar_on();
    // BW-MEASURE (dispatch counters, include/strata/core/dispatch_stats.hpp): the window's counts go to the bin of this T and graph kind
    // (0 = zero-doorbell all-resident, 1 = doorbell graph with CPU / PCIe experts, 2 = batch)
    strata::dispatch::Scope dsp_scope(T, batch_rec_ ? 2 : (ar_on() ? 0 : 1));
    strata::dispatch::notef("win groups=%ld all_resident=%ld device_plan=%ld", (long) G, (long) ar_on(), (long) (dev_hits ? 2 : dev_pcie ? 3 : device_plan_));
    if (layer_ar_active)
        strata::dispatch::notef("win layer_ar=1 resident=%ld partial=%ld pdl=%ld",
                                (long) layer_ar_.resident_count, (long) layer_ar_.n_partial,
                                (long) (layer_ar_pdl_env_on_ && G == 1 && pdl_supported()));
    if (dev_pcie)
        strata::dispatch::notef("win device_pcie_fill=1 max_m=%ld per=%ld", (long) dev_pcie_max_m, (long) dev_pcie_per);
    strata::dispatch::notef("win pdl=%ld side_mixer=%ld side_proj=%ld", (long) pdl_on, (long) side_mixer_mode, (long) side_proj);
    strata::dispatch::notef("win df_branch=%ld sh_stream=%ld prof=%ld", (long) (df_branch_ && G == 1 && !batch_rec_ && !prof_on_ && !side_mixer), (long) sh_stream_on(), (long) prof_on_);
    if (pcie_fetch_ov)
        strata::dispatch::notef("win pcie_fetch_overlap=1 ctas=%ld", (long) pcie_fetch_ctas);
    strata::dispatch::notef("win flagb_memop=%ld", (long) strata::core::flag_b_memop_enabled());
    // STRATA_DF_BRANCH: mixer work that reads only the layer's input runs on a side stream inside the graph.  fork(i)
    // makes side i depend on everything captured on `cs` so far, join(i) makes `cs` depend on everything captured on
    // side i: a branch never races with what came before its fork or after its join.  Not in a split or batch window,
    // nor under the stage profiler (whose stamps are on `cs`).
    // BW-5 (STRATA_L2_PF=1, default off; CUDA only): while the graph waits for the CPU experts' rows, a low-priority side
    // stream pulls the NEXT layer's dense weights (the GGUF-form projections, the hyper-connection and router weights,
    // the shared expert's) into the L2 cache with prefetch hints.  The hints read and write nothing: the window's values
    // are the same bits.  STRATA_L2_PF_MIB=n keeps only the first n MiB of a layer's weights (in the order the layer
    // reads them), STRATA_L2_PF_BLOCKS the grid size.  One-token and all-resident windows are left alone.
    static const int l2pf_env = [] { const char* e = std::getenv("STRATA_L2_PF"); return e != nullptr ? std::atoi(e) : 0; }();
    std::vector<strata::kernels::L2PrefetchSet> l2pf;
    constexpr bool l2pf_cuda = true;
    if (l2pf_cuda && l2pf_env != 0 && G == 1 && !batch_rec_ && !prof_on_ && !ar_on()) {
        static const long l2pf_mib = [] { const char* e = std::getenv("STRATA_L2_PF_MIB"); return e != nullptr ? std::atol(e) : 0L; }();
        l2pf.resize((size_t) g.n_layers);
        std::vector<std::vector<std::pair<int, std::pair<const void*, uint64_t>>>> per((size_t) g.n_layers);
        for (const auto& kv : wt.all()) {
            const std::string& nm = kv.first;
            if (nm.compare(0, 4, "blk.") != 0) continue;
            char* endp = nullptr;
            const long li = std::strtol(nm.c_str() + 4, &endp, 10);
            if (endp == nm.c_str() + 4 || li < 0 || li >= (long) g.n_layers) continue;
            const WeightRef& w = kv.second;
            const void* p = nullptr;
            uint64_t b = 0;
            if (w.hc_q8 != nullptr) { p = w.hc_q8; b = (uint64_t) w.elements / 32 * 34; }
            else if (w.native_data != nullptr) { p = w.native_data; b = w.native_bytes; }
            else if (w.data != nullptr && w.resident) { p = w.data; b = w.bytes; }
            if (p == nullptr || b == 0) continue;
            // the order the layer reads them: the attention-side hyper-connection, the mixer / projections, the FFN side
            const int rank = nm.find("hc_attn_") != std::string::npos ? 0
                             : (nm.find("attn_") != std::string::npos || nm.find("ssm_") != std::string::npos || nm.find("indexer") != std::string::npos) ? 1
                             : nm.find("hc_ffn_") != std::string::npos ? 2
                             : nm.find("gate_inp") != std::string::npos ? 3 : 4;
            per[(size_t) li].push_back({rank, {p, b}});
        }
        uint64_t max_layer = 0;
        for (int64_t li = 0; li < g.n_layers; ++li) {
            auto& v = per[(size_t) li];
            std::stable_sort(v.begin(), v.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
            uint64_t kept = 0;
            for (const auto& e : v) {
                if (l2pf_mib > 0 && kept >= (uint64_t) l2pf_mib << 20) break;
                uint64_t b = e.second.second;
                if (l2pf_mib > 0 && kept + b > ((uint64_t) l2pf_mib << 20)) b = ((uint64_t) l2pf_mib << 20) - kept;
                l2pf[(size_t) li].add(e.second.first, b);
                kept += b;
            }
            max_layer = std::max<uint64_t>(max_layer, (uint64_t) l2pf[(size_t) li].total_bytes);
        }
        static bool l2pf_said = false;
        if (!l2pf_said) {
            l2pf_said = true;
            std::fprintf(stderr, "strata: STRATA_L2_PF=%d: next-layer dense-weight L2 prefetch while the window waits for CPU experts (largest layer %.1f MiB%s)\n",
                         l2pf_env, (double) max_layer / 1048576.0, l2pf_mib > 0 ? ", capped" : "");
        }
    }
    const bool br = df_branch_ && G == 1 && !batch_rec_ && !prof_on_ && !side_mixer;   // STRATA_SIDE_MIXER wins
    auto fork = [&](int i) {
        strata::rt::event_record(df_fork_, cs);
        strata::rt::stream_wait_event(df_side_[i], df_fork_, 0);
    };
    auto join = [&](int i) {
        strata::rt::event_record(df_join_[i], df_side_[i]);
        strata::rt::stream_wait_event(cs, df_join_[i], 0);
    };
    const int64_t nQall = g.n_qsa_layers();
    // a batch window: row t is slot t, whose state lives in its own session
    auto slot_ss = [&](int t) -> SessionState& { return batch_rec_ ? *slots_[(size_t) brow_[t]] : ss; };
    const int hrow0 = batch_rec_ ? row_base_ : 0;   // a slot group's own hand-off rows
    // STRATA_BATCH_SELF_COMMIT: the window keeps its rows (no commit graph, nothing to snapshot for one)
    const SessionState& scratch_ss =
        ss.meta_only && !slots_.empty() && slots_[0] != nullptr ? *slots_[0] : ss;
    const bool keep_rows = batch_rec_ && batch_self_commits(brow_, T);

    // ---- the window's inputs, from mapped staging.  With branches the steps and positions (first read by the first
    // layer's mixer) cross PCIe on side 1 beside the embedding and the first hyper-connection read.
    copy_i32_from_mapped(tok_, m_tok_, T, cs);
    if (tree_rec_) {
        copy_i32_from_mapped(d_tree_parent_, m_tree_parent_, 2 * kTreeCap, cs);
        copy_i32_from_mapped(reinterpret_cast<int32_t*>(d_tree_anc_),
                             reinterpret_cast<const int32_t*>(m_tree_anc_), T, cs);
    }
    if (loop_on && cd_omega_ != nullptr && m_cd_omega_ != nullptr)
        copy_from_mapped(cd_omega_, m_cd_omega_, ((int64_t) T + 3) & ~3ll, cs);
    bool inputs_pending = false;
    strata::rt::Stream in_s = cs;
    if (br) {
        fork(1);
        in_s = df_side_[1];
        inputs_pending = true;
    }
    copy_i32_from_mapped(step_, m_step_, (int64_t) T * kStepCount, in_s);
    copy_i32_from_mapped(pos_, m_pos_, (int64_t) MT * (NH + NKV + IQ), in_s);
    // per-ROW positions of the K rows [t][NKV] and the indexer query rows [t][IQ] (for batched RoPE)
    const int32_t* pos_k = pos_ + MT * NH;
    const int32_t* pos_i = pos_ + MT * (NH + NKV);

    // ---- the embeddings, broadcast to the hc streams - or, in a later stage of a layer split, the previous stage's
    // residual, pending write and inject (see set_stage)
    const int64_t HB = Verifier::handoff_floats(g);
    const bool cyc = cyclic() && !bypass_loaded_ && !batch_rec_;
    const strata::kernels::LoopVisit* cvis = cyc ? &cyc_visits_[(size_t) cyc_visit_] : nullptr;
    if (cyc ? !cvis->embed : lb_ > 0) {
        const float* hin = (cyc ? cyc_hand_in_ : hand_in_) + (size_t) hrow0 * HB;   // the group's rows: [R][bo][inj] contiguous
        // the overlapped split: this graph was launched before the previous stage finished - wait for its hand-off
        if (hflag_in_d_ != nullptr && !batch_rec_ && !cyc) wait_handoff(hflag_in_d_, 1u, herr_d_, g_split_wait_ns, cs);
        copy_from_mapped(R_, hin, (int64_t) T * HC * N, cs);
        copy_from_mapped(bo_, hin + (size_t) T * HC * N, (int64_t) T * N, cs);
        copy_from_mapped(inj2_, hin + (size_t) T * (HC + 1) * N, (int64_t) T * HC, cs);
        // a cyclic visit on a later pass: the previous pass's core output - the residual itself on the wrap into the
        // core's first stage, else relayed after the hand-off (the workspace entry overwrites R, so never an alias)
        if (cyc && cvis->mprev_in == 1)
            strata::rt::memcpy_async(R_mprev_, R_, (size_t) T * HC * N * sizeof(float), strata::rt::CopyDeviceToDevice, cs);
        else if (cyc && cvis->mprev_in == 2)
            copy_from_mapped(R_mprev_, hin + (size_t) T * HB, (int64_t) T * HC * N, cs);
    } else if (const NativeEmbed* ne = native_embed()) {       // plan v0.3 P6: the GGUF-form table
        ne->gather_dev(tok_, T, emb_, cs);
        broadcast_streams(emb_, R_, N, (int) HC, T, cs);
    } else {
        const WeightRef* w = wt.find("token_embd.weight");
        if (w == nullptr || w->codebook_iq4nl || (w->code_bits != 2 && w->code_bits != 4 && w->code_bits != 8)) {
            err = "verify: token_embd.weight is missing or not an S2/S4/S8 tensor";
            return false;
        }
        const auto* codes = (const uint8_t*) w->data;
        const auto* scales = (const float*) (codes + w->codes_bytes);
        const auto* offsets = w->has_offset ? (const float*) (codes + w->codes_bytes + w->scales_bytes) : nullptr;
        const uint64_t row_codes = (uint64_t) (w->ne0 / (8 / w->code_bits));
        const uint64_t row_groups = (uint64_t) (w->ne0 / w->group_elems);
        embedding_gather_dev(codes, scales, offsets, tok_, T, w->ne0, w->code_bits, w->code_bias, w->group_elems,
                             row_codes, row_groups, emb_, cs);
        broadcast_streams(emb_, R_, N, (int) HC, T, cs);
    }

    // execution schedule (0..n_layers-1 when loop adapter is off or bypassed; expands core passes when on)
    const auto loop_plan = cyc ? cvis->steps : build_loop_schedule(g.n_layers, g.qsa_interval, lb_, le_, bypass_loaded_);

    // ---------------------------------------------------------------- pre(sidx, group): up to the ring
    auto pre = [&](size_t sidx, int grp) -> bool {
        const LoopStep& stp = loop_plan[sidx];
        const int64_t l = stp.layer;
        const int pass = stp.pass;
        const bool layer_ar_here = layer_ar_.resident(ar_on(), l);
        PdlScope pdl_layer(strata::core::layer_ar_pdl_for_layer(pdl_on, layer_ar_pdl_env_on_, pdl_supported(), G,
                                                                layer_ar_, l));
        const int tb = tb_[grp], te = te_[grp], n = te - tb;
        stamp(l, 0, grp);
        if (stp.save_anchor_before) {
            strata::rt::memcpy_async(R_anchor_ + (size_t) tb * HC * N, Rt(tb), (size_t) n * HC * N * sizeof(float),
                            strata::rt::CopyDeviceToDevice, cs);
        }
        if (stp.run_workspace_entry) {
            loop_workspace_entry(R_anchor_ + (size_t) tb * HC * N, R_mprev_ + (size_t) tb * HC * N, Rt(tb),
                                 pass - 1, n, cs);
        }
        if (stp.run_cross_pass_mixer) {
            loop_cross_pass_mixer(Rt(tb), R_mprev_ + (size_t) tb * HC * N, Rt(tb), pass - 1, stp.core_step, n, cs);
        }
        const LayerView v(wt, l);
        const char* pfx[2] = {"hc_attn_", "hc_ffn_"};
        const WeightRef *wn[2], *wd[2], *wu[2], *wi[2];
        for (int h = 0; h < 2; ++h) {
            wn[h] = need(v, (std::string(pfx[h]) + "norm.weight").c_str(), err);
            wd[h] = need(v, (std::string(pfx[h]) + "down.weight").c_str(), err);
            wu[h] = need(v, (std::string(pfx[h]) + "up.weight").c_str(), err);
            wi[h] = need(v, (std::string(pfx[h]) + "inject.weight").c_str(), err);
            if (!wn[h] || !wd[h] || !wu[h] || !wi[h]) return false;
        }
        // the previous step's FFN write, folded into this step's first read (unless already materialized)
        bool pending = loop_on
                           ? (stp.pending_before && sidx > 0 && !cvec().covers(loop_plan[sidx - 1].layer))
                           : (l > 0 && !cvec().covers(l - 1));
        if (l == 1 && pass == 0 && ple_on) {
            if (grp == 0) {
                if (ar_on()) wait_flag_ge(m_flag_, 1, cs);
                copy_from_mapped(ple_, m_ple_, (int64_t) T * N, cs);
            }
            float* normalized = (float*) ((uint8_t*) ss.ple.scratch + ple_block_scratch_bytes());
            static const bool ple_batch_env = [] {
                const char* e = std::getenv("STRATA_PLE_BATCH");
                return !e || e[0] != '0';
            }();
            const bool ple_batch_kv = ple_batch_env && dec_batch && n > 1 && ss.ple.w.key_bf16 != nullptr &&
                                      ss.ple.w.value_bf16 != nullptr && ple_native_bf16_enabled() &&
                                      ple_native_postops_enabled();
            // S25 (STRATA_PLE_BATCH=1): the key and value projections depend only on each row's n-gram embedding, so
            // the group's rows run through the multi-row forms of the same kernels (the weights read once); every
            // row's arithmetic is the single-row call's. The history-dependent rest stays row by row.
            static const bool ple_batch = [] { const char* e = std::getenv("STRATA_PLE_BATCH"); return e && e[0] == '1'; }();
            PleWeights pw = ss.ple.w;
            const bool nkey = pw.key_native_data != nullptr && pw.key_bf16 == nullptr;
            const bool ple_tree_proj = tree_rec_ && !ple_batch_kv && n > 1 &&
                                       (pw.key_bf16 != nullptr || nkey) && pw.value_bf16 != nullptr;
            const bool batched = !ple_batch_kv && (ple_batch || ple_tree_proj) && n > 1 &&
                                 (pw.key_bf16 != nullptr || nkey) && (ple_native_bf16_enabled() || ple_tree_proj);
            if (ple_batch_kv) {
                try {
                    bf16_gemv_fp32_mmvf_multi(ple_ + (size_t) tb * N, N, ss.ple.w.key_bf16,
                                              xn_ + (size_t) tb * HC * N, HC * N, N, HC * N, n, cs);
                    bf16_gemv_fp32_mmvf_multi(ple_ + (size_t) tb * N, N, ss.ple.w.value_bf16,
                                              z_ + (size_t) tb * N, N, N, N, n, cs);
                } catch (const std::exception& e) {
                    err = std::string("verify PLE multi: ") + e.what();
                    return false;
                }
            } else if (batched) {
                try {
                    if (pw.key_bf16 != nullptr)
                        bf16_gemv_fp32_mmvf_multi(ple_ + tb * N, N, pw.key_bf16, ple_key_ + (size_t) tb * NG_HC_DIM,
                                                  NG_HC_DIM, N, NG_HC_DIM, n, cs);
                    else {
                        native_quantize_q8_1(ple_ + tb * N, xq_, (int) N, n, cs);
                        native_mmvq(pw.key_native_type, pw.key_native_data, xq_, ple_key_ + (size_t) tb * NG_HC_DIM,
                                    (int) N, NG_HC_DIM, n, cs);
                    }
                    bf16_gemv_fp32_mmvf_multi(ple_ + tb * N, N, pw.value_bf16, ple_val_ + tb * N, N, N, N, n, cs);
                } catch (const std::exception& e) {
                    err = std::string("verify PLE batch: ") + e.what();
                    return false;
                }
            }
            // STRATA_DF_PLE (opt-in: STRATA_DF_PLE=1): the window's post-projection steps in one pass, bitwise the per-token loop
            // below (the norms divide at run time as its norms do; the history advances token by token), which also
            // writes the commit's history snapshots.  Scratch: layer 0's expert rows, combined by now, and the
            // hyper-connection read's `lo_`, which the read below rewrites.
            static const bool ple_post_env = [] {
                const char* e = std::getenv("STRATA_DF_PLE");
                return e != nullptr && std::atoi(e) != 0;
            }();
            const bool ple_r97 = (strata::core::r9700_q4_active() &&
                                  strata::core::r9700_q4_env_sub("STRATA_R9700_Q4_PLE_POST", true)) ||
                                 strata::core::kqp_amd_dec();
            const bool ple_post = (ple_batch_kv || (batched && (ple_native_postops_enabled() || tree_rec_))) &&
                                  (ple_post_env || ple_r97 || tree_rec_) && (!batch_rec_ || (slot_runs && !keep_rows));
            if (tree_rec_ && !ple_post) {
                err = "verify: tree PLE requires BF16 or native key and BF16 value projections";
                return false;
            }
            // #783 PR-g (stuchapin909): the window's residual writes in one launch (STRATA_NO_MULTI_GR=1: per token)
            const bool multi_write = pending && !ple_post && dec_batch && !g_no_multi_gr && n > 1;
            if (multi_write) gr_write_multi(Rt(tb), bo_ + tb * N, inj2_ + tb * HC, gs, Rt(tb), n, cs);
            if (ple_post) {
                float* qn = parts_ + (size_t) tb * K * N;           // n x 10240 (K * N = 25600 per row)
                float* gated = hit_out_ + (size_t) tb * K * N;      // n x 10240
                float* pgate = lo_ + (size_t) tb * g.hc_lr;         // n x 4
                try {
                    if (pending) {
                        if (gr_native_mmvf_enabled())   // gr_write's native write for the n rows in one launch
                            native_gr_post_multi(Rt(tb), bo_ + tb * N, inj2_ + tb * HC, Rt(tb), (int) N, (int) HC, n, HC * N,
                                                 N, HC, cs);
                        else
                            for (int t = tb; t < te; ++t) gr_write(Rt(t), bo_ + t * N, inj2_ + t * HC, gs, Rt(t), cs);
                    }
                    float* pk_buf = ple_batch_kv ? xn_ : ple_key_;
                    float* pv_buf = ple_batch_kv ? z_ : ple_val_;
                    if (tree_rec_) {
                        native_ple_postops_tree_snap(pk_buf + (size_t) tb * HC * N, Rt(tb), pv_buf + (size_t) tb * N,
                                                     ss.ple.hist, ss.ple.w, qn, gated, pgate, n, d_tree_parent_,
                                                     hist_snap_ + (size_t) tb * HS, cs);
                    } else
                    if (batch_rec_) {
                        for (int t = tb; t < te;) {
                            const int first = t;
                            t = run_end(first, te, true);
                            const int m = t - first;
                            native_ple_postops_batch_snap(pk_buf + (size_t) first * HC * N, Rt(first), pv_buf + (size_t) first * N,
                                                          slot_ss(first).ple_hist, ss.ple.w, qn, gated, pgate, m,
                                                          hist_snap_ + (size_t) first * HS, cs);
                        }
                    } else {
                        native_ple_postops_batch_snap(pk_buf + (size_t) tb * HC * N, Rt(tb), pv_buf + (size_t) tb * N, ss.ple.hist,
                                                      ss.ple.w, qn, gated, pgate, n, hist_snap_ + (size_t) tb * HS, cs);
                    }
                } catch (const std::exception& e) {
                    err = std::string("verify PLE (window): ") + e.what();
                    return false;
                }
            } else
            for (int t = tb; t < te; ++t) {
                if (batched) { pw.pre_key = ple_key_ + (size_t) t * NG_HC_DIM; pw.pre_value = ple_val_ + t * N; }
                if (pending && !multi_write) gr_write(Rt(t), bo_ + t * N, inj2_ + t * HC, gs, Rt(t), cs);
                PleOut po;
                po.normalized = normalized;
                po.result = Rt(t);
                float* hist = batch_rec_ ? slot_ss(t).ple_hist : ss.ple.hist;   // the row's own history
                try {
                    if (ple_batch_kv) {
                        ple_block_projected(xn_ + (size_t) t * HC * N, z_ + (size_t) t * N, Rt(t), hist,
                                            ss.ple.w, po, ss.ple.scratch, cs);
                    } else {
                        ple_block(ple_ + t * N, Rt(t), hist, pw, po, ss.ple.scratch, cs);
                    }
                    ple_history_advance(hist, normalized, cs);
                } catch (const std::exception& e) {
                    err = std::string("verify PLE: ") + e.what();
                    return false;
                }
                if (!keep_rows) copy_from_mapped(hist_snap_ + (size_t) t * HS, hist, HS, cs);
            }
            pending = false;
        }
        auto gr_read_group = [&](int half, bool apply, float* inj_prev, float* inj_out) {
            strata::dispatch::notef("hc read: weights Q8_0 copies=%ld (0 = bf16 rows), half=%ld, qfuse=%ld", (long) (wd[half]->hc_q8 != nullptr), (long) half, (long) (qcnt_ != nullptr));
            FusedGrArgs fa[kFusedGrWideT];
            for (int t = tb; t < te; ++t) {
                FusedGrArgs& a = fa[t - tb];
                a.R = Rt(t); a.R_out = Rt(t); a.apply = apply;
                a.bo_prev = bo_ + t * N; a.inj_prev = inj_prev + t * HC;
                a.w_norm = (const float*) wn[half]->data; a.w_down = (const uint16_t*) wd[half]->data;
                a.w_up = (const uint16_t*) wu[half]->data; a.w_inject = (const uint16_t*) wi[half]->data;
                a.q8_down = (const uint8_t*) wd[half]->hc_q8; a.q8_up = (const uint8_t*) wu[half]->hc_q8;
                a.q8_inject = (const uint8_t*) wi[half]->hc_q8;
                a.s_down = wd[half]->q8_scale; a.s_up = wu[half]->q8_scale;
                a.eps = EPS; a.lo = lo_ + t * g.hc_lr; a.rs = rs_ + t * HC;
                a.inject_out = inj_out + t * HC; a.mixed = mixed_ + t * N;
                if (qcnt_ != nullptr) {   // S26 STRATA_QFUSE: the consumer's q8_1 image written by the read itself
                    a.q8_cnt = qcnt_;
                    if (half == 0) a.q8_mixed = xq_ + (size_t) (t - tb) * (N / 32) * 36;
                    else if (strata::kernels::cpu::expert_layout().native) a.q8_mixed = nat_xq_ + (size_t) t * (N / 32) * 36;
                }
            }
            if (strata::kernels::fused_gr_read_persist(fa, n, cs)) return false;   // STRATA_HC_PERSIST=1; q8_mixed is never set there
            return gr_read(fa, n, xn_ + (size_t) tb * HC * N, cs, (prof_on_ && grp == 0) ? prof_ : nullptr,
                                (int) (l * kProfPer + (half == 0 ? 27 : 30)));
        };
        const bool q8_attn = gr_read_group(0, pending, inj2_, inj_);   // true: xq_ holds mixed's q8_1 (STRATA_QFUSE)
        // --draft-tap block-input: the tensor this layer's attention reads, after the hyper-connection mix and per-stream norm (gr_read
        // above, into mixed_) and before any attention kernel - the Qwen4/RadixArk tap.  The default style taps the layer's completed output
        // in post() instead (df2_tap_gr); each style writes the layer's own tap slot only, so neither can overwrite the other.
        if (tap_on_ && tap_block_ && (!batch_rec_ || tap_batch_) && l >= 0 && l < (int64_t) tap_slot_.size() && tap_slot_[(size_t) l] >= 0) {
            const int64_t nt = (int64_t) tap_layers_.size();
            strata::kernels::df2_tap_rows(mixed_ + (size_t) tb * N, tap_dev_ + ((size_t) tb * nt + (size_t) tap_slot_[(size_t) l]) * N,
                                          nt * N, N, 1, n, cs);
        }
        {   // measurement only: STRATA_DUMMY_NODES=k adds k empty kernel nodes per layer (what one node costs in a window)
            static const int dummy = [] { const char* e = std::getenv("STRATA_DUMMY_NODES"); return e != nullptr ? std::atoi(e) : 0; }();
            for (int d = 0; d < dummy; ++d) gpu_noop(cs);
        }
        if (inputs_pending) {   // the window's steps and positions, before the first mixer reads them
            join(1);
            inputs_pending = false;
        }
        stamp(l, 1, grp);
        float* xm = mixed_ + tb * N;
        bool il_ready = false;   // xil_ holds xq_'s interleaved copy (reset whenever xq_ is rewritten)
        // a projection input's q8_1 blocks and their interleaved copy in one launch (native_quantize_q8_1_il, the same
        // bytes): Turing default (+0.5..+1 % decode, two launches fewer per GDN layer and per QSA layer); STRATA_QIL=0 / 1
        // forces it off / on
        auto quant_in = [&](const float* x, int n_in) {
            static const int qil_env = [] { const char* v = std::getenv("STRATA_QIL"); return v != nullptr ? std::atoi(v) : -1; }();
            const bool qil = qil_env >= 0 ? qil_env != 0 : device_is_sm75();
            if (qil && n >= 2 && n <= 4 && g_mmvq_il()) {
                strata::kernels::native_quantize_q8_1_il(x, xq_, xil_, n_in, n, cs);
                il_ready = true;
                return;
            }
            native_quantize_q8_1(x, xq_, n_in, n, cs);
            il_ready = false;
        };
        auto mm = [&](const WeightRef* w, float* out, int n_in, int n_out) {
            if (g_mmvq_il() && strata::kernels::native_mmvq_il_supported(w->native_type, n, n_out)) {
                if (!il_ready && n >= 2) {   // one column reads the plain q8_1 blocks
                    strata::kernels::native_q8_1_interleave(xq_, xil_, n_in, n, cs);
                    il_ready = true;
                }
                strata::kernels::native_mmvq_il(w->native_type, w->native_data, xq_, xil_, out, n_in, n_out, n, cs);
            } else {
                native_mmvq(w->native_type, w->native_data, xq_, out, n_in, n_out, n, cs);
            }
        };
        try {
            if (!strata::model::layer_slot_from_geometry(g, l).is_qsa()) {
                // ======================= GDN =======================
                const WeightRef *wqkv = need(v, "attn_qkv.weight", err), *wg = need(v, "attn_gate.weight", err),
                                *wout = need(v, "ssm_out.weight", err), *wa = need(v, "ssm_alpha.weight", err),
                                *wb = need(v, "ssm_beta.weight", err), *wc = need(v, "ssm_conv1d.weight", err),
                                *wnm = need(v, "ssm_norm.weight", err), *wdt = need(v, "ssm_dt.bias", err),
                                *wsa = need(v, "ssm_a", err);
                if (!wqkv || !wg || !wout || !wa || !wb || !wc || !wnm || !wdt || !wsa) return false;
                if (!native_of(wqkv, v.name("attn_qkv.weight"), err) || !native_of(wg, v.name("attn_gate.weight"), err) ||
                    !native_of(wout, v.name("ssm_out.weight"), err))
                    return false;
                const int64_t gi = stp.gdn_slot;
                float* state = ss.gdn_state + (size_t) (gi - ss.gdn_ord0) * gdn_floats;
                float* conv = state + strata::model::state_schema_from_geometry(g).recurrent_floats;
                float* qkv = qkv_L_ + (size_t) gi * MT * C;
                float* hb = h_L_ + (size_t) gi * MT * C;
                float* gate = gate_L_ + (size_t) gi * MT * HV;
                float* beta = beta_L_ + (size_t) gi * MT * HV;
                const bool has_gdn_l = loop_on && loop_adapter().has_gdn_lora(pass, l);
                const bool has_ab_l = loop_on && (loop_adapter().has_lora(pass, l, LoopTarget::kGdnA) ||
                                                  loop_adapter().has_lora(pass, l, LoopTarget::kGdnB));
                const bool gdn_sidem = sidem && !has_gdn_l;
                const bool gdn_side_proj = side_proj && !has_gdn_l;
                const bool gdn_br = br && !has_gdn_l;
                const bool use_mk = !has_gdn_l && g_megakernel() && mk_counters_ != nullptr && lb_ == 0 && le_ == g.n_layers &&
                                    next_ == nullptr && !gdn_br && !gdn_sidem && !gdn_side_proj && !batch_rec_ && !self_commit &&
                                    tb == 0 && n >= 1 && n <= 8 && wqkv->native_type == 8 && wg->native_type == 8 &&
                                    wout->native_type == 8 &&
                                    // the megakernel reads the GGUF blocks: none left in a STRATA_Q8_INPLACE=1 matrix
                                    !strata::kernels::native_q8_0_is_inplace(wqkv->native_data) &&
                                    !strata::kernels::native_q8_0_is_inplace(wg->native_data) &&
                                    !strata::kernels::native_q8_0_is_inplace(wout->native_data);
                if (use_mk) {
                    mk_in_graph_ = true;
                    strata::kernels::MkGdnArgs mka;
                    mka.x = xm; mka.xq = xq_; mka.w_qkv = wqkv->native_data; mka.w_z = wg->native_data; mka.w_out = wout->native_data;
                    mka.qkv = qkv; mka.z = z_; mka.hist = conv; mka.w_conv = (const float*) wc->data; mka.h = hb;
                    mka.w_alpha = (const uint16_t*) wa->data; mka.w_beta = (const uint16_t*) wb->data;
                    mka.dt = (const float*) wdt->data; mka.ssm_a = (const float*) wsa->data; mka.gate = gate; mka.beta = beta;
                    mka.state = state; mka.gamma = (const float*) wnm->data; mka.y = y_; mka.yq = xq_; mka.bo = bo_;
                    mka.n_embd = (int) N; mka.conv_channels = (int) C; mka.value_dim = (int) ZV; mka.h_k = (int) HK; mka.h_v = (int) HV;
                    mka.eps = EPS; mka.counters = mk_counters_; mka.stall = m_mk_stall_;
                    if (q8_attn) mka.diag |= 32;
                    strata::kernels::mk_gdn_dense(mka, n, cs);
                    stamp(l, 2, grp); stamp(l, 3, grp); stamp(l, 4, grp); stamp(l, 5, grp); stamp(l, 6, grp);
                    il_ready = false;
                } else {
                if (gdn_sidem) {   // the gates (a few blocks, latency-bound) beside the projections, joined below
                    if (!branch(mfork_, cs, side_, "fork")) return false;
                    gdn_ab_multi(xm, (const uint16_t*) wa->data, (const uint16_t*) wb->data, (const float*) wdt->data,
                                 (const float*) wsa->data, gate + (size_t) tb * HV, beta + (size_t) tb * HV, (int) N,
                                 (int) HV, n, side_);
                    note_prio_tail(side_, 1);
                    if (strata::rt::event_record(mjoin_, side_) != strata::rt::Ok) { err = "verify: the GDN gates' branch could not join"; return false; }
                }
                if (!q8_attn) quant_in(xm, (int) N);
                bool gdn_qkvz_fused = false;
                const bool gdn_can_fuse_qkvz = false;
                if (!gdn_qkvz_fused && !gdn_can_fuse_qkvz && gdn_side_proj) {   // the gate projection (compute-bound for i-quants) beside qkv and the conv
                    // the branch reads F4's interleaved copy too (written on cs before the fork; bitwise native_mmvq's
                    // output), and qkv is recorded before the branch's launch, so its grid is dispatched first and the
                    // conv / recurrence that wait for it start sooner (z is read only after the recurrence)
                    const bool g_il = g_mmvq_il() && strata::kernels::native_mmvq_il_supported(wg->native_type, n, (int) ZV);
                    if (g_il && !il_ready && n >= 2) {
                        strata::kernels::native_q8_1_interleave(xq_, xil_, (int) N, n, cs);
                        il_ready = true;
                    }
                    if (!branch(pfork_, cs, side2_, "fork")) return false;
                    mm(wqkv, qkv + (size_t) tb * C, (int) N, (int) C);
                    if (g_il) strata::kernels::native_mmvq_il(wg->native_type, wg->native_data, xq_, xil_, z_ + (size_t) tb * ZV,
                                                              (int) N, (int) ZV, n, side2_);
                    else native_mmvq(wg->native_type, wg->native_data, xq_, z_ + (size_t) tb * ZV, (int) N, (int) ZV, n, side2_);
                    if (strata::rt::event_record(pjoin_, side2_) != strata::rt::Ok) { err = "verify: the gate projection's branch could not join"; return false; }
                }
                if (gdn_br) {   // STRATA_DF_BRANCH: a/b and z beside q/k/v and the conv; all of them read only this layer's input
                    fork(0);
                    gdn_ab_multi(xm, (const uint16_t*) wa->data, (const uint16_t*) wb->data, (const float*) wdt->data,
                                 (const float*) wsa->data, gate + (size_t) tb * HV, beta + (size_t) tb * HV, (int) N,
                                 (int) HV, n, df_side_[0]);
                    if (!gdn_qkvz_fused && !gdn_can_fuse_qkvz) {
                        fork(1);
                        native_mmvq(wg->native_type, wg->native_data, xq_, z_ + (size_t) tb * ZV, (int) N, (int) ZV, n,
                                    df_side_[1]);
                    }
                }
                const bool fuse_ab = fuse_convab_on() && !gdn_br && !batch_rec_ && !tree_rec_ && !prof_on_ && !gdn_sidem && !has_ab_l;
                strata::dispatch::notef("gdn layer: side_gates=%ld side_proj=%ld df_branch=%ld", (long) gdn_sidem, (long) gdn_side_proj, (long) gdn_br);
                strata::dispatch::notef("gdn layer: conv+ab fused=%ld batch_rows=%ld", (long) fuse_ab, (long) batch_rec_);
                bool gdn_z_fused = false;
                if (!gdn_side_proj && !gdn_qkvz_fused) {   // with side_proj: above, first
                    if (!gdn_z_fused) mm(wqkv, qkv + (size_t) tb * C, (int) N, (int) C);
                }
                if (has_gdn_l) loop_lora_add(xm, (int) N, qkv + (size_t) tb * C, (int) C, pass, l, LoopTarget::kGdnQkv, n, cs);
                stamp(l, 2, grp);
                bool gdn_q_done = false;
                const bool gdn_qfuse = g_qfuse() || ((strata::core::r9700_q4_gdn_fuse_q8() || strata::core::kqp_amd_dec()) && !self_commit && !batch_rec_);
                bool gdn_coop_done = false;
                if (!gdn_coop_done) {
                if (batch_rec_ && g_batch_gdn_groups &&
                    te - tb <= (nv8211_batch_wide() ? (int) strata::kernels::kVerifyMaxT : 8)) {
                    strata::kernels::GdnConvGroups cg;
                    for (int t = tb; t < te;) {
                        const int first = t;
                        while (t < te && brow_[t] == brow_[first]) ++t;
                        SessionState& sx = slot_ss(first);
                        cg.conv[cg.n] = sx.gdn_state + (size_t) (gi - sx.gdn_ord0) * gdn_floats +
                                        (uint64_t) strata::model::state_schema_from_geometry(g).recurrent_floats;
                        cg.first[cg.n] = first;
                        cg.ntok[cg.n++] = t - first;
                        if (cg.n == strata::kernels::kGdnGroupsMax) {
                            gdn_conv_l2_groups(cg, qkv, (const float*) wc->data, hb, (int) C, (int) (2 * HK), EPS, keep_rows, cs);
                            cg = strata::kernels::GdnConvGroups{};
                        }
                    }
                    if (cg.n > 0)
                        gdn_conv_l2_groups(cg, qkv, (const float*) wc->data, hb, (int) C, (int) (2 * HK), EPS, keep_rows, cs);
                } else
                if (batch_rec_) {   // contiguous rows may be proposals for the same slot
                    for (int t = tb; t < te;) {
                        const int first = t;
                        while (t < te && brow_[t] == brow_[first]) ++t;
                        SessionState& sx = slot_ss(first);
                        const float* cx = sx.gdn_state + (size_t) (gi - sx.gdn_ord0) * gdn_floats +
                                          (uint64_t) strata::model::state_schema_from_geometry(g).recurrent_floats;
                        gdn_conv_l2_multi(cx, qkv + (size_t) first * C, (const float*) wc->data,
                                          hb + (size_t) first * C, (int) C, (int) (2 * HK), EPS, t - first, cs, 0,
                                          keep_rows);
                    }
                } else
                // a one-token window keeps its token: it advances the conv history and the state itself (commit)
                if (tree_rec_) {
                    gdn_conv_l2_tree(conv, qkv + (size_t) tb * C, (const float*) wc->data,
                                     hb + (size_t) tb * C, (int) C, (int) (2 * HK), EPS, n, d_tree_parent_, cs);
                } else
                if (fuse_ab)   // 143-amdk: the conv and the a/b projections in one launch
                    gdn_conv_ab_multi(conv, qkv, (const float*) wc->data, hb, (int) C, (int) (2 * HK), EPS, n, tb, self_commit,
                                      xm, (const uint16_t*) wa->data, (const uint16_t*) wb->data, (const float*) wdt->data,
                                      (const float*) wsa->data, gate + (size_t) tb * HV, beta + (size_t) tb * HV, (int) N,
                                      (int) HV, cs);
                else
                gdn_conv_l2_multi(conv, qkv, (const float*) wc->data, hb, (int) C, (int) (2 * HK), EPS, n, cs, tb,
                                  self_commit);
                stamp(l, 3, grp);
                if (gdn_br) {   // gate, beta and z, before the recurrence reads them
                    join(0);
                    if (!gdn_qkvz_fused) join(1);
                } else {
                if (has_ab_l) {
                    bf16_gemv_fp32_mmvf_multi(xm, N, (const uint16_t*) wa->data, ab_alpha_ + (size_t) tb * HV, HV, N, HV, n, cs);
                    bf16_gemv_fp32_mmvf_multi(xm, N, (const uint16_t*) wb->data, ab_beta_ + (size_t) tb * HV, HV, N, HV, n, cs);
                    loop_lora_add(xm, (int) N, ab_alpha_ + (size_t) tb * HV, (int) HV, pass, l, LoopTarget::kGdnA, n, cs);
                    loop_lora_add(xm, (int) N, ab_beta_ + (size_t) tb * HV, (int) HV, pass, l, LoopTarget::kGdnB, n, cs);
                    loop_gdn_ab_epilogue(ab_alpha_ + (size_t) tb * HV, ab_beta_ + (size_t) tb * HV,
                                         (const float*) wdt->data, (const float*) wsa->data,
                                         gate + (size_t) tb * HV, beta + (size_t) tb * HV, (int) HV, n, cs);
                } else if (!fuse_ab && !gdn_sidem)   // the gates: the HIP fused conv kernel (143-amdk) or the side mixer's branch, else here
                gdn_ab_multi(xm, (const uint16_t*) wa->data, (const uint16_t*) wb->data, (const float*) wdt->data,
                             (const float*) wsa->data, gate + (size_t) tb * HV, beta + (size_t) tb * HV, (int) N, (int) HV,
                             n, cs);
                stamp(l, 4, grp);
                if (!gdn_side_proj && !gdn_qkvz_fused && !gdn_z_fused) mm(wg, z_ + (size_t) tb * ZV, (int) N, (int) ZV);
                if (has_gdn_l) loop_lora_add(xm, (int) N, z_ + (size_t) tb * ZV, (int) ZV, pass, l, LoopTarget::kGdnZ, n, cs);
                stamp(l, 5, grp);
                if (!gdn_qkvz_fused && gdn_side_proj && strata::rt::stream_wait_event(cs, pjoin_, 0) != strata::rt::Ok) {
                    err = "verify: the gate projection's branch could not join";
                    return false;
                }
                if (gdn_sidem && strata::rt::stream_wait_event(cs, mjoin_, 0) != strata::rt::Ok) {
                    err = "verify: the GDN gates' branch could not join";
                    return false;
                }
                }
                // the recurrence from the untouched state over tokens [0, te); parallel across up to kVerifyMaxT slot runs!
                int n_gdn_grp = 0;
                if (batch_rec_ && g_batch_gdn_groups) {
                    for (int t = tb; t < te;) {
                        const int first = t;
                        while (t < te && brow_[t] == brow_[first]) ++t;
                        ++n_gdn_grp;
                    }
                }
                if (batch_rec_ && g_batch_gdn_groups && n_gdn_grp > 0 &&
                    (nv8211_batch_wide() ? n_gdn_grp <= (int) strata::kernels::kGdnGroupsMax : te - tb <= 8)) {   // 0.1.75.1: te - tb <= 8
                    strata::kernels::GdnGroups gg;
                    for (int t = tb; t < te;) {
                        const int first = t;
                        while (t < te && brow_[t] == brow_[first]) ++t;
                        SessionState& sx = slot_ss(first);
                        gg.state[gg.n] = sx.gdn_state + (size_t) (gi - sx.gdn_ord0) * gdn_floats;
                        gg.first[gg.n] = first;
                        gg.ntok[gg.n] = t - first;
                        gg.keep[gg.n] = keep_rows ? one_ : nullptr;   // STRATA_BATCH_SELF_COMMIT: the window keeps its one-row groups itself
                        ++gg.n;
                    }
                    bool deferred = false;
                    for (int t = tb; deferred && t < te;) {
                        const int first = t;
                        while (t < te && brow_[t] == brow_[first]) ++t;
                        SessionState& sx = slot_ss(first);
                        deferred = t - first == 1 && sx.gdn_defer != nullptr;
                    }
                    if (deferred) {
                        strata::kernels::GdnDeferredGroups dg;
                        for (int t = tb; t < te; ++t) {
                            SessionState& sx = slot_ss(t);
                            const size_t index = (size_t)(gi - sx.gdn_ord0);
                            dg.state[dg.n] = gg.state[dg.n];
                            dg.deferred[dg.n] = static_cast<strata::kernels::GdnDeferredHead*>(sx.gdn_defer) + index * HV;
                            dg.first[dg.n] = t;
                            dg.ntok[dg.n++] = 1;
                        }
                    } else {
                        for (int t = tb; t < te;) {
                            const int first = t;
                            while (t < te && brow_[t] == brow_[first]) ++t;
                            slot_ss(first).flush_gdn_deferred_layer(gi, cs);
                        }
                        if (g_qfuse() && !keep_rows && tb == 0) {
                            strata::kernels::gdn_step_norm_groups_q8(gg, hb, (int) C, gate, beta, z_, (const float*) wnm->data, EPS,
                                                                     y_, (int) HK, (int) HV, false, cs, false, (void*) xq_);
                            gdn_q_done = true;
                        } else
                            strata::kernels::gdn_step_norm_groups(gg, hb, (int) C, gate, beta, z_, (const float*) wnm->data, EPS,
                                                                  y_, (int) HK, (int) HV, keep_rows, cs);
                    }
                } else
                if (batch_rec_) {   // each slot's recurrence over its own proposed-token group
                    for (int t = tb; t < te;) {
                        const int first = t;
                        while (t < te && brow_[t] == brow_[first]) ++t;
                        SessionState& sx = slot_ss(first);
                        sx.flush_gdn_deferred_layer(gi, cs);
                        float* stx = sx.gdn_state + (size_t) (gi - sx.gdn_ord0) * gdn_floats;
                        gdn_step_norm_multi(stx, hb + (size_t) first * C, (int) C, gate + (size_t) first * HV,
                                            beta + (size_t) first * HV, z_ + (size_t) first * ZV,
                                            (const float*) wnm->data, EPS, y_ + (size_t) first * ZV,
                                            (int) HK, (int) HV, t - first, keep_rows ? one_ : nullptr, cs, 0);
                    }
                } else
                if (tree_rec_ && !tree_seq_gdn_) {
                    ss.flush_gdn_deferred_layer(gi, cs);
                    gdn_tree_wy_norm(state, hb, (int) C, gate, beta, z_, (const float*) wnm->data, EPS, y_,
                                     (int) HK, (int) HV, te, d_tree_parent_, d_tree_anc_, cs,
                                     gdn_qfuse ? (void*) xq_ : nullptr,
                                     d_tree_parent_ + kTreeCap);
                } else
                {
                    ss.flush_gdn_deferred_layer(gi, cs);
                    gdn_step_norm_multi(state, hb, (int) C, gate, beta, z_, (const float*) wnm->data, EPS, y_, (int) HK,
                                        (int) HV, te, self_commit ? one_ : nullptr, cs, tb, gdn_qfuse ? (void*) xq_ : nullptr);
                }
                } // !gdn_coop_done
                stamp(l, 6, grp);
                // STRATA_QFUSE / R9700_Q4_GDN_FUSE_Q8: done above by gdn_step_norm_multi / gdn_tree_wy_norm / gdn_step_norm_groups_q8;
                // fallback batch paths pass no q8_1 destination (#1139) and quantize here as without QFUSE.
                if (!(batch_rec_ ? gdn_q_done : gdn_qfuse)) quant_in(y_ + (size_t) tb * ZV, (int) ZV);
                else il_ready = false;
                mm(wout, bo_ + tb * N, (int) ZV, (int) N);
                if (has_gdn_l) loop_lora_add(y_ + (size_t) tb * ZV, (int) ZV, bo_ + (size_t) tb * N, (int) N, pass, l, LoopTarget::kGdnOut, n, cs);
                }
            } else {
                // ======================= QSA =======================
                const int64_t qi = stp.qsa_slot;
                const QsaState& st = ss.qsa_states[qi];
                const bool has_qsa_l = loop_on && (loop_adapter().has_lora(pass, l, LoopTarget::kQsaQ) ||
                                                   loop_adapter().has_lora(pass, l, LoopTarget::kQsaK) ||
                                                   loop_adapter().has_lora(pass, l, LoopTarget::kQsaV) ||
                                                   loop_adapter().has_lora(pass, l, LoopTarget::kQsaO));
                const WeightRef *wik = need(v, "indexer.k_proj.weight", err), *wq = need(v, "attn_q.weight", err),
                                *wk = need(v, "attn_k.weight", err), *wv = need(v, "attn_v.weight", err),
                                *wo = need(v, "attn_output.weight", err), *wiq = need(v, "indexer.q_proj.weight", err),
                                *wqn = need(v, "attn_q_norm.weight", err), *wkn = need(v, "attn_k_norm.weight", err),
                                *wiqn = need(v, "indexer.q_norm.weight", err), *wikn = need(v, "indexer.k_norm.weight", err);
                if (!wik || !wq || !wk || !wv || !wo || !wiq || !wqn || !wkn || !wiqn || !wikn) return false;
                if (!native_of(wq, v.name("attn_q.weight"), err) || !native_of(wk, v.name("attn_k.weight"), err) ||
                    !native_of(wv, v.name("attn_v.weight"), err) || !native_of(wo, v.name("attn_output.weight"), err))
                    return false;
                auto norm_rope_on = [&](float* data, const WeightRef* norm, int rows, int cols, const int32_t* pos,
                                        strata::rt::Stream sx) {
                    if (native_qsa_enabled()) native_qsa_rms_norm_weighted(data, (const float*) norm->data, data, cols, rows, EPS, sx);
                    else rms_norm_weighted(data, (const float*) norm->data, rows, cols, EPS, sx);
                    if (native_rope_enabled()) native_rope_apply(data, data, rows, cols, (int) s.n_rot, rope_scaling(), pos, sx);
                    else rope_neox_apply(data, data, rows, cols, (int) s.n_rot, st.cos_tab, st.sin_tab, pos, sx);
                };
                // #783 PR-f (stuchapin909): the per-head RMSNorm and the rope in one launch, bit-identical to the pair
                // (rope_parity check 6); STRATA_NO_NORM_ROPE=1 keeps the two; off on HIP until its parity check passes
                const bool r97_nr =
                    false;
                const bool fuse_nr = native_qsa_enabled() && native_rope_enabled() &&
                                     (r97_nr || native_norm_rope_usable((int) HD, (int) s.n_rot));
                auto norm_rope = [&](float* data, const WeightRef* norm, int rows, int cols, const int32_t* pos) {
                    if (fuse_nr && ((r97_nr && (cols == 128 || cols == 256) && (int) s.n_rot == 64) ||
                                    native_norm_rope_usable(cols, (int) s.n_rot))) {
                        native_qsa_rms_norm_rope(data, cols, (const float*) norm->data, data, rows, cols, (int) s.n_rot, EPS,
                                                 rope_scaling(), pos, cs);
                        return;
                    }
                    norm_rope_on(data, norm, rows, cols, pos, cs);
                };
                float* idx_raw = idx_raw_L_ + (size_t) qi * MT * ID;
                // the per-token GEMVs / norms / RoPEs / copies of this layer as one launch over the
                // window's rows each - row-wise identical arithmetic (STRATA_DEC_BATCH=0: token by token)
                // STRATA_DF_QB_Q4 (default on since 0.1.45; STRATA_DF_QB_Q4=0 gives the old token-by-token path): a Q4_0 KV cache
                // takes the batched window too - its one per-token extra, the query's rotation, is row-wise and the batched
                // path rotates (270650e).  The generated ids are identical (p620 gfx1201, A4000 sm_86, P100 sm_60, short and
                // long prompts), and the 6-token verify graph is 1950 nodes instead of 2610 (#2403: an RX 6900 XT faulted in
                // the first verify graph launch with --kv q4_0 + KV streaming + MTP; whether the graph size is the cause is
                // not confirmed)
                static const bool qb_q4 = [] {
                    const char* e = std::getenv("STRATA_DF_QB_Q4");
                    return e == nullptr || std::atoi(e) != 0;
                }();
                const bool qb = dec_batch && n > 1 && native_qsa_enabled() && native_rope_enabled() && (!st.kv_q4 || qb_q4);
                if (!q8_attn) quant_in(xm, (int) N);
                // STRATA_DF_BRANCH: the query side (q and its norm/RoPE/rotation on side 0, the indexer query on side 1)
                // beside the K/V side; the indexer query joins before the block scores, the query before attention
                const bool qbr = br && qb && !has_qsa_l;
                bool qsa_qkv_fused = false;
                auto try_fuse_qsa_qkv = [&]() {
                };
                if (qbr) {
                    try_fuse_qsa_qkv();
                    const bool qsa_can_fuse_qkv = false;
                    if (qsa_can_fuse_qkv) {
                        fork(1);
                        bf16_gemv_fp32_mmvf_multi(mixed_ + tb * N, N, (const uint16_t*) wiq->data, qidx_ + tb * IQ * ID,
                                                  IQ * ID, N, IQ * ID, n, df_side_[1]);
                        norm_rope_on(qidx_ + tb * IQ * ID, wiqn, (int) (n * IQ), (int) ID, pos_i + tb * IQ, df_side_[1]);
                        if (qsa_qkv_fused) {
                            fork(0);
                            copy_rows_strided(qcur_ + tb * NH * HD, qfull_ + tb * NH * 2 * HD, (int64_t) n * NH, HD, 2 * HD,
                                              df_side_[0]);
                            norm_rope_on(qcur_ + tb * NH * HD, wqn, (int) (n * NH), (int) HD, pos_ + tb * NH, df_side_[0]);
                            if (st.kv_rot) fwht256_inplace_cuda(qcur_ + tb * NH * HD, (int64_t) n * NH, df_side_[0]);
                        }
                    }
                    if (!qsa_can_fuse_qkv || !qsa_qkv_fused) {
                        fork(0);
                        if (!qsa_qkv_fused)
                            native_mmvq(wq->native_type, wq->native_data, xq_, qfull_ + tb * NH * 2 * HD, (int) N,
                                        (int) (NH * 2 * HD), n, df_side_[0]);
                        copy_rows_strided(qcur_ + tb * NH * HD, qfull_ + tb * NH * 2 * HD, (int64_t) n * NH, HD, 2 * HD,
                                          df_side_[0]);
                        norm_rope_on(qcur_ + tb * NH * HD, wqn, (int) (n * NH), (int) HD, pos_ + tb * NH, df_side_[0]);
                        if (st.kv_rot) fwht256_inplace_cuda(qcur_ + tb * NH * HD, (int64_t) n * NH, df_side_[0]);   // <Hq, Hk> = <q, k>
                        if (!qsa_can_fuse_qkv) {
                            fork(1);
                            bf16_gemv_fp32_mmvf_multi(mixed_ + tb * N, N, (const uint16_t*) wiq->data, qidx_ + tb * IQ * ID,
                                                      IQ * ID, N, IQ * ID, n, df_side_[1]);
                            norm_rope_on(qidx_ + tb * IQ * ID, wiqn, (int) (n * IQ), (int) ID, pos_i + tb * IQ, df_side_[1]);
                        }
                    }
                }
                // STRATA_SIDE_MIXER=1 / =2 (fork Eddoursul 34a35db + b063c13): the indexer's key projection,
                // the tail's snapshot, its keys appended, its query projection, norm and RoPE, the block scores and the
                // top-k read only the mixer's input and the indexer's own state - =1 runs them on a branch beside the
                // attention's projections; =2 also the queries' chain on a second branch.  Each step below is
                // the in-line code with its stream as a parameter; with the switch off they run on cs in the same order
                // as before (STRATA_DF_BRANCH, the same idea for fewer of these steps, is off whenever this is on).
                auto norm_rope_s = [&](float* data, const WeightRef* norm, int rows, int cols, const int32_t* pos, strata::rt::Stream ns) {
                    if (fuse_nr && ((r97_nr && (cols == 128 || cols == 256) && (int) s.n_rot == 64) ||
                                    native_norm_rope_usable(cols, (int) s.n_rot))) {
                        native_qsa_rms_norm_rope(data, cols, (const float*) norm->data, data, rows, cols, (int) s.n_rot, EPS,
                                                 rope_scaling(), pos, ns);
                        return;
                    }
                    norm_rope_on(data, norm, rows, cols, pos, ns);
                };
                auto idx_key = [&](strata::rt::Stream ns) {
                    if (qb) bf16_gemv_fp32_mmvf_multi(mixed_ + tb * N, N, (const uint16_t*) wik->data, idx_raw + tb * ID, ID, N, ID, n, ns);
                    else for (int t = tb; t < te; ++t)
                        bf16_gemv_fp32_mmvf(mixed_ + t * N, (const uint16_t*) wik->data, idx_raw + t * ID, (int) N, (int) ID, ns);
                };
                auto idx_snap = [&](strata::rt::Stream ns) {
                    if (batch_rec_) {   // snapshot each slot's indexer tail before its first proposed row
                        for (int t = tb; t < te && !keep_rows; ++t)
                            if (t == tb || brow_[t] != brow_[t - 1])
                                copy_from_mapped(tail_snap_b_ + ((size_t) brow_[t] * nQall + qi) * TS,
                                                 slot_ss(t).qsa_states[qi].idx_tail, TS, ns);
                    } else
                    if (grp == 0) copy_from_mapped(tail_snap_ + (size_t) qi * TS, st.idx_tail, TS, ns);
                };
                auto idx_append = [&](strata::rt::Stream ns) {
                    if (tree_rec_) return;
                    auto make_idx_bufs = [](const QsaState& sx) -> QsaIndexerBuffers {
                        const int32_t* pt = sx.idx_pooled_shared ? sx.page_table : nullptr;
                        const int64_t pp = (sx.idx_pooled_shared && sx.shared_kv && sx.shared_kv->arena)
                                               ? sx.shared_kv->arena->total_pages : 0;
                        return QsaIndexerBuffers{sx.idx_tail, sx.idx_dead, sx.idx_pooled, sx.idx_block_pos, pt, pp};
                    };
                    if (batch_rec_ && !g_no_batch_kv
                        && (strata::program::batch_window_planner::qsa_append_groups_allowed(te - tb, QsaIndexerAppendGroups::kMax, strata::program::batch_window_planner::planner_enabled()) ||
                            strata::core::r9700_q4_active() || strata::core::kqp_parallel_active() || strata::core::kqp_amd_batch())) {
                        // Validate distinct slots & non-aliasing buffers across all runs in [tb, te), then launch in chunks of kMax (16).
                        int run_first[strata::kernels::kWindowMaxT];
                        int run_ntok[strata::kernels::kWindowMaxT];
                        int n_runs = 0;
                        bool ok = true;
                        for (int t = tb; t < te && ok;) {
                            const int first = t;
                            while (t < te && brow_[t] == brow_[first]) ++t;
                            if (n_runs >= strata::kernels::kWindowMaxT) { ok = false; break; }
                            const auto& sx = slot_ss(first).qsa_states[qi];
                            for (int j = 0; j < n_runs; ++j) {
                                if (brow_[run_first[j]] == brow_[first]) { ok = false; break; }
                                const auto& prev = slot_ss(run_first[j]).qsa_states[qi];
                                if (prev.idx_tail == sx.idx_tail || prev.idx_dead == sx.idx_dead ||
                                    (!sx.idx_pooled_shared && prev.idx_pooled == sx.idx_pooled) ||
                                    (sx.idx_pooled_shared && prev.page_table == sx.page_table) || prev.idx_block_pos == sx.idx_block_pos) {
                                    ok = false; break;
                                }
                            }
                            if (!ok) break;
                            run_first[n_runs] = first;
                            run_ntok[n_runs] = t - first;
                            ++n_runs;
                        }
                        if (ok && n_runs > 0) {
                            for (int r0 = 0; r0 < n_runs; r0 += QsaIndexerAppendGroups::kMax) {
                                QsaIndexerAppendGroups groups{};
                                const int r1 = std::min(n_runs, r0 + QsaIndexerAppendGroups::kMax);
                                for (int r = r0; r < r1; ++r) {
                                    const auto& sx = slot_ss(run_first[r]).qsa_states[qi];
                                    auto& gg = groups.group[groups.ng++];
                                    gg.buffers = make_idx_bufs(sx);
                                    gg.max_cells = sx.max_cells;
                                    gg.first = run_first[r] - tb;
                                    gg.ntok = run_ntok[r];
                                }
                                native_qsa_indexer_append_groups(idx_raw + tb * ID, step_ + tb * kStepCount + kStepPos,
                                    kStepCount, (const float*) wikn->data, EPS, groups, s, rope_scaling(), ns);
                            }
                            return;
                        }
                    }
                    if (dec_batch && !g_no_batch_kv && !batch_rec_) {
                        const QsaIndexerBuffers ib = make_idx_bufs(st);
                        native_qsa_indexer_append_steps(idx_raw + tb * ID, step_ + tb * kStepCount + kStepPos, kStepCount,
                                                        n, 0, (const float*) wikn->data, EPS, ib, s, st.max_cells,
                                                        rope_scaling(), ns);
                    } else {
                        for (int t = tb; t < te;) {
                            const int first = t;
                            t = run_end(first, te, slot_runs && !g_no_batch_kv);
                            const QsaState& sx = slot_ss(first).qsa_states[qi];
                            const QsaIndexerBuffers ib = make_idx_bufs(sx);
                            if (t - first > 1)   // a slot's rows: one launch (slot_runs)
                                native_qsa_indexer_append_steps(idx_raw + first * ID, step_ + first * kStepCount + kStepPos,
                                                                kStepCount, t - first, 0, (const float*) wikn->data, EPS,
                                                                ib, s, sx.max_cells, rope_scaling(), ns);
                            else
                                native_qsa_indexer_append(idx_raw + first * ID, step_ + first * kStepCount + kStepPos, 0,
                                                          (const float*) wikn->data, EPS, ib, s, sx.max_cells,
                                                          rope_scaling(), ns);
                        }
                    }
                };
                auto idx_query = [&](strata::rt::Stream ns) {
                    if (qb) {
                        bf16_gemv_fp32_mmvf_multi(mixed_ + tb * N, N, (const uint16_t*) wiq->data, qidx_ + tb * IQ * ID, IQ * ID,
                                                  N, IQ * ID, n, ns);
                        norm_rope_s(qidx_ + tb * IQ * ID, wiqn, (int) (n * IQ), (int) ID, pos_i + tb * IQ, ns);
                    } else
                        for (int t = tb; t < te; ++t) {
                            float* qx = qidx_ + t * IQ * ID;
                            bf16_gemv_fp32_mmvf(mixed_ + t * N, (const uint16_t*) wiq->data, qx, (int) N, (int) (IQ * ID), ns);
                            norm_rope_s(qx, wiqn, (int) IQ, (int) ID, pos_ + t * NH, ns);
                        }
                };
                // Precompute batch QSA slot groups & mode flags so selection, resolve, and attention can be batched
                // across distinct slots (even with kv_mode==1 streamed KV).
                bool any_streamed_slot = false;
                if (batch_rec_ && te > tb) {
                    for (int t = tb; t < te; ++t) {
                        if (slot_ss(t).qsa_states[qi].kv_mode == 1) { any_streamed_slot = true; break; }
                    }
                }
                static const bool stream_opt_explicit_off = [] {
                    const char* e = std::getenv("STRATA_BATCH_QSA_STREAM_OPT");
                    return e != nullptr && e[0] == '0' && e[1] == '\0';
                }();
                bool stream_opt_ok = batch_rec_ && te > tb &&
                    (strata::program::batch_window_planner::qsa_stream_opt_wanted(
                        batch_qsa_stream_opt_on(), te - tb, strata::kernels::kAttnRowsMax,
                        strata::program::batch_window_planner::planner_enabled()) ||
                     (any_streamed_slot && !stream_opt_explicit_off));
                strata::kernels::QsaScoreGroups sg{};
                strata::kernels::QsaScorePageTables spt{};
                bool sg_any_paged = false;
                strata::kernels::KvResolveGroups rg{};
                if (stream_opt_ok) {
                    const int64_t max_pages_per_q = (cap_ + s.page_size - 1) / s.page_size + 1;
                    for (int t = tb; t < te && stream_opt_ok;) {
                        const int first = t;
                        while (t < te && brow_[t] == brow_[first]) ++t;
                        const int ntok = t - first;
                        const QsaState& sx = slot_ss(first).qsa_states[qi];
                        if (sg.ng >= strata::kernels::kScoreMaxGroups || ntok > 8 || !sx.idx_pooled || !sx.idx_dead) {
                            stream_opt_ok = false;
                            break;
                        }
                        for (int prev = 0; prev < sg.ng; ++prev) {
                            if (sg.dead[prev] == sx.idx_dead ||
                                (!sx.idx_pooled_shared && sg.pooled[prev] == sx.idx_pooled) ||
                                (sx.idx_pooled_shared && spt.pt[prev] == sx.page_table)) { stream_opt_ok = false; break; }
                        }
                        if (!stream_opt_ok) break;
                        sg.pooled[sg.ng] = sx.idx_pooled;
                        sg.dead[sg.ng] = sx.idx_dead;
                        sg.first[sg.ng] = first - tb;
                        sg.ntok[sg.ng] = ntok;
                        spt.pt[sg.ng] = sx.idx_pooled_shared ? sx.page_table : nullptr;
                        if (sx.idx_pooled_shared) sg_any_paged = true;
                        ++sg.ng;
                        if (sx.kv_mode == 1) {
                            // Never split one slot across two concurrent resolve groups; if ntok*max_pages_per_q
                            // exceeds this slot's resident capacity (or n_slots < 1024), fall back to the default loop.
                            const int64_t min_slots = std::max<int64_t>((int64_t) ntok * max_pages_per_q, 1024);
                            if (rg.ng >= strata::kernels::kKvResolveMaxBatchGroups ||
                                sx.n_slots < min_slots || !sx.map.page_table || !sx.map.ctl) {
                                stream_opt_ok = false;
                                break;
                            }
                            for (int prev = 0; prev < rg.ng; ++prev) {
                                if (rg.map[prev].page_table == sx.map.page_table || rg.map[prev].ctl == sx.map.ctl) {
                                    stream_opt_ok = false;
                                    break;
                                }
                            }
                            if (!stream_opt_ok) break;
                            rg.map[rg.ng] = sx.map;
                            rg.slots[rg.ng] = qsa_attn_pools(sx);
                            rg.host[rg.ng] = sx.host;
                            rg.fmt[rg.ng] = qsa_kv_format(sx);
                            rg.first[rg.ng] = first - tb;
                            rg.ntok[rg.ng] = ntok;
                            ++rg.ng;
                        }
                    }
                }
                bool streamed = false;   // a streamed KV cache keeps the per-row resolve-then-attend order
                if (batch_rec_ && g_qsa_slots && !stream_opt_ok)
                    for (int t = tb; t < te; ++t) streamed = streamed || slot_ss(t).qsa_states[qi].kv_mode == 1;
                // STRATA_BATCH_ATTN_ROWS=1: the window's rows in ONE launch per step - scores with each row's
                // own indexer keys, the top-k over all rows (row-independent), attention with each row's own pools -
                // instead of 3-4 one-row launches per row; the same per-row arithmetic.  Not with KV streaming
                // (qsa_kv_resolve has work per slot then).
                static const bool split_attn_env = [] { const char* ev = std::getenv("STRATA_QSA_SPLIT_ATTN"); return ev != nullptr && std::atoi(ev) != 0; }();
                const bool prefer_slot_split = batch_rec_ && slot_runs && split_attn_env && !stream_opt_ok;
                bool rows_ok = batch_rec_ && !stream_opt_ok && !prefer_slot_split && g_batch_attn_rows &&
                               te - tb <= (nv8211_batch_wide() ? (strata::core::kqp_parallel_or_amd_batch() ? strata::kernels::kVerifyMaxT : strata::kernels::kAttnRowsMax)   // the full window is the KQP switches'; off: 16 rows as in 0.2.33
                                                         : std::min(8, strata::kernels::kAttnRowsMax));
                for (int t = tb; rows_ok && t < te; ++t) rows_ok = slot_ss(t).qsa_states[qi].kv_mode != 1;
                auto idx_select = [&](strata::rt::Stream ns) {
                    if (batch_rec_) {
                        const int n_rows = te - tb;
                        if (stream_opt_ok) {
                            const bool ok_sg = sg_any_paged
                                ? strata::kernels::qsa_block_scores_slot_groups_paged(selector_op_,
                                      sg, spt, qidx_ + tb * IQ * ID, step_ + tb * kStepCount, max_blocks_, s,
                                      scores_ + (size_t) tb * max_blocks_, ns)
                                : strata::kernels::qsa_block_scores_slot_groups(selector_op_,
                                      sg, qidx_ + tb * IQ * ID, step_ + tb * kStepCount, max_blocks_, s,
                                      scores_ + (size_t) tb * max_blocks_, ns);
                            if (!ok_sg) {
                                for (int g0 = 0; g0 < sg.ng; ++g0) {
                                    const int r0 = tb + sg.first[g0];
                                    if (spt.pt[g0] != nullptr)
                                        qsa_block_scores_paged(selector_op_, sg.pooled[g0], sg.dead[g0], spt.pt[g0], qidx_ + r0 * IQ * ID,
                                                               step_ + r0 * kStepCount, sg.ntok[g0], max_blocks_, s,
                                                               scores_ + (size_t) r0 * max_blocks_, ns);
                                    else
                                        qsa_block_scores(selector_op_, sg.pooled[g0], sg.dead[g0], qidx_ + r0 * IQ * ID,
                                                         step_ + r0 * kStepCount, sg.ntok[g0], max_blocks_, s,
                                                         scores_ + (size_t) r0 * max_blocks_, ns);
                                }
                            }
                            qsa_block_topk(selector_op_, scores_ + (size_t) tb * max_blocks_, step_ + tb * kStepCount, n_rows,
                                           max_blocks_, cap_, s, sel_ + (size_t) tb * cap_, ns);
                            return;
                        }
                        if (rows_ok) {
                            bool rows_paged = false;
                            for (int t = tb; t < te && !rows_paged; ++t)
                                rows_paged = slot_ss(t).qsa_states[qi].idx_pooled_shared;
                            if (rows_paged) {
                                strata::kernels::qsa_block_scores_window_paged(tb, te, [&](int t) {
                                    const QsaState& sx = slot_ss(t).qsa_states[qi];
                                    return strata::kernels::QsaScoreKeysPaged{
                                        sx.idx_pooled, sx.idx_dead, sx.idx_pooled_shared ? sx.page_table : nullptr};
                                }, qidx_, step_, max_blocks_, s, scores_, ns);
                            } else {
                                strata::kernels::qsa_block_scores_window(tb, te, [&](int t) {
                                    const QsaState& sx = slot_ss(t).qsa_states[qi];
                                    return strata::kernels::QsaScoreKeys{sx.idx_pooled, sx.idx_dead};
                                }, qidx_, step_, max_blocks_, s, scores_, ns);
                            }
                            qsa_block_topk(selector_op_, scores_ + (size_t) tb * max_blocks_, step_ + tb * kStepCount, n_rows,
                                           max_blocks_, cap_, s, sel_ + (size_t) tb * cap_, ns);
                            return;
                        }
                        if (g_qsa_slots && !streamed) {
                            const int chunk_m = strata::core::kqp_parallel_active() ? kQsaAttnMaxSlots : 8;
                            for (int t0 = tb; t0 < te; t0 += chunk_m) {
                                const int m = std::min(te - t0, chunk_m);
                                const float* pooled[kQsaAttnMaxSlots];
                                const float* dead[kQsaAttnMaxSlots];
                                const int32_t* pts[kQsaAttnMaxSlots];
                                bool any_paged = false;
                                for (int i = 0; i < m; ++i) {
                                    const QsaState& sx = slot_ss(t0 + i).qsa_states[qi];
                                    pooled[i] = sx.idx_pooled;
                                    dead[i] = sx.idx_dead;
                                    pts[i] = sx.idx_pooled_shared ? sx.page_table : nullptr;
                                    if (sx.idx_pooled_shared) any_paged = true;
                                }
                                const bool ok_slots = any_paged
                                    ? qsa_block_scores_slots_paged(pooled, dead, pts, qidx_ + t0 * IQ * ID,
                                                                   step_ + t0 * kStepCount, m, max_blocks_, s,
                                                                   scores_ + (size_t) t0 * max_blocks_, ns)
                                    : qsa_block_scores_slots(pooled, dead, qidx_ + t0 * IQ * ID, step_ + t0 * kStepCount,
                                                             m, max_blocks_, s, scores_ + (size_t) t0 * max_blocks_, ns);
                                if (!ok_slots)
                                    for (int t = t0; t < t0 + m; ++t) {
                                        if (pts[t - t0] != nullptr)
                                            qsa_block_scores_paged(selector_op_, pooled[t - t0], dead[t - t0], pts[t - t0],
                                                                   qidx_ + t * IQ * ID, step_ + t * kStepCount, 1,
                                                                   max_blocks_, s, scores_ + (size_t) t * max_blocks_, ns);
                                        else
                                            qsa_block_scores(selector_op_, pooled[t - t0], dead[t - t0], qidx_ + t * IQ * ID,
                                                             step_ + t * kStepCount, 1, max_blocks_, s,
                                                             scores_ + (size_t) t * max_blocks_, ns);
                                    }
                                if (!strata::core::kqp_parallel_active())
                                    qsa_block_topk(selector_op_, scores_ + (size_t) t0 * max_blocks_, step_ + t0 * kStepCount, m,
                                                   max_blocks_, cap_, s, sel_ + (size_t) t0 * cap_, ns);
                            }
                            if (strata::core::kqp_parallel_active())
                                qsa_block_topk(selector_op_, scores_ + (size_t) tb * max_blocks_, step_ + tb * kStepCount, n_rows,
                                               max_blocks_, cap_, s, sel_ + (size_t) tb * cap_, ns);
                            return;
                        }
                        for (int t = tb; t < te;) {
                            const int first = t;
                            t = run_end(first, te, slot_runs);
                            const int m = t - first;
                            const QsaState& sx = slot_ss(first).qsa_states[qi];
                            if (sx.idx_pooled_shared)
                                qsa_block_scores_paged(selector_op_, sx.idx_pooled, sx.idx_dead, sx.page_table, qidx_ + first * IQ * ID,
                                                       step_ + first * kStepCount, m, max_blocks_, s,
                                                       scores_ + (size_t) first * max_blocks_, ns);
                            else
                                qsa_block_scores(selector_op_, sx.idx_pooled, sx.idx_dead, qidx_ + first * IQ * ID,
                                                 step_ + first * kStepCount, m, max_blocks_, s,
                                                 scores_ + (size_t) first * max_blocks_, ns);
                            qsa_block_topk(selector_op_, scores_ + (size_t) first * max_blocks_, step_ + first * kStepCount, m,
                                           max_blocks_, cap_, s, sel_ + (size_t) first * cap_, ns);
                        }
                        return;
                    }
                    if (tree_rec_ && (strata::core::r9700_q4_tree_exact() || strata::core::kqp_draft_exact())) {
                        // Exact per-node intra-window QSA block scoring & remapping along each node's ancestor path:
                        // fixes pos0 > 2048 divergence where newly completed 4-token blocks inside the tree window
                        // were previously unscored. Leaves st.idx_tail and st.idx_pooled untouched.
                        int32_t* const st_sel = step_tree_attn_ + tb * kStepCount;
                        qsa_tree_fill_sel_steps(step_ + tb * kStepCount, st_sel, d_tree_anc_, n, s, ns);
                        if (sel_long_) {
                            qsa_block_scores_long(st.idx_pooled, st.idx_dead, qidx_ + tb * IQ * ID, st_sel, n,
                                                  max_blocks_, s, scores_ + (size_t) tb * max_blocks_, ns, -1);
                        } else {
                            qsa_block_scores(selector_op_, st.idx_pooled, st.idx_dead, qidx_ + tb * IQ * ID, st_sel, n,
                                             max_blocks_, s, scores_ + (size_t) tb * max_blocks_, ns);
                        }
                        native_qsa_tree_intra_block_scores(st.idx_tail, idx_raw + tb * ID, (const float*) wikn->data,
                                                           EPS, qidx_ + tb * IQ * ID, step_ + tb * kStepCount, st_sel,
                                                           d_tree_anc_, n, max_blocks_, s, rope_scaling(),
                                                           scores_ + (size_t) tb * max_blocks_, ns);
                        if (sel_long_) {
                            qsa_block_topk_long(scores_ + (size_t) tb * max_blocks_, st_sel, n, max_blocks_,
                                                cap_, s, sel_ + (size_t) tb * cap_, ns, -1, topk_scratch_);
                        } else {
                            qsa_block_topk(selector_op_, scores_ + (size_t) tb * max_blocks_, st_sel, n, max_blocks_, cap_, s,
                                           sel_ + (size_t) tb * cap_, ns);
                        }
                        qsa_tree_remap_sel_ids(sel_ + (size_t) tb * cap_, step_ + tb * kStepCount, st_sel,
                                               d_tree_anc_, n, cap_, ns);
                        return;
                    }
                    if (sel_long_ && !split_topk_at_) {   // STRATA_SELECT_LONG: the long-context window graphs (the same ids)
                        if (st.idx_pooled_shared)
                            qsa_block_scores_paged(selector_op_, st.idx_pooled, st.idx_dead, st.page_table, qidx_ + tb * IQ * ID,
                                                   step_ + tb * kStepCount, n, max_blocks_, s,
                                                   scores_ + (size_t) tb * max_blocks_, ns);
                        else
                            qsa_block_scores_long(st.idx_pooled, st.idx_dead, qidx_ + tb * IQ * ID, step_ + tb * kStepCount, n,
                                                  max_blocks_, s, scores_ + (size_t) tb * max_blocks_, ns, -1);
                        qsa_block_topk_long(scores_ + (size_t) tb * max_blocks_, step_ + tb * kStepCount, n, max_blocks_,
                                            cap_, s, sel_ + (size_t) tb * cap_, ns, -1, topk_scratch_);
                        if (tree_rec_)
                            qsa_tree_append_ancestors(sel_ + (size_t) tb * cap_, step_ + tb * kStepCount,
                                                      step_tree_attn_ + tb * kStepCount, d_tree_anc_, n, cap_, ns);
                        return;
                    }
                    if (st.idx_pooled_shared)
                        qsa_block_scores_paged(selector_op_, st.idx_pooled, st.idx_dead, st.page_table, qidx_ + tb * IQ * ID,
                                               step_ + tb * kStepCount, n, max_blocks_, s,
                                               scores_ + (size_t) tb * max_blocks_, ns);
                    else
                        qsa_block_scores(selector_op_, st.idx_pooled, st.idx_dead, qidx_ + tb * IQ * ID, step_ + tb * kStepCount, n, max_blocks_,
                                         s, scores_ + (size_t) tb * max_blocks_, ns);
                    {
                        qsa_block_topk(selector_op_, scores_ + (size_t) tb * max_blocks_, step_ + tb * kStepCount, n, max_blocks_, cap_, s,
                                       sel_ + (size_t) tb * cap_, ns);
                    }
                    if (tree_rec_)
                        qsa_tree_append_ancestors(sel_ + (size_t) tb * cap_, step_ + tb * kStepCount,
                                                  step_tree_attn_ + tb * kStepCount, d_tree_anc_, n, cap_, ns);
                };
                // the attention's queries: the projection (mm on cs, which may read F4's interleaved copy; on a branch
                // F4's kernel too, its copy written on cs before the fork - bitwise the same), the q/gate
                // split with norm and RoPE, the rotation
                const bool q_il = side_proj && g_mmvq_il() &&
                                  strata::kernels::native_mmvq_il_supported(wq->native_type, n, (int) (NH * 2 * HD));
                auto q_chain = [&](strata::rt::Stream ns) -> bool {
                    if (!qsa_qkv_fused) {
                        if (ns == cs) mm(wq, qfull_ + tb * NH * 2 * HD, (int) N, (int) (NH * 2 * HD));
                        else if (q_il) strata::kernels::native_mmvq_il(wq->native_type, wq->native_data, xq_, xil_,
                                                                       qfull_ + tb * NH * 2 * HD, (int) N, (int) (NH * 2 * HD), n, ns);
                        else native_mmvq(wq->native_type, wq->native_data, xq_, qfull_ + tb * NH * 2 * HD, (int) N,
                                         (int) (NH * 2 * HD), n, ns);
                    }
                    if (has_qsa_l)
                        loop_lora_add(xm, (int) N, qfull_ + (size_t) tb * NH * 2 * HD, (int) (NH * 2 * HD), pass, l,
                                      LoopTarget::kQsaQ, n, ns);
                    if (qb) {
                        if (fuse_nr) {   // the q/gate split reads q straight out of the q|gate rows (stride 2 * HD)
                            native_qsa_rms_norm_rope(qfull_ + tb * NH * 2 * HD, (int) (2 * HD), (const float*) wqn->data,
                                                     qcur_ + tb * NH * HD, (int) (n * NH), (int) HD, (int) s.n_rot, EPS,
                                                     rope_scaling(), pos_ + tb * NH, ns);
                        } else {
                            copy_rows_strided(qcur_ + tb * NH * HD, qfull_ + tb * NH * 2 * HD, (int64_t) n * NH, HD, 2 * HD, ns);
                            norm_rope_s(qcur_ + tb * NH * HD, wqn, (int) (n * NH), (int) HD, pos_ + tb * NH, ns);
                        }
                        if (st.kv_rot) fwht256_inplace_cuda(qcur_ + tb * NH * HD, (int64_t) n * NH, ns);   // <Hq, Hk> = <q, k>
                    } else {
                        for (int t = tb; t < te; ++t) {
                            float* qc = qcur_ + t * NH * HD;
                            if (fuse_nr) {
                                native_qsa_rms_norm_rope(qfull_ + t * NH * 2 * HD, (int) (2 * HD), (const float*) wqn->data, qc,
                                                         (int) NH, (int) HD, (int) s.n_rot, EPS, rope_scaling(), pos_ + t * NH, ns);
                            } else {
                                if (strata::rt::memcpy2d_async(qc, (size_t) HD * 4, qfull_ + t * NH * 2 * HD, (size_t) HD * 2 * 4,
                                                      (size_t) HD * 4, (size_t) NH, strata::rt::CopyDeviceToDevice, ns) != strata::rt::Ok) {
                                    err = "verify: the q/gate split failed";
                                    return false;
                                }
                                norm_rope_s(qc, wqn, (int) NH, (int) HD, pos_ + t * NH, ns);
                            }
                            if (st.kv_rot) fwht256_inplace_cuda(qc, NH, ns);   // <Hq, Hk> = <q, k>
                        }
                    }
                    return true;
                };
                if (sidem) {
                    if (!branch(mfork_, cs, side_, "fork")) return false;
                    idx_key(side_);
                    idx_snap(side_);
                    idx_append(side_);
                    idx_query(side_);
                    idx_select(side_);
                    note_prio_tail(side_, 1);
                    if (strata::rt::event_record(mjoin_, side_) != strata::rt::Ok) { err = "verify: the indexer's branch could not join"; return false; }
                }
                if (!qbr) try_fuse_qsa_qkv();
                if (side_proj) {   // the queries beside the keys and values (fork b063c13)
                    if (!qsa_qkv_fused && q_il && !il_ready && n >= 2) {   // the copy before the fork (mm(wk) / mm(wv) on cs reuse it)
                        strata::kernels::native_q8_1_interleave(xq_, xil_, (int) N, n, cs);
                        il_ready = true;
                    }
                    if (!branch(pfork_, cs, side2_, "fork") || !q_chain(side2_)) return false;
                    if (strata::rt::event_record(pjoin_, side2_) != strata::rt::Ok) { err = "verify: the queries' branch could not join"; return false; }
                }
                bool qsa_idx_fused = false;
                if (!sidem && !qsa_idx_fused) idx_key(cs);
                stamp(l, 7, grp);
                if (!qsa_qkv_fused) {
                    mm(wk, kcur_ + tb * NKV * HD, (int) N, (int) (NKV * HD));
                    mm(wv, vcur_ + tb * NKV * HD, (int) N, (int) (NKV * HD));
                }
                if (has_qsa_l) {
                    loop_lora_add(xm, (int) N, kcur_ + (size_t) tb * NKV * HD, (int) (NKV * HD), pass, l,
                                  LoopTarget::kQsaK, n, cs);
                    loop_lora_add(xm, (int) N, vcur_ + (size_t) tb * NKV * HD, (int) (NKV * HD), pass, l,
                                  LoopTarget::kQsaV, n, cs);
                }
                if (qb) norm_rope(kcur_ + tb * NKV * HD, wkn, (int) (n * NKV), (int) HD, pos_k + tb * NKV);
                else for (int t = tb; t < te; ++t) norm_rope(kcur_ + t * NKV * HD, wkn, (int) NKV, (int) HD, pos_ + t * NH);
                if (st.kv_rot) {   // K and V rotated before they are stored (kv_q4.hpp)
                    fwht256_inplace_cuda(kcur_ + tb * NKV * HD, (int64_t) n * NKV, cs);
                    fwht256_inplace_cuda(vcur_ + tb * NKV * HD, (int64_t) n * NKV, cs);
                } else if (st.kv_hybrid) {   // K8V4: only V is rotated
                    fwht256_inplace_cuda(vcur_ + tb * NKV * HD, (int64_t) n * NKV, cs);
                }
                stamp(l, 8, grp);
                if (!sidem) idx_snap(cs);
                // Batch slot runs with distinct Q8 pools share one append launch; unsupported layouts keep the old path.
                bool appended_q8_groups = false;
                if (batch_rec_ && !g_no_batch_kv
                    && (strata::program::batch_window_planner::qsa_append_groups_allowed(te - tb, kKvAppendMaxGroups, strata::program::batch_window_planner::planner_enabled()) ||
                        strata::core::r9700_q4_active() || strata::core::kqp_parallel_active() || strata::core::kqp_amd_batch())) {
                    int run_first[strata::kernels::kWindowMaxT];
                    int run_ntok[strata::kernels::kWindowMaxT];
                    int n_runs = 0;
                    bool ok = true;
                    for (int t = tb; t < te && ok;) {
                        const int first = t;
                        while (t < te && brow_[t] == brow_[first]) ++t;
                        if (n_runs >= strata::kernels::kWindowMaxT) { ok = false; break; }
                        const auto& sx = slot_ss(first).qsa_states[qi];
                        if (!sx.kv_int8 || sx.kv_q4 || sx.kv_hybrid) { ok = false; break; }
                        const bool shared_pool = sx.shared_kv != nullptr && !sx.host.present();
                        for (int j = 0; j < n_runs; ++j) {
                            if (brow_[run_first[j]] == brow_[first]) { ok = false; break; }
                            const auto& prev = slot_ss(run_first[j]).qsa_states[qi];
                            if (prev.page_table == sx.page_table ||
                                (!shared_pool && (prev.k_q == sx.k_q ||
                                 prev.v_q == sx.v_q || prev.k_scale == sx.k_scale ||
                                 prev.v_scale == sx.v_scale)) ||
                                (sx.host.k_q && prev.host.k_q == sx.host.k_q) ||
                                (sx.host.v_q && prev.host.v_q == sx.host.v_q) ||
                                (sx.host.k_scale && prev.host.k_scale == sx.host.k_scale) ||
                                (sx.host.v_scale && prev.host.v_scale == sx.host.v_scale)) { ok = false; break; }
                        }
                        if (!ok) break;
                        run_first[n_runs] = first;
                        run_ntok[n_runs] = t - first;
                        ++n_runs;
                    }
                    if (ok && n_runs > 0) {
                        for (int r0 = 0; r0 < n_runs; r0 += kKvAppendMaxGroups) {
                            KvAppendQ8Groups groups{};
                            const int r1 = std::min(n_runs, r0 + kKvAppendMaxGroups);
                            const int c_tb = run_first[r0];
                            const int c_te = run_first[r1 - 1] + run_ntok[r1 - 1];
                            for (int r = r0; r < r1; ++r) {
                                const auto& sx = slot_ss(run_first[r]).qsa_states[qi];
                                auto& gg = groups.group[groups.ng++];
                                gg.k_q = sx.k_q; gg.v_q = sx.v_q; gg.k_scale = sx.k_scale; gg.v_scale = sx.v_scale;
                                gg.page_table = sx.page_table; gg.host = sx.host;
                                gg.first = run_first[r] - c_tb; gg.ntok = run_ntok[r];
                            }
                            kv_append_q8_groups(groups, step_ + c_tb * kStepCount, kStepCount, kcur_ + c_tb * NKV * HD,
                                                vcur_ + c_tb * NKV * HD, (int) (NKV * HD), c_te - c_tb, s, cs);
                        }
                        appended_q8_groups = true;
                    }
                }
                if (appended_q8_groups) {
                    // Already appended all slot runs in one launch.
                } else if (dec_batch && !g_no_batch_kv && !batch_rec_) {
                    const int32_t* step_b = step_ + tb * kStepCount;
                    const float* kc_b = kcur_ + tb * NKV * HD;
                    const float* vc_b = vcur_ + tb * NKV * HD;
                    if (st.kv_hybrid) {   // K8V4: the unused half's lanes folded onto the used pool (layer.cpp)
                        // #1188: a streamed state's host copy gets the window's cells too, as the per-token path below
                        // writes them - without it a block that was not resident when its cells were appended came
                        // back from the host copy without them, and free generation degenerated into repetition
                        const KvHostPools hk = kv_hybrid_k_half(st.host), hv = kv_hybrid_v_half(st.host);
                        const bool mirror = st.host.present();
                        kv_append_q8_steps(st.k_q, st.k_q, st.k_scale, st.k_scale, st.page_table, step_b, kStepCount,
                                           kc_b, kc_b, (int) (NKV * HD), n, s, cs, mirror ? &hk : nullptr);
                        kv_append_q4_steps(st.v_q4, st.v_q4, st.page_table, step_b, kStepCount, n, vc_b, vc_b, s, cs,
                                           mirror ? &hv : nullptr);
                    } else if (st.kv_q4)
                        kv_append_q4_steps(st.k_q4, st.v_q4, st.page_table, step_b, kStepCount, n, kc_b, vc_b, s, cs,
                                           &st.host);
                    else if (st.kv_int8)
                        kv_append_q8_steps(st.k_q, st.v_q, st.k_scale, st.v_scale, st.page_table, step_b, kStepCount,
                                           kc_b, vc_b, (int) (NKV * HD), n, s, cs, &st.host);
                    else
                        kv_append_steps(st.k_pool, st.v_pool, st.page_table, step_b, kStepCount, kc_b, vc_b,
                                        (int) (NKV * HD), n, s, cs, &st.host, st.storage);
                } else
                for (int t = tb; t < te;) {
                    const int first = t;
                    const QsaState& st = slot_ss(first).qsa_states[qi];   // the row's own K/V (ss's outside a batch)
                    // a slot's rows in one launch per pool (slot_runs)
                    t = run_end(first, te, slot_runs && !g_no_batch_kv);
                    const int m = t - first;
                    const int32_t* step_t = step_ + first * kStepCount;
                    const float* kc = kcur_ + first * NKV * HD;
                    const float* vc = vcur_ + first * NKV * HD;
                    if (st.kv_hybrid) {   // K8V4: the unused half's lanes folded onto the used pool (layer.cpp)
                        const KvHostPools hk = kv_hybrid_k_half(st.host), hv = kv_hybrid_v_half(st.host);
                        const bool mirror = st.host.present();   // streamed: the host copy too
                        if (m > 1) {
                            kv_append_q8_steps(st.k_q, st.k_q, st.k_scale, st.k_scale, st.page_table, step_t, kStepCount,
                                               kc, kc, (int) (NKV * HD), m, s, cs, mirror ? &hk : nullptr);
                            kv_append_q4_steps(st.v_q4, st.v_q4, st.page_table, step_t, kStepCount, m, vc, vc, s, cs,
                                               mirror ? &hv : nullptr);
                        } else {
                            kv_append_q8_step(st.k_q, st.k_q, st.k_scale, st.k_scale, st.page_table, step_t, kc, kc, s, cs,
                                              mirror ? &hk : nullptr);
                            kv_append_q4_step(st.v_q4, st.v_q4, st.page_table, step_t, vc, vc, s, cs,
                                              mirror ? &hv : nullptr);
                        }
                    } else if (st.kv_q4) {
                        if (m > 1) kv_append_q4_steps(st.k_q4, st.v_q4, st.page_table, step_t, kStepCount, m, kc, vc, s, cs, &st.host);
                        else kv_append_q4_step(st.k_q4, st.v_q4, st.page_table, step_t, kc, vc, s, cs, &st.host);
                    } else if (st.kv_int8) {
                        if (m > 1)
                            kv_append_q8_steps(st.k_q, st.v_q, st.k_scale, st.v_scale, st.page_table, step_t, kStepCount, kc,
                                               vc, (int) (NKV * HD), m, s, cs, &st.host);
                        else kv_append_q8_step(st.k_q, st.v_q, st.k_scale, st.v_scale, st.page_table, step_t, kc, vc, s, cs, &st.host);
                    } else {
                        if (m > 1)
                            kv_append_steps(st.k_pool, st.v_pool, st.page_table, step_t, kStepCount, kc, vc,
                                            (int) (NKV * HD), m, s, cs, &st.host, st.storage);
                        else
                            kv_append_step(st.k_pool, st.v_pool, st.page_table, step_t, kc, vc, s, cs, &st.host, st.storage);
                    }
                }
                if (!sidem) idx_append(cs);
                stamp(l, 9, grp);
                if (qbr) {
                    join(1);   // the indexer query, for the block scores
                } else {
                    if (!side_proj) {
                        if (qsa_qkv_fused) {
                            if (has_qsa_l)
                                loop_lora_add(xm, (int) N, qfull_ + (size_t) tb * NH * 2 * HD, (int) (NH * 2 * HD), pass, l,
                                              LoopTarget::kQsaQ, n, cs);
                            if (fuse_nr) {
                                native_qsa_rms_norm_rope(qfull_ + tb * NH * 2 * HD, (int) (2 * HD), (const float*) wqn->data,
                                                         qcur_ + tb * NH * HD, (int) (n * NH), (int) HD, (int) s.n_rot, EPS,
                                                         rope_scaling(), pos_ + tb * NH, cs);
                            } else {
                                copy_rows_strided(qcur_ + tb * NH * HD, qfull_ + tb * NH * 2 * HD, (int64_t) n * NH, HD, 2 * HD, cs);
                                norm_rope_s(qcur_ + tb * NH * HD, wqn, (int) (n * NH), (int) HD, pos_ + tb * NH, cs);
                            }
                            if (st.kv_rot) fwht256_inplace_cuda(qcur_ + tb * NH * HD, (int64_t) n * NH, cs);
                        } else if (!q_chain(cs)) {
                            return false;
                        }
                    }
                    if (!sidem) {
                        if (qsa_idx_fused) norm_rope_s(qidx_ + tb * IQ * ID, wiqn, (int) (n * IQ), (int) ID, pos_i + tb * IQ, cs);
                        else idx_query(cs);
                    }
                }
                stamp(l, 10, grp);
                bool qsa_gated_q8_done = false;
                bool qsa_fused_gq = false;
                if (stream_opt_ok) {
                    if (!sidem) idx_select(cs);
                    else if (strata::rt::stream_wait_event(cs, mjoin_, 0) != strata::rt::Ok) {
                        err = "verify: the indexer's branch could not join";
                        return false;
                    }
                    stamp(l, 11, grp);
                    if (rg.ng > 0)
                        strata::kernels::kv_stream_resolve_groups(rg, sel_ + (size_t) tb * cap_,
                                                                  step_ + tb * kStepCount, cap_, s, cs);
                    stamp(l, 12, grp);
                    if (side_proj && strata::rt::stream_wait_event(cs, pjoin_, 0) != strata::rt::Ok) {
                        err = "verify: the queries' branch could not join";
                        return false;
                    }
                    for (int t0 = tb; t0 < te; t0 += kQsaAttnMaxSlots) {
                        const int m = std::min(te - t0, kQsaAttnMaxSlots);
                        QsaAttnSlotPools px;
                        for (int i = 0; i < m; ++i) px.p[i] = qsa_attn_pools(slot_ss(t0 + i).qsa_states[qi]);
                        if (!qsa_decode_attn_slots(qcur_ + t0 * NH * HD, px, sel_ + (size_t) t0 * cap_,
                                                   step_ + t0 * kStepCount, cap_, s,
                                                   attn_scratch_ + (size_t) t0 * attn_scratch_floats_,
                                                   attn_ + t0 * NH * HD, m, cs))
                            for (int t = t0; t < t0 + m; ++t)
                                qsa_decode_attn_batch(qcur_ + t * NH * HD, px.p[t - t0], sel_ + (size_t) t * cap_,
                                                      step_ + t * kStepCount, cap_, s,
                                                      attn_scratch_ + (size_t) t * attn_scratch_floats_,
                                                      attn_ + t * NH * HD, 1, cs);
                    }
                } else
                if (rows_ok) {
                    if (!sidem) idx_select(cs);
                    else if (strata::rt::stream_wait_event(cs, mjoin_, 0) != strata::rt::Ok) {
                        err = "verify: the indexer's branch could not join";
                        return false;
                    }
                    stamp(l, 11, grp);
                    stamp(l, 12, grp);
                    if (side_proj && strata::rt::stream_wait_event(cs, pjoin_, 0) != strata::rt::Ok) {
                        err = "verify: the queries' branch could not join";
                        return false;
                    }
                    for (int t0 = tb; t0 < te; t0 += strata::kernels::kAttnRowsMax) {
                        const int n_rows = std::min(te - t0, strata::kernels::kAttnRowsMax);
                        strata::kernels::QsaAttnPoolsRows pr;
                        pr.n = n_rows;
                        for (int t = 0; t < n_rows; ++t) pr.p[t] = qsa_attn_pools(slot_ss(t0 + t).qsa_states[qi]);
                        qsa_decode_attn_batch_rows(qcur_ + t0 * NH * HD, pr, sel_ + (size_t) t0 * cap_, step_ + t0 * kStepCount,
                                                   cap_, s, attn_scratch_ + (size_t) t0 * attn_scratch_floats_,
                                                   attn_ + t0 * NH * HD, n_rows, cs);
                    }
                } else
                if (batch_rec_ && g_qsa_slots && !streamed && !prefer_slot_split) {
                    // the rows' block scores, top-k and attention, up to 8 rows per launch.  The rows only read
                    // their slots' keys and K/V here and write their own scores/sel/scratch/attn rows, so running
                    // each step for all rows before the next is the per-row loop's result
                    if (sidem) {
                        if (strata::rt::stream_wait_event(cs, mjoin_, 0) != strata::rt::Ok) {
                            err = "verify: the indexer's branch could not join";
                            return false;
                        }
                        stamp(l, 11, grp);
                        stamp(l, 12, grp);
                        if (side_proj && strata::rt::stream_wait_event(cs, pjoin_, 0) != strata::rt::Ok) {
                            err = "verify: the queries' branch could not join";
                            return false;
                        }
                        for (int t0 = tb; t0 < te; t0 += kQsaAttnMaxSlots) {
                            const int m = std::min(te - t0, kQsaAttnMaxSlots);
                            QsaAttnSlotPools px;
                            for (int i = 0; i < m; ++i) px.p[i] = qsa_attn_pools(slot_ss(t0 + i).qsa_states[qi]);
                            if (!qsa_decode_attn_slots(qcur_ + t0 * NH * HD, px, sel_ + (size_t) t0 * cap_,
                                                       step_ + t0 * kStepCount, cap_, s,
                                                       attn_scratch_ + (size_t) t0 * attn_scratch_floats_,
                                                       attn_ + t0 * NH * HD, m, cs))
                                for (int t = t0; t < t0 + m; ++t)
                                    qsa_decode_attn_batch(qcur_ + t * NH * HD, px.p[t - t0], sel_ + (size_t) t * cap_,
                                                          step_ + t * kStepCount, cap_, s,
                                                          attn_scratch_ + (size_t) t * attn_scratch_floats_,
                                                          attn_ + t * NH * HD, 1, cs);
                        }
                    } else {
                        if (side_proj && strata::rt::stream_wait_event(cs, pjoin_, 0) != strata::rt::Ok) {
                            err = "verify: the queries' branch could not join";
                            return false;
                        }
                        static const bool wide_attn_on = [] {
                            const char* v = std::getenv("STRATA_QSA_ATTN_BATCH64");
                            if (v != nullptr && v[0] != '\0') return v[0] == '1' && v[1] == '\0';
                            return strata::core::r9700_q4_active() || strata::core::kqp_parallel_active() || strata::core::kqp_amd_batch();
                        }();
                        const int attn_group = strata::program::batch_window_planner::qsa_attn_batch64_wanted(
                            wide_attn_on, strata::program::batch_window_planner::planner_enabled()) ? kQsaAttnMaxSlots : 8;
                        for (int t0 = tb; t0 < te; t0 += attn_group) {
                            const int m = std::min(te - t0, attn_group);
                            const float* pooled[kQsaAttnMaxSlots];
                            const float* dead[kQsaAttnMaxSlots];
                            const int32_t* pts[kQsaAttnMaxSlots];
                            bool any_paged = false;
                            QsaAttnSlotPools px;
                            for (int i = 0; i < m; ++i) {
                                const QsaState& sx = slot_ss(t0 + i).qsa_states[qi];
                                pooled[i] = sx.idx_pooled;
                                dead[i] = sx.idx_dead;
                                pts[i] = sx.idx_pooled_shared ? sx.page_table : nullptr;
                                if (sx.idx_pooled_shared) any_paged = true;
                                px.p[i] = qsa_attn_pools(sx);
                            }
                            // The score kernel has its own 8-row descriptor limit.
                            for (int j = 0; j < m; j += 8) {
                                const int count = std::min(m - j, 8);
                                const int first = t0 + j;
                                const bool ok_slots = any_paged
                                    ? qsa_block_scores_slots_paged(pooled + j, dead + j, pts + j, qidx_ + first * IQ * ID,
                                                                   step_ + first * kStepCount, count, max_blocks_, s,
                                                                   scores_ + (size_t) first * max_blocks_, cs)
                                    : qsa_block_scores_slots(pooled + j, dead + j, qidx_ + first * IQ * ID,
                                                             step_ + first * kStepCount, count, max_blocks_, s,
                                                             scores_ + (size_t) first * max_blocks_, cs);
                                if (!ok_slots)
                                    for (int t = first; t < first + count; ++t) {
                                        if (pts[t - t0] != nullptr)
                                            qsa_block_scores_paged(selector_op_, pooled[t - t0], dead[t - t0], pts[t - t0],
                                                                   qidx_ + t * IQ * ID, step_ + t * kStepCount, 1,
                                                                   max_blocks_, s, scores_ + (size_t) t * max_blocks_, cs);
                                        else
                                            qsa_block_scores(selector_op_, pooled[t - t0], dead[t - t0], qidx_ + t * IQ * ID,
                                                             step_ + t * kStepCount, 1, max_blocks_, s,
                                                             scores_ + (size_t) t * max_blocks_, cs);
                                    }
                            }
                            qsa_block_topk(selector_op_, scores_ + (size_t) t0 * max_blocks_, step_ + t0 * kStepCount, m, max_blocks_,
                                           cap_, s, sel_ + (size_t) t0 * cap_, cs);
                            if (!qsa_decode_attn_slots(qcur_ + t0 * NH * HD, px, sel_ + (size_t) t0 * cap_,
                                                       step_ + t0 * kStepCount, cap_, s,
                                                       attn_scratch_ + (size_t) t0 * attn_scratch_floats_,
                                                       attn_ + t0 * NH * HD, m, cs))
                                for (int t = t0; t < t0 + m; ++t)
                                    qsa_decode_attn_batch(qcur_ + t * NH * HD, px.p[t - t0], sel_ + (size_t) t * cap_,
                                                          step_ + t * kStepCount, cap_, s,
                                                          attn_scratch_ + (size_t) t * attn_scratch_floats_,
                                                          attn_ + t * NH * HD, 1, cs);
                        }
                    }
                } else if (batch_rec_) {   // each slot's rows select and attend over its own K/V (slot_runs: a launch per run)
                    if (sidem) {
                        if (strata::rt::stream_wait_event(cs, mjoin_, 0) != strata::rt::Ok) {
                            err = "verify: the indexer's branch could not join";
                            return false;
                        }
                        stamp(l, 11, grp);
                    }
                    if (side_proj && strata::rt::stream_wait_event(cs, pjoin_, 0) != strata::rt::Ok) {
                        err = "verify: the queries' branch could not join";
                        return false;
                    }
                    for (int t = tb; t < te;) {
                        const int first = t;
                        t = run_end(first, te, slot_runs);
                        const int m = t - first;
                        const QsaState& sx = slot_ss(first).qsa_states[qi];
                        if (!sidem) {
                            if (sx.idx_pooled_shared)
                                qsa_block_scores_paged(selector_op_, sx.idx_pooled, sx.idx_dead, sx.page_table, qidx_ + first * IQ * ID,
                                                       step_ + first * kStepCount, m, max_blocks_, s,
                                                       scores_ + (size_t) first * max_blocks_, cs);
                            else
                                qsa_block_scores(selector_op_, sx.idx_pooled, sx.idx_dead, qidx_ + first * IQ * ID, step_ + first * kStepCount, m,
                                                 max_blocks_, s, scores_ + (size_t) first * max_blocks_, cs);
                            qsa_block_topk(selector_op_, scores_ + (size_t) first * max_blocks_, step_ + first * kStepCount, m, max_blocks_,
                                           cap_, s, sel_ + (size_t) first * cap_, cs);
                        }
                        qsa_kv_resolve(sx, *g_, sel_ + (size_t) first * cap_, step_ + first * kStepCount, m, cap_, cs);
                        const QsaAttnPools px = qsa_attn_pools(sx);
                        static const bool split_attn_b = [] { const char* ev = std::getenv("STRATA_QSA_SPLIT_ATTN"); return ev != nullptr && std::atoi(ev) != 0; }();
                        if (!(split_attn_b && qsa_decode_attn_split(qcur_ + first * NH * HD, px, sel_ + (size_t) first * cap_,
                                                                    step_ + first * kStepCount, cap_, s,
                                                                    attn_scratch_ + (size_t) first * attn_scratch_floats_,
                                                                    (uint64_t) m * (uint64_t) attn_scratch_floats_,
                                                                    attn_ + first * NH * HD, m, cs))) {
                            qsa_decode_attn_batch(qcur_ + first * NH * HD, px, sel_ + (size_t) first * cap_,
                                                  step_ + first * kStepCount, cap_, s,
                                                  attn_scratch_ + (size_t) first * attn_scratch_floats_,
                                                  attn_ + first * NH * HD, m, cs);
                        }
                    }
                } else {
                if (!sidem) idx_select(cs);
                else if (strata::rt::stream_wait_event(cs, mjoin_, 0) != strata::rt::Ok) {
                    err = "verify: the indexer's branch could not join";
                    return false;
                }
                if (side_proj && strata::rt::stream_wait_event(cs, pjoin_, 0) != strata::rt::Ok) {
                    err = "verify: the queries' branch could not join";
                    return false;
                }
                stamp(l, 11, grp);
                const int32_t* const attn_step = tree_rec_ ? (step_tree_attn_ + tb * kStepCount) : (step_ + tb * kStepCount);
                // KV streaming: the n selections' blocks resident (device-side, inside the graph)
                qsa_kv_resolve(st, *g_, sel_ + (size_t) tb * cap_, attn_step, n, cap_, cs);
                stamp(l, 12, grp);
                if (qbr) join(0);   // the query, for attention
                const QsaAttnPools pools = qsa_attn_pools(st);
                // STRATA_QSA_SPLIT_ATTN=1|2: split tensor-core attention where it applies (int8 KV, sm_80+);
                // fuse output gate + Q8_1 quantization directly into merge when no post-attn FWHT or QSA LoRA runs.
                static const bool split_attn = [] { const char* v = std::getenv("STRATA_QSA_SPLIT_ATTN"); return v != nullptr && std::atoi(v) != 0; }();
                static const bool split_fuse_q8_env = [] { const char* v = std::getenv("STRATA_QSA_SPLIT_FUSE_Q8"); return !v || v[0] != '0'; }();
                const bool can_fuse_qsa_q8 = split_attn && split_fuse_q8_env && !st.kv_rot && !st.kv_hybrid && !has_qsa_l;
                if (can_fuse_qsa_q8 && qsa_decode_attn_split_gated_q8(qcur_ + tb * NH * HD, pools, sel_ + (size_t) tb * cap_,
                                                                      attn_step, cap_, s,
                                                                      attn_scratch_ + (size_t) tb * attn_scratch_floats_,
                                                                      (uint64_t) n * (uint64_t) attn_scratch_floats_,
                                                                      qfull_ + tb * NH * 2 * HD, xq_, n, cs)) {
                    qsa_gated_q8_done = true;
                    il_ready = false;
                } else if (!(split_attn && qsa_decode_attn_split(qcur_ + tb * NH * HD, pools, sel_ + (size_t) tb * cap_,
                                                                 attn_step, cap_, s,
                                                                 attn_scratch_ + (size_t) tb * attn_scratch_floats_,
                                                                 (uint64_t) n * (uint64_t) attn_scratch_floats_, attn_ + tb * NH * HD, n, cs)))
                {
                strata::dispatch::notef("qsa layer: decode attention batch kernels (split tensor-core attention off or declined) kv_rot=%ld", (long) st.kv_rot);
                qsa_decode_attn_batch(qcur_ + tb * NH * HD, pools, sel_ + (size_t) tb * cap_, attn_step, cap_,
                                      s, attn_scratch_ + (size_t) tb * attn_scratch_floats_, attn_ + tb * NH * HD, n, cs);
                }
                }
                stamp(l, 13, grp);
                bool gate_quantized = false;
                if (!qsa_gated_q8_done && !qsa_fused_gq) {
                    if (st.kv_rot || st.kv_hybrid) fwht256_inplace_cuda(attn_ + tb * NH * HD, (int64_t) n * NH, cs);   // back: H^-1 = H
                    if (!gate_quantized) {
                        if (qb) native_qsa_gate_apply(attn_ + tb * NH * HD, qfull_ + tb * NH * 2 * HD, attn32_ + tb * NH * HD,
                                                      (int) (n * NH), (int) HD, cs);
                        else
                        for (int t = tb; t < te; ++t) {
                            if (native_qsa_enabled())
                                native_qsa_gate_apply(attn_ + t * NH * HD, qfull_ + t * NH * 2 * HD, attn32_ + t * NH * HD,
                                                      (int) NH, (int) HD, cs);
                            else
                                qsa_gate_apply_f32(attn_ + t * NH * HD, qfull_ + t * NH * 2 * HD, s, attn32_ + t * NH * HD, cs);
                        }
                    }
                }
                stamp(l, 14, grp);
                if (gate_quantized) il_ready = false;
                else if (!qsa_gated_q8_done && !qsa_fused_gq) quant_in(attn32_ + tb * NH * HD, (int) (NH * HD));
                mm(wo, bo_ + tb * N, (int) (NH * HD), (int) N);
                if (has_qsa_l)
                    loop_lora_add(attn32_ + (size_t) tb * NH * HD, (int) (NH * HD), bo_ + (size_t) tb * N, (int) N,
                                  pass, l, LoopTarget::kQsaO, n, cs);
            }
        } catch (const std::exception& e) {
            err = "verify layer " + std::to_string(l) + ": " + e.what();
            return false;
        }
        if (loop_on && loop_adapter().dual_coda)   // strata_dual_coda_loop_v1: attn LoRA on the block's HC-mixed input, added to its output
            loop_lora_add_gated(mixed_ + (size_t) tb * N, (int) N, bo_ + (size_t) tb * N, (int) N, pass, l,
                                LoopTarget::kAttn, n, cs, cd_omega_ + tb);
        stamp(l, 16, grp);
        const bool q8_ffn = gr_read_group(1, true, inj_, inj2_);   // true: nat_xq_ holds the MoE input's q8_1 (STRATA_QFUSE)
        stamp(l, 32, grp);   // the profile only: the FFN-side read ends here, the router starts
        // with CPU experts in the window the shared expert forks off once the doorbell is published (it no longer
        // competes with it for the GPU's first microseconds); STRATA_SH_FORK_LATE=0 forks at the top as before
        static const bool sh_fork_late_env = [] {
            const char* e = std::getenv("STRATA_SH_FORK_LATE");
            return !e || e[0] != '0';
        }();
        const bool sh_fork =
            sh_stream_on() && !prof_on_ && sh_cs_ != nullptr && ev_fork_ != nullptr && ev_join_ != nullptr;
        const bool sh_fork_late = sh_fork && sh_fork_late_env && !layer_ar_here;
        strata::rt::Stream sh_stream = sh_fork ? sh_cs_ : cs;
        if (sh_fork && !sh_fork_late) {
            note_prio_fork(cs);
            strata::rt::event_record(ev_fork_, cs);
            strata::rt::stream_wait_event(sh_cs_, ev_fork_, 0);
        }
        // the window's rows routed in 2 launches (one router GEMV reading the weight once, one
        // top-10) instead of 2 per token; every row's arithmetic is the single-token call's (STRATA_DEC_BATCH=0: old)
        const WeightRef* w_router = v.get("ffn_gate_inp.weight");
        const bool has_gate_l = loop_on && loop_adapter().has_lora(pass, l, LoopTarget::kMoeGate);
        // S26 STRATA_LFUSE=1: the shared expert's gate row rides in the router GEMV launch, its sigmoid + row scale
        // move into the combine, gate + up share one launch (all bitwise; resident combine path, 2-8 rows only)
        const WeightRef* w_sgi = (!has_gate_l && lfuse_on(n) && g_lfuse_gate()) ? v.get("ffn_gate_inp_shexp.weight") : nullptr;
        bool sg_ready = false;
        bool rsh_coop_done = false;
        moe_ac_done_[grp] = false;
        bool plan_fused = false;
        // the batched native router: Flash-Next's 512 x 10 for 2+ rows; on the q4_lite shape (qwen4-opt) the 256 x 8 for 1+ rows
        const bool route_native_multi = dec_batch && w_router != nullptr &&
                                        w_router->kind == WeightKind::Bf16InF32 && w_router->data != nullptr &&
                                        native_router_enabled() &&
                                        ((n > 1 && NE == 512 && K == 10) || (n >= 1 && strata::core::q4_router_fast(NE, K)));
        if (rsh_coop_done) {
            // Router + ScalarGate + VRAM-sorted RoutePlan + SharedGU + SwiGLU+Q8 + SharedDown already done in 1 coop launch!
        } else
        if (has_gate_l && w_router != nullptr && w_router->kind == WeightKind::Bf16InF32 && w_router->data != nullptr) {
            try {
                bf16_gemv_fp32_mmvf_multi(mixed_ + tb * N, N, (const uint16_t*) w_router->data, logits_ + tb * NE, NE, N,
                                          NE, n, cs);
                loop_lora_add(mixed_ + (size_t) tb * N, (int) N, logits_ + (size_t) tb * NE, (int) NE, pass, l,
                              LoopTarget::kMoeGate, n, cs);
                if (native_router_enabled() && NE == 512 && K == 10)
                    native_router_top10_multi(logits_ + tb * NE, ids_ + tb * K, w_ + tb * K, n, cs);
                else
                    router_top10(logits_ + tb * NE, n, (int) NE, (int) K, ids_ + tb * K, w_ + tb * K, cs);
            } catch (const std::exception& e) { err = "verify router (loop): " + std::string(e.what()); return false; }
        } else if (route_native_multi) {
            try {
                const int ar_router_exact = strata::core::ar_router_exact_mode();
                const bool rp_supported = (ar_on() && !rs_on_ && hits_.d_res != nullptr) && route_and_plan_256x8_supported();
                const bool ar_want_fused_plan = strata::core::ar_router_want_fused_plan(
                    ar_on(), rs_on_, hits_.d_res != nullptr, rp_supported, ar_router_exact);
                if (ar_router_exact != 0 && ar_on() && NE == 256 && K == 8) {
                    const bool rf_on = router_gemv_and_plan_256x8_enabled();
                    static const bool ar_router_logged = [ar_router_exact, rf_on]() noexcept {
                        const char* desc = (ar_router_exact == 1)
                            ? "fused fast-math 256x8 router+plan (.ftz + __expf + div.full.ftz.f32)"
                            : (rf_on
                                ? "unfused oracle: STRATA_ROUTER_FUSED PLAN=false / native_router_topk_logits + resident_plan"
                                : "unfused oracle: native_router_topk_logits + resident_plan");
                        std::fprintf(stderr, "[strata] STRATA_AR_ROUTER_EXACT=%d (%s)\n", ar_router_exact, desc);
                        return true;
                    }();
                    (void) ar_router_logged;
                }
                bool router_fused_done = false;
                if (NE == 256 && K == 8 && N == 2048 && (n == 1 || (n >= 5 && n <= 8)) &&
                    router_gemv_and_plan_256x8_enabled()) {
                    const bool want_plan = ar_want_fused_plan;
                    const uint16_t* w_aux_ptr = (w_sgi != nullptr && w_sgi->kind == WeightKind::Bf16InF32 && w_sgi->data != nullptr)
                                                    ? (const uint16_t*) w_sgi->data
                                                    : nullptr;
                    int32_t* pl_slot = plan_ + (size_t) grp * (size_t) (plan_i32_ + 16);
                    uint32_t* rf_ctr = reinterpret_cast<uint32_t*>(pl_slot + plan_i32_);
                    router_fused_done = router_gemv_and_plan_256x8(
                        mixed_ + tb * N, N, (const uint16_t*) w_router->data, logits_ + tb * NE, NE,
                        w_aux_ptr, w_aux_ptr ? (sh_g_ + tb) : nullptr, 1,
                        ids_ + tb * K, w_ + tb * K, n, want_plan,
                        want_plan ? (hits_.d_res + l * g.n_expert) : nullptr,
                        hits_.cache_base, slot_off_d_, (long long) hits_.blob,
                        pl_slot, (long long) max_t_ * K, m_plan_err_, rf_ctr, cs);
                    if (router_fused_done) {
                        sg_ready = (w_aux_ptr != nullptr);
                        plan_fused = want_plan;
                    }
                }
                if (!router_fused_done) {
                if (w_sgi != nullptr && w_sgi->kind == WeightKind::Bf16InF32 && w_sgi->data != nullptr) {
                    sg_ready = bf16_gemv_fp32_mmvf_multi_aux(mixed_ + tb * N, N, (const uint16_t*) w_router->data,
                                                             logits_ + tb * NE, NE, N, NE, n,
                                                             (const uint16_t*) w_sgi->data, sh_g_ + tb, 1, cs);
                    if (sg_ready && wide_lfuse && n > 8) {
                        strata::core::wide_lfuse_16_log_once(strata::kernels::kVerifyMaxT, true, sh_w64_min_t, fuse_hits_on());
                        strata::dispatch::Stats::get().note("wide_lfuse_16_gate");
                    }
                }
                if (!sg_ready)
                bf16_gemv_fp32_mmvf_multi(mixed_ + tb * N, N, (const uint16_t*) w_router->data, logits_ + tb * NE, NE, N,
                                          NE, n, cs);
                if (NE == 256) {   // qwen4-opt: top-8 on the logits; with every expert resident the plan rides in the same launch
                    static const bool route_w64_on = [] {
                        const char* v = std::getenv("STRATA_ROUTE_W64");
                        return v == nullptr || v[0] == '\0' || v[0] != '0';
                    }();
                    const int route_plan_max_n = (strata::kernels::kVerifyMaxT >= 16 && route_w64_on)
                                                     ? (int) strata::kernels::kVerifyMaxT
                                                     : 8;
                    if (ar_want_fused_plan && K == 8 && n <= route_plan_max_n) {
                        route_and_plan_256x8(logits_ + tb * NE, ids_ + tb * K, w_ + tb * K, n,
                                             hits_.d_res + l * g.n_expert, hits_.cache_base, slot_off_d_,
                                             (long long) hits_.blob, plan_ + (size_t) grp * (size_t) (plan_i32_ + 16),
                                             (long long) max_t_ * K, cs, m_plan_err_);
                        plan_fused = true;
                    } else {
                        native_router_topk_logits(logits_ + tb * NE, ids_ + tb * K, w_ + tb * K, n, cs);
                    }
                } else
                native_router_top10_multi(logits_ + tb * NE, ids_ + tb * K, w_ + tb * K, n, cs);
                }
            } catch (const std::exception& e) { err = "verify router: " + std::string(e.what()); return false; }
        } else if (dec_batch && route_window_on()) {
            // a router the native one does not take (it is 512 x 10 only: the Coder's 256 experts) for the whole
            // window in one multi-column BF16 projection and one top-k, bitwise the per-token calls
            // (route_window_parity).  gfx906: ~3 ms of a ~55 ms verify window on 2x MI50; gfx1201 (R9700, Coder
            // IQ1_M, --spec 4): the routing 3.34 -> 1.39 ms a window, decode +9%.  STRATA_ROUTE_PER_TOKEN=1 or
            // STRATA_ROUTE_WIN=0: the per-token calls.
            if (scratch_ss.meta_only) { err = "verify: moe_route_window cannot run on a metadata-only session"; return false; }
            if (!moe_route_window(wt, g, l, K, scratch_ss.moe, mixed_ + tb * N, logits_ + tb * NE, ids_ + tb * K, w_ + tb * K, n,
                                  cs, err))
                return false;
        } else {
        if (scratch_ss.meta_only) { err = "verify: moe_route cannot run on a metadata-only session"; return false; }
        for (int t = tb; t < te; ++t) {
            MoEBuffers mb = scratch_ss.moe;
            mb.logits = logits_ + t * NE; mb.ids = ids_ + t * K; mb.weights = w_ + t * K;
            if (!moe_route(wt, g, l, K, mb, mixed_ + t * N, cs, err, nullptr)) return false;
        }
        }
        stamp(l, 33, grp);   // the routing (projection + top-k) done; what follows in 17 is the plan / doorbell
        strata::dispatch::notef("router layer: batched native router=%ld, shared-expert gate in the router launch=%ld, route_prior=%ld", (long) (dec_batch && n > 1 && w_router != nullptr && native_router_enabled() && NE == 512 && K == 10), (long) sg_ready, (long) (g_route_prior() > 0.0f));
        // STRATA_ROUTE_PRIOR=lambda (changes the output): the top-10 picked again with a logit bonus for the resident
        // experts; the weights stay the router's (route_prior.cu).  g_route_prior() above: off unless STRATA_ROUTE_PRIOR is set
        // (measured on an RTX 3060 12 GB at 2.0: story +37.6%, code +35.2%; on an RTX PRO 5000 72 GB -1.9% / -0.5%, on 2x RTX A4000
        // -4.2% / +11.0%, so it only helps a card that streams most experts).
        const float route_prior = g_route_prior();
        if (route_prior > 0.0f && NE == 512 && K == 10 && hits_.d_res != nullptr)
            route_prior_top10(logits_ + tb * NE, hits_.d_res + l * g.n_expert, route_prior, ids_ + tb * K, w_ + tb * K, n, cs);
        if (route_resident_cfg().margin > 0.0f && NE == 512 && K == 10 && hits_.d_res != nullptr) {
            // STRATA_ROUTE_RESIDENT: after the router, before the plan/doorbell read ids_/w_ (opt-in, changes the output)
            try {
                native_route_resident(logits_ + tb * NE, ids_ + tb * K, w_ + tb * K, hits_.d_res + l * g.n_expert, n,
                                      route_resident_cfg().margin, route_resident_cfg().lo, route_resident_cfg().hi,
                                      rr_stats_ != nullptr ? rr_stats_ + (n <= 8 ? 4 : 0) : nullptr, cs);
            } catch (const std::exception& e) { err = "verify route-resident: " + std::string(e.what()); return false; }
        }
        if (rs_on_ && G == 1 && n <= 16 && T <= 16)
            strata::kernels::route_marginal_stats(ids_ + tb * K, n, (int) K, rs_dev_ + ((size_t) T * (size_t) g.n_layers + (size_t) l) * 16, cs);
        if (tail_renorm_env && !layer_ar_here && !batch_rec_ && remote_opt_ == nullptr && hits_.d_res != nullptr &&
            strata::core::tail_skip_rank() > 0) {
            route_tail_renorm(ids_ + tb * K, w_ + tb * K, hits_.d_res + l * g.n_expert, n, (int) K, (int) g.n_expert,
                              strata::core::tail_skip_rank(), cs);
        }
        if (layer_ar_here) {
            if (!plan_fused)
            resident_plan(ids_ + tb * K, n * (int) K, (int) K, hits_.d_res + l * g.n_expert, (int) g.n_expert,
                          hits_.cache_base, slot_off_d_, (long long) hits_.blob,
                          plan_ + (size_t) grp * (size_t) (plan_i32_ + 16), (long long) max_t_ * K, nullptr, 0, cs, m_plan_err_);
        } else {
            const uint32_t ring = layer_ar_active
                ? layer_ar_.ring_for(l, grp, G)
                : (uint32_t) ((int64_t) sidx * G + grp + 1);
            const int32_t* layer_res = hits_.d_res != nullptr ? (hits_.d_res + l * g.n_expert) : nullptr;
            layer_res = doorbell_res_ptr(layer_res, loop_on, pass, fetch_admit_active_);
            if (dev_hits)
                resident_hits_plan(ids_ + tb * K, n * (int) K, (int) K, hits_.d_res + l * g.n_expert, (int) g.n_expert,
                                   hits_.cache_base, slot_off_d_, (long long) hits_.blob,
                                   plan_ + (size_t) grp * (size_t) (plan_i32_ + 16), (long long) max_t_ * K, cs);
            else if (dev_pcie) {
                resident_plan_pcie(ids_ + tb * K, n * (int) K, (int) K, hits_.d_res + l * g.n_expert, (int) g.n_expert,
                                   hits_.cache_base, slot_off_d_, (long long) hits_.blob,
                                   d_host_alias_ + (size_t) l * (size_t) g.n_expert, dev_pcie_max_m,
                                   plan_ + (size_t) grp * (size_t) (plan_i32_ + 16), (long long) max_t_ * K, dst2_off_,
                                   skip_ + grp, ring, m_dev_skip_ + (ring - 1), cs);
            } else if (device_plan_ && layer_res != nullptr)   // E-6: every routed expert resident: this group's plan without the host
                resident_plan(ids_ + tb * K, n * (int) K, (int) K, layer_res, (int) g.n_expert,
                              hits_.cache_base, slot_off_d_, (long long) hits_.blob,
                              plan_ + (size_t) grp * (size_t) (plan_i32_ + 16), (long long) max_t_ * K, skip_ + grp,
                              ring, cs, nullptr, peer_autonomous_);
            // #578: the helper GPUs reduce with the routing weights - publish them; set_always_publish: the rows
            // whatever the device's residency table says (pipelined windows)
            if (dev_pcie) {
                doorbell_publish_skip(xm, ids_ + tb * K, (int64_t) n * N, (int64_t) n * K,
                                      m_x_ + tb * N, m_ids_ + tb * K, m_seq_, skip_ + grp, ring, cs);
            } else if (remote_opt_ || always_publish_)
                doorbell_publish(xm, ids_ + tb * K, w_ + tb * K, (int64_t) n * N, (int64_t) n * K, m_x_ + tb * N,
                                 m_ids_ + tb * K, m_w_ + tb * K, m_seq_, cs);
            else {
                doorbell_publish_res(xm, ids_ + tb * K, layer_res, (int) g.n_expert, (int64_t) n * N, (int64_t) n * K,
                                     m_x_ + tb * N, m_ids_ + tb * K, m_seq_, cs);
            }
            if (sh_fork_late) {
                note_prio_fork(cs);
                strata::rt::event_record(ev_fork_, cs);
                strata::rt::stream_wait_event(sh_cs_, ev_fork_, 0);
            }
        }
        stamp(l, 17, grp);
        bool qdedup = false;   // STRATA_VERIFY_QDEDUP took effect: the experts' q8_1 image of xm is already made
        if (!rsh_coop_done) {
            const WeightRef *wgi = need(v, "ffn_gate_inp_shexp.weight", err), *wsg = need(v, "ffn_gate_shexp.weight", err),
                            *wsu = need(v, "ffn_up_shexp.weight", err), *wsd = need(v, "ffn_down_shexp.weight", err);
            if (!wgi || !wsg || !wsu || !wsd) return false;
            if (!native_of(wsg, v.name("ffn_gate_shexp.weight"), err) || !native_of(wsu, v.name("ffn_up_shexp.weight"), err) ||
                !native_of(wsd, v.name("ffn_down_shexp.weight"), err))
                return false;
            NativeSharedWeights nsw;
            nsw.gate_type = wsg->native_type; nsw.gate_data = wsg->native_data;
            nsw.up_type = wsu->native_type; nsw.up_data = wsu->native_data;
            nsw.down_type = wsd->native_type; nsw.down_data = wsd->native_data;
            nsw.q8_1 = sh_fork ? sh_xq_ : xq_;
            nsw.q8_1_il = (sh_fork || !g_mmvq_il()) ? nullptr : xil_;
            // STRATA_VERIFY_QDEDUP=1 (not with the forked shared-expert stream, which quantizes into its own buffer): the
            // experts' q8_1 image of xm is made first and the shared expert's gate/up read it (quantize_q8_1_rows and
            // native_quantize_q8_1 write the same bytes)
            qdedup = g_qdedup() && !sh_fork && strata::kernels::cpu::expert_layout().native;
            if (qdedup && !q8_ffn) quantize_q8_1_rows(xm, n, N, nat_xq_ + (size_t) tb * (N / 32) * 36, cs);
            // Wide-64 (T>=9) zero-copy Q8_1 reuse: when gr_read_group(1) already wrote nat_xq_ on cs before ev_fork_
            // and this layer has no Hadamard rotation (f.had_gu == false), nat_xq_ is read-only for the entire layer
            // on both sh_stream and cs (eliminates 40 redundant native_quantize_q8_1 launches per verify step!).
            const bool sh_reuse_q8 =
                false;
            // Opt-in STRATA_SH_Q8_REUSE=1 (default 0=OFF, 0-ULP, +0 MiB): reuse nat_xq_ written by gr_read_group(1)
            // before ev_fork_ across all n=1..kVerifyMaxT and both sh_fork modes without requiring #8211 w64_tc.
            const bool sh_reuse_opt =
                false;
            if (sh_reuse_opt && !qdedup && !sh_reuse_q8) strata::dispatch::Stats::get().note("sh_q8_reuse");
            const bool sh_q8_ready = strata::core::sh_q8_reuse_effective(qdedup, sh_reuse_q8, sh_reuse_opt);
            if (!shared_expert_native_bf16_enabled()) {
                if (dec_batch) f32_to_bf16_bulk(mixed_ + tb * N, sh_bf16_ + tb * N, (int64_t) n * N, sh_stream);   // contiguous rows
                else for (int t = tb; t < te; ++t) f32_to_bf16_bulk(mixed_ + t * N, sh_bf16_ + t * N, N, sh_stream);
            }
            try {
                shared_expert_multi(n, xm, sh_bf16_ + tb * N, nsw, (const uint16_t*) wgi->data, sh_gate_ + (size_t) tb * g.n_ff,
                                    sh_up_ + (size_t) tb * g.n_ff, sh_g_ + tb, shared_ + tb * N, N, g.n_ff, sh_stream,
                                    sh_q8_ready ? (const void*) (nat_xq_ + strata::core::sh_q8_reuse_byte_offset(tb, N)) : nullptr,
#define STRATA_Q4_LFUSE_PAIR (lfuse_on(n) && n > 1 && g_lfuse_pair() ? 2 : 0)
                                    (sg_ready ? 1 : 0) | STRATA_Q4_LFUSE_PAIR,
                                    loop_on ? pass : -1, loop_on ? l : -1);
#undef STRATA_Q4_LFUSE_PAIR
                sg_gated_[grp] = sg_ready;
            } catch (const std::exception& e) {
                err = std::string("verify shared expert: ") + e.what();
                return false;
            }
            if (sh_fork) {
                note_prio_tail(sh_cs_, -1);
                strata::rt::event_record(ev_join_, sh_cs_);
            }
        }
        if (strata::kernels::cpu::expert_layout().native) {
            // APR: Hadamard-folded gate/up take H (s * x); xm itself stays as it is (the shared expert above and the
            // doorbell copy for the CPU pool, which rotates its own in native_quant_act). The q8_1 image of xm that
            // STRATA_QFUSE / STRATA_VERIFY_QDEDUP may already have written is of the unrotated input, so a folded layer
            // always rewrites it from the rotated rows (same stream, after the shared expert has read it).
            const auto& f = strata::kernels::cpu::expert_layout().fmt[(size_t) l];
            if (f.had_gu) {   // nat_xr_ exists: init carved it because this layer is folded (had_gu_any)
                hadamard_rows(xm, nat_xr_ + (size_t) tb * N, n, N, f.had_block, had_sx_, cs);
                quantize_q8_1_rows(nat_xr_ + (size_t) tb * N, n, N, nat_xq_ + (size_t) tb * (N / 32) * 36, cs);
            } else if (!qdedup && !q8_ffn) {
                quantize_q8_1_rows(xm, n, N, nat_xq_ + (size_t) tb * (N / 32) * 36, cs);
            }
        } else
            quantize_q8_0_scaled(xm, hit_xq_ + (size_t) tb * (N / 32) * 34, hit_xs_ + (size_t) tb * (N / 32), (int64_t) n * N, cs);
        stamp(l, 18, grp);
        return true;
    };

    // ---------------------------------------------------------------- post(l, group): experts, combine
    static const bool fuse_head_gr_env = [] {
        const char* e = std::getenv("STRATA_FUSE_HEAD_GR");
        return e && e[0] == '1';
    }();
    const bool fuse_head_gr = !loop_on && fuse_head_gr_env && (le_ == g.n_layers) && (head_ != nullptr && head_->loaded()) &&
                              !cvec().covers(g.n_layers - 1);
    auto post = [&](size_t sidx, int grp) -> bool {
        const LoopStep& stp = loop_plan[sidx];
        const int64_t l = stp.layer;
        const int pass = stp.pass;
        const bool layer_ar_here = layer_ar_.resident(ar_on(), l);
        PdlScope pdl_layer(strata::core::layer_ar_pdl_for_layer(pdl_on, layer_ar_pdl_env_on_, pdl_supported(), G,
                                                                layer_ar_, l));
        const int tb = tb_[grp], te = te_[grp], n = te - tb;
        const uint32_t ring = layer_ar_active
            ? layer_ar_.ring_for(l, grp, G)
            : (uint32_t) ((int64_t) sidx * G + grp + 1);
        const int64_t cap = (int64_t) n * K, capx = (int64_t) max_t_ * K;
        int32_t* pl = plan_ + (size_t) grp * (size_t) (plan_i32_ + 16);
        const int32_t* p_counts = pl;
        const int32_t* p_start = pl + 4;
        const int32_t* p_dst = p_start + capx + 1;
        const int32_t* p_tok = p_dst + capx;
        const int64_t ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
        const unsigned long long* p_ptr = (const unsigned long long*) (pl + ptr_off);
        const unsigned long long* p_ptr2 = p_ptr + capx;
        const int32_t* p_start2 = pl + ptr_off + 4 * capx;
        float* hit_out = hit_out_ + (size_t) tb * K * N;
        float* parts_out = parts_ + (size_t) tb * K * N;
        const auto& lay = strata::kernels::cpu::expert_layout();
        // plan v0.3 P6: the VRAM groups now; the PCIe groups once the copy engine has landed them in staging.
        // `gy`: the native launch's groups side by side (0: cap, one block row per possible group).
        // `vram`: the groups point into this GPU's expert slots - a layer STRATA_EXPERT_NIBBLE converted holds its
        // gate/up there as 4-bit codes (expert_nibble.hpp); the PCIe share's blobs (host memory, staging) never do.
        auto grouped = [&](const unsigned long long* gp, const int32_t* gs, const int32_t* gn, int64_t gy, float* dst_buf,
                           bool vram) {
            if (lay.native) {
                auto launch_native = [&](const NativeExpertLayout& L) {
                    const auto* x = nat_xq_ + (size_t) tb * (N / 32) * 36;
                    native_expert_grouped(L, gp, gs, gn, p_dst, p_tok, cap, cap, x, hit_scratch_, dst_buf, cs, gy);
                };
                // the layer's GGUF formats (i-quant gate/up, Q2_0 / IQ4_NL down)
                const auto& f = lay.fmt[(size_t) l];
                (void) vram;
                NativeExpertLayout L = native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff);
                if (f.had_d) { L.had_block = f.had_block; L.d_signs = had_sh_; }   // APR: h is rotated in there
                launch_native(L);
            } else {
                moe_grouped_s2_window(gp, gs, gn, p_dst, p_tok, cap, cap, hit_xq_ + (size_t) tb * (N / 32) * 34,
                                      hit_xs_ + (size_t) tb * (N / 32), hit_scratch_, dst_buf, cs, n);   // (a group holds <= n entries)
            }
        };
        bool hits_in_combine = false;
        if (layer_ar_here) {
            strata::dispatch::note(ar_on()
                ? "experts layer: all-resident device plan, grouped experts straight into the parts (no doorbell, no CPU rows)"
                : "experts layer: per-layer all-resident device plan, grouped experts straight into the parts (no doorbell, no CPU rows)");
            stamp(l, 19, grp);
            {   // braces: on CUDA q4_lite this block is the body of the sh9 `else` above (the base had one statement there)
                bool ac_ran = false;
                if (!ac_ran) grouped(p_ptr, p_start, p_counts, 0, parts_out, true);
            }
            stamp(l, 20, grp);
        } else if (dev_hits) {
            strata::dispatch::note("experts layer: partial residency, device_hits_plan (--pcie-frac 0: no flagA/flagB spins, no PCIe staging)");
            stamp(l, 19, grp);
            grouped(p_ptr, p_start, p_counts, 0, hit_out, true);
            stamp(l, 20, grp);
            if (!l2pf.empty() && l + 1 < le_ && l2pf[(size_t) (l + 1)].n > 0 && sh_stream_on() && sh_cs_ != nullptr &&
                ev_fork_ != nullptr && ev_join_ != nullptr) {
                note_prio_fork(cs);
                strata::rt::event_record(ev_fork_, cs);
                strata::rt::stream_wait_event(sh_cs_, ev_fork_, 0);
                strata::kernels::l2_prefetch_ranges(l2pf[(size_t) (l + 1)], sh_cs_);
                note_prio_tail(sh_cs_, -1);
                strata::rt::event_record(ev_join_, sh_cs_);
            }
            const bool fuse_rows = fuse_rows_on() && !prof_on_ && !remote_opt_ && dec_batch && m_bal_ == nullptr;
            const bool combine_hits_ok = !prof_on_ && !remote_opt_ && !sg_gated_[grp] && dec_batch && n > 1 &&
                                         native_moe_combine_enabled() && (((uintptr_t) hit_out) & 15u) == 0;
            const bool zc_here = zero_copy_combine_on() && combine_hits_ok && m_ymiss_ != nullptr && !fuse_rows &&
                                 native_moe_combine_hits_supported(m_ymiss_ + (size_t) tb * K * N, shared_ + tb * N, bo_ + tb * N, N, K, n);
            hits_in_combine = zc_here ||
                              (fuse_hits_on() && combine_hits_ok && n <= lfuse_max_n &&
                               native_moe_combine_hits_supported(parts_ + (size_t) tb * K * N, shared_ + tb * N, bo_ + tb * N, N, K, n));
            if (!fuse_rows) wait_flag_ge(m_flag_, ring, cs);
            stamp(l, 23, grp);
            if (zc_here) {
                // zero-copy combine: combine_k10_vec4_hits reads CPU misses directly from m_ymiss_ and GPU hits from hit_out
            } else if (fuse_rows)
                copy_rows_from_mapped_after(m_flag_, ring, parts_out, m_ymiss_ + (size_t) tb * K * N, (int64_t) n * K, N,
                                            p_dst, p_counts + 1, cs);
            else if (dec_batch)
                copy_rows_from_mapped(parts_out, m_ymiss_ + (size_t) tb * K * N, (int64_t) n * K, N,
                                      p_dst, p_counts + 1, cs);
            else
                copy_from_mapped(parts_out, m_ymiss_ + (size_t) tb * K * N, (int64_t) n * K * N, cs);
            strata::dispatch::notef("experts layer: cpu rows via %ld (1 = fused wait+copy, 0 = wait then copy), hits in combine=%ld, zero copy=%ld", (long) fuse_rows, (long) hits_in_combine, (long) zc_here);
            if (!hits_in_combine) moe_hit_add(parts_out, hit_out, p_dst, p_counts + 1, cap, N, cs);
            if (zc_here) parts_out = m_ymiss_ + (size_t) tb * K * N;
        } else {
            const bool use_skip = device_plan_ || dev_pcie;
            if (dev_pcie)
                strata::dispatch::notef("experts layer: partial residency, device_pcie_fill=1 (max_m=%ld, pcie_mode=%ld)", (long) dev_pcie_max_m, (long) sink_.pcie_mode);
            else
                strata::dispatch::notef("experts layer: partial residency, plan from %ld (1 = device plan, 0 = host pool), pcie_mode=%ld, remote_opt=%ld", (long) device_plan_, (long) sink_.pcie_mode, (long) (remote_opt_ != nullptr));
            if (use_skip) {   // E-6 / device PCIe fill: skipped when the device planned this group
                wait_flag_ge_or(m_flagA_, ring, skip_ + grp, cs);
                copy_i32_from_mapped_unless(pl, m_plan_ + (size_t) grp * (size_t) plan_i32_, plan_i32_, skip_ + grp, ring, cs);
            } else {
                if (fuse_wait_on() && !prof_on_ && m_bal_ == nullptr) {   // 143-amdk: one launch for the wait and the copy
                    wait_copy_i32_from_mapped(m_flagA_, ring, pl, m_plan_ + (size_t) grp * (size_t) plan_i32_, plan_i32_, cs);
                } else {
                if (m_bal_ != nullptr)   // set_pcie_balance: the GPU's share starts as the plan arrives
                    wait_flag_ge_stamped(m_flagA_, ring, nullptr, m_bal_ + ((int64_t) sidx * 2 + grp) * 4, cs);
                else
                    wait_flag_ge(m_flagA_, ring, cs);              // the pool published this group's GPU plan
                copy_i32_from_mapped(pl, m_plan_ + (size_t) grp * (size_t) plan_i32_, plan_i32_, cs);
                }
            }
            // STRATA_PCIE_SIDE=1: the PCIe share (disjoint entries and hit_out rows after the VRAM ones)
            // runs on pc_cs_ beside the hit experts instead of serially after them; cs joins before combine.
            const bool pc_side = pc_cs_ != nullptr && !pcie_fetch_ov && !prof_on_ && !device_plan_ && !use_skip && m_bal_ == nullptr && !remote_opt_;
            auto pcie_share = [&] {
                if (use_skip) wait_flag_ge_or(m_flagB_, ring, skip_ + grp, cs);
                else if (m_bal_ != nullptr)   // set_pcie_balance: the PCIe part starts
                    wait_flag_ge_stamped(m_flagB_, ring, m_bal_ + ((int64_t) sidx * 2 + grp) * 4 + 1, nullptr, cs);
                else wait_flag_ge(m_flagB_, ring, cs);                 // the PCIe share is in staging (DMA) or mapped
                if (sink_.pcie_mode == 2) {                            // stage it with a copy kernel, then point at staging
                    const int64_t per = G == 2 ? staging_blobs_ / 2 : staging_blobs_;
                    uint8_t* stage = staging_ + (size_t) (grp * per) * lay.max_blob;
                    const unsigned long long* p_dst2 = (const unsigned long long*) (pl + dst2_off_);   // STRATA_ADAPT_FETCH
                    fetch_blobs(p_ptr2, p_counts + 2, stage, (int64_t) lay.blob_bytes(l), (int) per, cs, p_dst2);
                    rebase_ptrs((unsigned long long*) p_ptr2, p_counts + 2, stage, (int64_t) lay.blob_bytes(l), cs, p_dst2);
                }
                stamp(l, 21, grp);
                // the PCIe share is pcie_frac of the misses: a few groups when the cache is cold, usually none (always none at
                // pcie_frac 0), so its launch is kPcieGroupRows block rows striding over the groups, not cap of them
                grouped(p_ptr2, p_start2, p_counts + 2, kPcieGroupRows, hit_out, false);
                stamp(l, 22, grp);
            };
            if (pcie_fetch_ov) {
                stamp(l, 19, grp);
                strata::dispatch::notef("experts layer: pcie_fetch_overlap=1 ctas=%ld", (long) pcie_fetch_ctas);
                const int64_t per = G == 2 ? staging_blobs_ / 2 : staging_blobs_;
                uint8_t* stage = staging_ + (size_t) (grp * per) * lay.max_blob;
                const unsigned long long* p_dst2 = (const unsigned long long*) (pl + dst2_off_);   // STRATA_ADAPT_FETCH
                note_prio_fork(cs);
                if (strata::rt::event_record(pcie_fork_, cs) != strata::rt::Ok ||
                    strata::rt::stream_wait_event(pcie_cs_, pcie_fork_, 0) != strata::rt::Ok) {
                    err = "verify: PCIe fetch overlap branch could not fork";
                    return false;
                }
                fetch_blobs(p_ptr2, p_counts + 2, stage, (int64_t) lay.blob_bytes(l), (int) per, pcie_cs_, p_dst2,
                            pcie_fetch_ctas);
                rebase_ptrs((unsigned long long*) p_ptr2, p_counts + 2, stage, (int64_t) lay.blob_bytes(l), pcie_cs_,
                            p_dst2);
                note_prio_tail(pcie_cs_, 1);
                if (strata::rt::event_record(pcie_join_, pcie_cs_) != strata::rt::Ok) {
                    err = "verify: PCIe fetch overlap branch could not join";
                    return false;
                }
                grouped(p_ptr, p_start, p_counts, 0, hit_out, true);
                stamp(l, 20, grp);
                // Under pcie_mode == 2 (no copy-engine DMA; m_bal_ == nullptr), flagB carries no additional data
                // beyond flagA (and under device PCIe fill fast path, resident_plan_pcie already populated p_ptr2/p_dst2/p_counts[2]
                // directly in GPU memory); joining pcie_join_ synchronizes both fetch_blobs writes and rebased p_ptr2.
                if (strata::rt::stream_wait_event(cs, pcie_join_, 0) != strata::rt::Ok) {
                    err = "verify: main stream could not join PCIe fetch overlap branch";
                    return false;
                }
                stamp(l, 21, grp);
                grouped(p_ptr2, p_start2, p_counts + 2, kPcieGroupRows, hit_out, false);
                stamp(l, 22, grp);
            } else {
                if (pc_side) {
                    const strata::rt::Stream cs_main = cs;
                    strata::rt::event_record(ev_pc_fork_, cs);
                    strata::rt::stream_wait_event(pc_cs_, ev_pc_fork_, 0);
                    cs = pc_cs_;   // grouped() and the waits launch on cs
                    pcie_share();
                    cs = cs_main;
                    strata::rt::event_record(ev_pc_join_, pc_cs_);
                }
                stamp(l, 19, grp);
                grouped(p_ptr, p_start, p_counts, 0, hit_out, true);
                stamp(l, 20, grp);
                if (!pc_side) pcie_share();
            }
            if (!l2pf.empty() && !use_skip && l + 1 < le_ && l2pf[(size_t) (l + 1)].n > 0 && sh_stream_on() && sh_cs_ != nullptr &&
                ev_fork_ != nullptr && ev_join_ != nullptr) {
                // BW-5: the wait for the CPU's rows starts here: pull the next layer's dense weights into L2 meanwhile (the join
                // below the CPU rows is the one the shared expert's fork already uses)
                note_prio_fork(cs);
                strata::rt::event_record(ev_fork_, cs);
                strata::rt::stream_wait_event(sh_cs_, ev_fork_, 0);
                strata::kernels::l2_prefetch_ranges(l2pf[(size_t) (l + 1)], sh_cs_);
                note_prio_tail(sh_cs_, -1);
                strata::rt::event_record(ev_join_, sh_cs_);
            }
            // 143-amdk: the add of the GPU's hit rows is done by the combine that follows (one launch fewer)
            const bool fuse_rows = fuse_rows_on() && !prof_on_ && !remote_opt_ && dec_batch && m_bal_ == nullptr;   // 143-amdk
            const bool combine_hits_ok = !prof_on_ && !remote_opt_ && !sg_gated_[grp] && dec_batch && n > 1 &&
                                         native_moe_combine_enabled() && (((uintptr_t) hit_out) & 15u) == 0;
            const bool zc_here = zero_copy_combine_on() && combine_hits_ok && m_ymiss_ != nullptr &&
                                 !(use_skip && !peer_autonomous_) && !fuse_rows &&
                                 native_moe_combine_hits_supported(m_ymiss_ + (size_t) tb * K * N, shared_ + tb * N, bo_ + tb * N, N, K, n);
            hits_in_combine = zc_here ||
                              (fuse_hits_on() && combine_hits_ok && n <= lfuse_max_n &&
                               native_moe_combine_hits_supported(parts_ + (size_t) tb * K * N, shared_ + tb * N, bo_ + tb * N, N, K, n));
            if (use_skip && !peer_autonomous_) {   // no CPU share when the device planned the group: its rows are zeros
                wait_flag_ge_or(m_flag_, ring, skip_ + grp, cs);
                copy_or_zero_from_mapped(parts_out, m_ymiss_ + (size_t) tb * K * N, (long long) n * K * N,
                                         skip_ + grp, ring, cs);
            } else {
                if (!fuse_rows) {
                    if (m_bal_ != nullptr)   // set_pcie_balance: ... and ends as it waits for the CPU's rows
                        wait_flag_ge_stamped(m_flag_, ring, m_bal_ + ((int64_t) sidx * 2 + grp) * 4 + 2, nullptr, cs);
                    else
                        wait_flag_ge(m_flag_, ring, cs);           // the CPU's share is in the mapped rows
                }
                stamp(l, 23, grp);
                if (zc_here) {
                    // zero-copy combine: combine_k10_vec4_hits reads CPU misses directly from m_ymiss_ and GPU hits from hit_out
                } else if (remote_opt_)   // #578: the helper's rows come back reduced; skip them as well
                    remote_opt_->copy_rows(parts_out, m_ymiss_ + (size_t) tb * K * N, tb, n, p_dst, p_counts + 1, cs);
                else if (fuse_rows)   // the wait folded into the copy's blocks
                    copy_rows_from_mapped_after(m_flag_, ring, parts_out, m_ymiss_ + (size_t) tb * K * N, (int64_t) n * K, N,
                                                p_dst, p_counts + 1, cs);
                else if (dec_batch)   // only the CPU rows cross PCIe (p_dst[0, counts[1]) = the GPU's own rows)
                    copy_rows_from_mapped(parts_out, m_ymiss_ + (size_t) tb * K * N, (int64_t) n * K, N,
                                          p_dst, p_counts + 1, cs);
                else
                    copy_from_mapped(parts_out, m_ymiss_ + (size_t) tb * K * N, (int64_t) n * K * N, cs);
            }
            if (pc_side) strata::rt::stream_wait_event(cs, ev_pc_join_, 0);
            strata::dispatch::notef("experts layer: cpu rows via %ld (1 = fused wait+copy, 0 = wait then copy), hits in combine=%ld, zero copy=%ld", (long) fuse_rows, (long) hits_in_combine, (long) zc_here);
            if (!hits_in_combine) moe_hit_add(parts_out, hit_out, p_dst, p_counts + 1, cap, N, cs);
            if (zc_here) parts_out = m_ymiss_ + (size_t) tb * K * N;
        }
        // Same condition as `sh_fork` above, which is per group and out of scope here: wait only when the fork
        // actually ran (a wait on an event never recorded is a no-op, but saying it outright reads better).
        if (
            sh_stream_on() && !prof_on_ && sh_cs_ != nullptr && ev_fork_ != nullptr && ev_join_ != nullptr) {
            strata::rt::stream_wait_event(cs, ev_join_, 0);
        }
        strata::dispatch::notef("combine layer: kind %ld (0 per-token, 1 multi, 2 multi+hits, 3 multi+hits gated)", (long) (sg_gated_[grp] ? 3 : hits_in_combine ? 2 : (dec_batch && n > 1 && native_moe_combine_enabled()) ? 1 : 0));
        if (moe_ac_done_[grp]) {
            // Fused atomic combine already accumulated shared + weighted MoE directly into bo_ + tb * N!
        } else if (sg_gated_[grp]) {   // STRATA_LFUSE: the shared expert's gate was not applied: the combine applies it (all rows are hits)
            try {
                native_moe_combine_multi_hits_gated(parts_out, w_ + tb * K, shared_ + tb * N, sh_g_ + tb, bo_ + tb * N, N, K, n, cs);
            } catch (const std::exception& e) { err = "verify combine: " + std::string(e.what()); return false; }
        } else
        if (hits_in_combine) {
            if (wide_lfuse && n > 8) {
                strata::core::wide_lfuse_16_log_once(strata::kernels::kVerifyMaxT, true, sh_w64_min_t, true);
                strata::dispatch::Stats::get().note("wide_lfuse_16_hits");
            }
            try {
                native_moe_combine_multi_hits_added(parts_out, hit_out, p_dst, p_counts + 1, w_ + tb * K,
                                                    shared_ + tb * N, bo_ + tb * N, N, K, n, cs);
            } catch (const std::exception& e) { err = "verify combine: " + std::string(e.what()); return false; }
        } else
        if (dec_batch && n > 1 && native_moe_combine_enabled()) {   // one launch for the window's rows
            try {
                native_moe_combine_multi(parts_ + (size_t) tb * K * N, w_ + tb * K, shared_ + tb * N, bo_ + tb * N, N, K, n, cs);
            } catch (const std::exception& e) { err = "verify combine: " + std::string(e.what()); return false; }
        } else {
        if (scratch_ss.meta_only) { err = "verify: moe_combine_parts cannot run on a metadata-only session"; return false; }
        for (int t = tb; t < te; ++t) {
            MoEBuffers mb = scratch_ss.moe;
            mb.weights = w_ + t * K; mb.shared = shared_ + t * N;
            if (!moe_combine_parts(g, l, K, mb, parts_ + (size_t) t * K * N, bo_ + t * N, cs, err)) return false;
        }
        }
        if (remote_opt_) remote_opt_->combine(bo_ + tb * N, y_dummy_ + tb * N, tb, n,
                              device_plan_ ? skip_ + grp : nullptr, ring, cs);
        if (loop_on && loop_adapter().dual_coda)   // strata_dual_coda_loop_v1: mlp LoRA on the MoE's HC-mixed input, added to its output
            loop_lora_add_gated(mixed_ + (size_t) tb * N, (int) N, bo_ + (size_t) tb * N, (int) N, pass, l,
                                LoopTarget::kMlp, n, cs, cd_omega_ + tb);
        stamp(l, 24, grp);
        // LoopCD-Hidden on this step's rows (the core's last layer on the last pass): a tap here takes the corrected rows
        // after it, as the prompt path does. Always captured when loop_on so per-token thinking gating and per-request
        // loop_cd_omega changes work without recapturing CUDA graphs (omega == 0.0f is an immediate bit-exact no-op).
        const bool cd_here = loop_on && stp.save_mprev_after && pass == loop_adapter().num_passes - 1;
        const bool tap_here = tap_on_ && !tap_block_ && (!batch_rec_ || tap_batch_) && l < (int64_t) tap_slot_.size() && tap_slot_[(size_t) l] >= 0 &&
                              loop_tap_pass(stp, loop_adapter(), bypass_loaded_);
        auto tap_materialized = [&] {   // the mean of the streams of rows already written (no pending FFN write)
            const int64_t nt = (int64_t) tap_layers_.size();
            strata::kernels::df2_tap_rows(Rt(tb), tap_dev_ + ((size_t) tb * nt + (size_t) tap_slot_[(size_t) l]) * N, nt * N, N,
                                          (int) HC, n, cs);
        };
        // the core's materialized checkpoints after this step's write (and LoopCD on the last pass)
        auto loop_after = [&] {
            if (stp.save_anchor_after) {
                strata::rt::memcpy_async(R_anchor_ + (size_t) tb * HC * N, Rt(tb), (size_t) n * HC * N * sizeof(float),
                                strata::rt::CopyDeviceToDevice, cs);
            }
            if (stp.save_mprev_after) {
                if (pass == 0 && R_m0_ != nullptr && R_m0_ != R_mprev_) {
                    strata::rt::memcpy_async(R_m0_ + (size_t) tb * HC * N, Rt(tb), (size_t) n * HC * N * sizeof(float),
                                    strata::rt::CopyDeviceToDevice, cs);
                }
                if (cd_here && R_m0_ != nullptr)
                    loop_cd_hidden_per_tok(Rt(tb), R_m0_ + (size_t) tb * HC * N, Rt(tb), cd_omega_ + tb, n, cs);
                strata::rt::memcpy_async(R_mprev_ + (size_t) tb * HC * N, Rt(tb), (size_t) n * HC * N * sizeof(float),
                                strata::rt::CopyDeviceToDevice, cs);
            }
            if (cd_here && tap_here) tap_materialized();
        };
        if (tap_here && !cd_here) {
            // the layer's completed output: R with this FFN half's write applied (the next layer's read would fold it), the mean of
            // the hc streams, all rows of the group in one launch
            const int64_t nt = (int64_t) tap_layers_.size();
            strata::kernels::df2_tap_gr(Rt(tb), HC * N, bo_ + tb * N, N, inj2_ + tb * HC, HC, tap_dev_ + ((size_t) tb * nt + (size_t) tap_slot_[(size_t) l]) * N,
                                        nt * N, n, N, (int) HC, cs);
        }
        // the model's final step: the head reads the materialized rows (a core ending at the last layer runs its
        // checkpoints and LoopCD on them first)
        if (cyc ? (cvis->head && sidx + 1 == loop_plan.size()) : (l == g.n_layers - 1 && sidx + 1 == loop_plan.size())) {
            if (!fuse_head_gr) {
                if (dec_batch && !g_no_multi_gr) gr_write_multi(Rt(tb), bo_ + tb * N, inj2_ + tb * HC, gs, Rt(tb), n, cs);
                else for (int t = tb; t < te; ++t) gr_write(Rt(t), bo_ + t * N, inj2_ + t * HC, gs, Rt(t), cs);
                if (cvec().covers(l)) cvec_apply(Rt(tb), l, n, HC * N, nullptr, 0, nullptr, 0, false, cs);
                if (loop_on && stp.materialize_after) loop_after();
            }
        } else if (loop_on && stp.materialize_after) {
            if (dec_batch && !g_no_multi_gr) gr_write_multi(Rt(tb), bo_ + tb * N, inj2_ + tb * HC, gs, Rt(tb), n, cs);
            else for (int t = tb; t < te; ++t) gr_write(Rt(t), bo_ + t * N, inj2_ + t * HC, gs, Rt(t), cs);
            if (cvec().covers(l)) cvec_apply(Rt(tb), l, n, HC * N, nullptr, 0, nullptr, 0, false, cs);
            loop_after();
        } else if (cvec().covers(l)) {
            cvec_apply(Rt(tb), l, n, HC * N, bo_ + tb * N, N, inj2_ + tb * HC, HC, true, cs);
        }
        return true;
    };

    for (int grp = 0; grp < G; ++grp)
        if (!pre(0, grp)) return false;
    for (size_t sidx = 0; sidx < loop_plan.size(); ++sidx)
        for (int grp = 0; grp < G; ++grp) {
            if (!post(sidx, grp)) return false;
            if (sidx + 1 < loop_plan.size() && !pre(sidx + 1, grp)) return false;
        }
    if (cyc && !cvis->head) {   // a cyclic visit before the last: the materialized residual (and m_prev) on
        float* hout = cyc_out_[(size_t) cyc_visit_];
        copy_from_mapped(hout, R_, (int64_t) T * HC * N, cs);
        copy_from_mapped(hout + (size_t) T * HC * N, bo_, (int64_t) T * N, cs);
        copy_from_mapped(hout + (size_t) T * (HC + 1) * N, inj2_, (int64_t) T * HC, cs);
        if (cvis->mprev_out) copy_from_mapped(hout + (size_t) T * HB, R_mprev_, (int64_t) T * HC * N, cs);
        return true;
    }
    if (!cyc && le_ < g.n_layers) {   // a layer split's earlier stage: hand the residual on, no head
        float* hout = hand_out_ + (size_t) hrow0 * HB;
        if (hflag_out_d_ != nullptr && !batch_rec_) {   // the overlapped split: payload + the next stage's flag
            handoff_publish(hout, R_, (int64_t) T * HC * N, bo_, (int64_t) T * N, inj2_, (int64_t) T * HC, hcount_d_,
                            hflag_out_d_, cs, g_test_drop > 0 ? hdrop_d_ : nullptr);   // the test word only with the hook on
            return true;
        }
        copy_from_mapped(hout, R_, (int64_t) T * HC * N, cs);
        copy_from_mapped(hout + (size_t) T * HC * N, bo_, (int64_t) T * N, cs);
        copy_from_mapped(hout + (size_t) T * (HC + 1) * N, inj2_, (int64_t) T * HC, cs);
        return true;
    }

    // ---- the head, T columns, and the argmax of each.  The final mixer and the head matvec take at most
    // kFusedGrMaxT columns a launch: a longer window (--lookup-max-t) runs them in chunks of that many columns (one
    // chunk - the same launches as before - for every window up to kFusedGrMaxT tokens)
    stamp(g.n_layers, 0, 0);
    bool rec_bitplane = false;
    {
        const WeightRef *hn = wt.find("output_hc_norm.weight"), *hd = wt.find("output_hc_down.weight"),
                        *hu = wt.find("output_hc_up.weight");
        if (!hn || !hd || !hu) { err = "verify: an output_hc_* weight is missing"; return false; }
        static const bool logits_dump = std::getenv("STRATA_LOGITS_DUMP") != nullptr;
        const bool kqp_on = strata::core::kqp_cuda_active();
        // Early head demand classification (STRATA_KQP_CUDA=1 / STRATA_KQP_R9700=1 / STRATA_KQP_STRIX=1):
        // when sampling/penalties/bias require full logits, skip the bitplane argmax pass up front.
        const bool kqp_demand_full = kqp_on && !batch_rec_ && head_sampling_ &&
                                     ((!sampling_.greedy && sampling_.temperature > 0.0f) ||
                                      hist_d_ != nullptr || sampling_.logit_bias != nullptr);
        const bool bitplane_type_ok = head_ != nullptr &&
                                      (head_->type() == 8 || head_->type() == 14 ||
                                       (kqp_on && head_->type() == 13 && T >= 2) || T >= 4);
        bool need_full_logits = logits_dump || kqp_demand_full;
        if (!need_full_logits && strata::core::kqp_amd_head()) {
            auto sp_needs_logits = [](const strata::kernels::SamplerParams& s) {
                const bool pen = s.penalty_last_n > 0 &&
                    (s.penalty_repeat != 1.0f || s.penalty_freq != 0.0f || s.penalty_present != 0.0f);
                return (!s.greedy && s.temperature > 0.0f) || pen || s.logit_bias != nullptr;
            };
            if (batch_rec_) {
                for (int t = 0; t < T && !need_full_logits; ++t) {
                    const int sl = brow_[t];
                    if (sl >= 0 && (size_t) sl < slot_sp_.size() && sp_needs_logits(slot_sp_[(size_t) sl]))
                        need_full_logits = true;
                }
            } else if (head_sampling_ && sp_needs_logits(sampling_)) {
                need_full_logits = true;
            }
        }
        const bool use_bitplane = head_ != nullptr && head_->loaded() && head_->bitplane() != nullptr &&
                                  T <= kVerifyMaxT && bitplane_type_ok && !need_full_logits;
        // Single-pass wide LM head + output_hc: read output_hc & output.weight ONCE for all T <= kVerifyMaxT rows!
        const bool single_pass_head = head_ != nullptr && head_->loaded() && T > kFusedGrMaxT && T <= kVerifyMaxT &&
                                      !(head_->is_split() && T <= head_->max_split_t());
        const bool mix_q8_all = hd->hc_q8 != nullptr && hu->hc_q8 != nullptr && head_ != nullptr && head_->loaded();
        const int h_step = (single_pass_head && mix_q8_all && T <= kFusedGrWideT) ? T : kFusedGrMaxT;
      for (int h0 = 0; h0 < T; h0 += h_step) {
        const int HT = std::min(T - h0, h_step);   // this chunk's columns: h0 .. h0 + HT
        const size_t xq_off = single_pass_head ? (size_t) h0 * (size_t) (N / 32) * 36 : 0;
        // S25 (STRATA_HC_Q8=1): the final mixer from the GGUF's Q8_0 projections too, through the same multi read
        // (with fuse_head_gr it applies the last layer's pending write and inject, as the BF16 branch does)
        const bool mix_q8 = mix_q8_all;
        bool q8_head = false;   // the fused read wrote the head's q8_1 activation image (xq_) itself
        strata::dispatch::notef("head: final mixer q8=%ld fuse_head_gr=%ld native_head=%ld", (long) mix_q8, (long) fuse_head_gr, (long) (head_ != nullptr && head_->loaded()));
        if (head_ != nullptr && head_->loaded())   // the head matrix itself is counted by native_mmvq / native_mmvq_il (n_out = the vocabulary)
            strata::dispatch::notef("head: type %ld, T=%ld columns, vocabulary %ld", (long) head_->type(), (long) T, (long) n_vocab_);
        if (mix_q8) {
            FusedGrArgs fa[kFusedGrWideT];
            for (int t = h0; t < h0 + HT; ++t) {
                FusedGrArgs& a = fa[t - h0];
                a.R = Rt(t); a.R_out = Rt(t); a.apply = fuse_head_gr;
                if (fuse_head_gr) {
                    a.bo_prev = bo_ + t * N; a.inj_prev = inj2_ + t * HC;
                    a.inject_out = head_inj_;
                }
                a.w_norm = (const float*) hn->data; a.w_down = (const uint16_t*) hd->data;
                a.w_up = (const uint16_t*) hu->data; a.w_inject = nullptr;
                a.q8_down = (const uint8_t*) hd->hc_q8; a.q8_up = (const uint8_t*) hu->hc_q8;
                a.eps = EPS; a.lo = lo_ + t * g.hc_lr; a.rs = rs_ + t * HC;
                a.mixed = head_mixed_ + t * N;
                if (qcnt_ != nullptr) { a.q8_cnt = qcnt_; a.q8_mixed = xq_ + xq_off + (size_t) (t - h0) * (N / 32) * 36; }
            }
            q8_head = gr_read(fa, HT, xn_ + (size_t) h0 * HC * N, cs);
        }
        else if (fuse_head_gr) {
            FusedGrArgs fa[kFusedGrWideT];
            for (int t = h0; t < h0 + HT; ++t) {
                FusedGrArgs& a = fa[t - h0];
                a.R = Rt(t); a.R_out = Rt(t); a.apply = true;
                a.bo_prev = bo_ + t * N; a.inj_prev = inj2_ + t * HC;
                a.w_norm = (const float*) hn->data;
                a.w_down = (const uint16_t*) hd->data;
                a.w_up = (const uint16_t*) hu->data;
                a.w_inject = nullptr;
                a.eps = EPS;
                a.lo = lo_ + t * g.hc_lr;
                a.rs = rs_ + t * HC;
                a.inject_out = head_inj_;
                a.mixed = head_mixed_ + t * N;
                if (qcnt_ != nullptr && head_ != nullptr && head_->loaded()) {
                    a.q8_cnt = qcnt_;
                    a.q8_mixed = xq_ + xq_off + (size_t) (t - h0) * (N / 32) * 36;
                }
            }
            q8_head = gr_read(fa, HT, xn_ + (size_t) h0 * HC * N, cs);
        } else if (head_mix_multi_enabled() && head_ != nullptr && head_->loaded()) {
            // the final mixer, the window's tokens in one read (fused_gr_read_multi without the pending write: the
            // last layer's write was done above; its sums are gr_read's)
            if (hn->kind != WeightKind::F32 || hd->kind != WeightKind::Bf16InF32 || hu->kind != WeightKind::Bf16InF32) {
                err = "verify: the output_hc_* weights have the wrong engine forms";
                return false;
            }
            FusedGrArgs fa[kFusedGrWideT];
            for (int t = h0; t < h0 + HT; ++t) {
                FusedGrArgs& a = fa[t - h0];
                a.R = Rt(t); a.R_out = Rt(t); a.apply = false;
                a.w_norm = (const float*) hn->data; a.w_down = (const uint16_t*) hd->data;
                a.w_up = (const uint16_t*) hu->data; a.eps = EPS;
                a.lo = lo_ + t * g.hc_lr; a.rs = rs_ + t * HC; a.mixed = head_mixed_ + t * N;
                if (qcnt_ != nullptr) { a.q8_cnt = qcnt_; a.q8_mixed = xq_ + xq_off + (size_t) (t - h0) * (N / 32) * 36; }
            }
            q8_head = gr_read(fa, HT, xn_ + (size_t) h0 * HC * N, cs);
        } else {
            if (scratch_ss.meta_only) { err = "verify: lm_head fallback cannot run on a metadata-only session"; return false; }
            for (int t = h0; t < h0 + HT; ++t) {
                BlockBuffers bb = scratch_ss.block;
                bb.R = Rt(t);
                bb.mixed = head_mixed_ + t * N;
                if (head_ != nullptr && head_->loaded()) {
                    if (!lm_head_mix(wt, g, bb, cs, err)) return false;
                } else if (!lm_head(wt, g, bb, head_logits_ + (size_t) t * n_vocab_, cs, err)) {
                    return false;
                }
            }
        }
        if (head_ != nullptr && head_->loaded()) {
            try {
                if (!q8_head) native_quantize_q8_1(head_mixed_ + (size_t) h0 * N, xq_ + xq_off, (int) N, HT, cs);
                if (!single_pass_head) {
                    float* const hl = head_logits_ + (size_t) h0 * (size_t) n_vocab_;
                    uint32_t* const nf_dst = nan_guard_on() && m_nf_ != nullptr
                                                 ? m_nf_ + (size_t) h0 * strata::kernels::kNonfiniteBlocks
                                                 : nullptr;
                    if (head_->is_split() && T <= head_->max_split_t()) {
                        head_->run_verify_split(xq_, xil_, head_logits_, h0, HT, g_mmvq_il(), arg_scratch_, m_out_ + h0,
                                                nf_dst, cs);
                    } else if (use_bitplane && strata::kernels::vhead_bitplane_argmax(head_->bitplane(), xq_, HT, m_out_ + h0, cs,
                                                                               nf_dst, strata::kernels::kNonfiniteBlocks)) {
                        rec_bitplane = true;
                    } else if (g_mmvq_il() && strata::kernels::native_mmvq_il_supported(head_->type(), (int) HT, (int) n_vocab_)) {
                        if (HT >= 2) strata::kernels::native_q8_1_interleave(xq_, xil_, (int) N, (int) HT, cs);
                        strata::kernels::native_mmvq_il(head_->type(), head_->weights(), xq_, xil_, hl, (int) N,
                                                        (int) n_vocab_, (int) HT, cs);
                    } else {
                        native_mmvq(head_->type(), head_->weights(), xq_, hl, (int) N, (int) n_vocab_, HT, cs);
                    }
                }
            } catch (const std::exception& e) {
                err = std::string("verify head: ") + e.what();
                return false;
            }
        }
      }   // the head's column chunks
        if (single_pass_head) {
            try {
                uint32_t* const nf_dst = nan_guard_on() && m_nf_ != nullptr ? m_nf_ : nullptr;
                if (use_bitplane && strata::kernels::vhead_bitplane_argmax(head_->bitplane(), xq_, T, m_out_, cs,
                                                                           nf_dst, strata::kernels::kNonfiniteBlocks)) {
                    rec_bitplane = true;
                } else {
                    native_mmvq(head_->type(), head_->weights(), xq_, head_logits_, (int) N, (int) n_vocab_, T, cs);
                }
            } catch (const std::exception& e) {
                err = std::string("verify head: ") + e.what();
                return false;
            }
        }
        // Greedy, the default, is recorded here as before (no extra launch or sync per window). A request that
        // samples or penalizes is sampled again host-side after the replay (run()) with its own parameters and a
        // fresh draw counter: a captured sampler would bake them in and replay the same draws forever.
        if (!rec_bitplane && !(head_ != nullptr && head_->loaded() && head_->is_split() && T <= head_->max_split_t())) {
            if (argmax_rows_wanted()) {   // sm_80 to sm_89 (sm_7x opt-in): the pick over many blocks a row (bitwise the one-block kernel's)
                argmax_rows(head_logits_, T, (int) n_vocab_, arg_scratch_, m_out_, cs);
            } else {
                SamplerParams sp;
                sp.greedy = true;
                sp.temperature = 0.0f;
                sample_tokens(head_logits_, T, (int) n_vocab_, nullptr, 0, sp, m_out_, cs);
            }
            // #879: whether each row's logits are all finite, beside the pick (read after the window's own sync)
            if (nan_guard_on()) strata::kernels::logits_nonfinite_rows(head_logits_, T, (int) n_vocab_, m_nf_, cs);
        }
        last_rec_bitplane_ = rec_bitplane ? 1 : 0;
    }
    stamp(g.n_layers, 1, 0);
    if (tap_on_ && !batch_rec_ && tap_file_ != nullptr && !tap_split_) copy_from_mapped(m_tap_, tap_dev_, (int64_t) T * (int64_t) tap_layers_.size() * N, cs);
    return true;
}

}  // namespace strata::core
