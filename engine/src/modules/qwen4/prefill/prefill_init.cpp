// src/prefill/prefill_init.cpp - Prefill 的初始化/布局（从 prefill.cpp 拆出）。
#include "prefill_internal.hpp"

namespace strata::prefill {


// The first BF16 and the first FP16 GEMM of a process each pay a one-time library / code-object load in hipBLAS (1.2 s and
// 1.0 s on an R9700, hipBLASLt 1.2.0: STRATA_COLD_TRACE), which the first prompt then carries (a 700-token prompt: 5.9 s,
// 3.5 s of it these).  One tiny product of each type, on a handle and stream of its own, moves that cost out of the first
// request; generate.cpp starts it on a thread before the expert arena loads, so it costs no start-up time, and
// Prefill::init waits for it.  The outputs go to scratch buffers of their own, so no later result changes.
// STRATA_PREFILL_WARM=0 turns it off.
void warm_gemm_libraries(int device) {
    static const bool off = [] { const char* e = std::getenv("STRATA_PREFILL_WARM"); return e != nullptr && e[0] == '0'; }();
    if (off) return;
    static std::mutex mu;
    static unsigned done_mask = 0;   // per device: each card loads its own code objects
    if (device < 0 || device >= 32) return;
    std::lock_guard<std::mutex> lk(mu);
    if (done_mask & (1u << device)) return;
    done_mask |= 1u << device;
    int prev = 0;
    if (strata::rt::get_device(&prev) != strata::rt::Ok) { (void) strata::rt::last_error(); return; }
    if (prev != device && strata::rt::set_device(device) != strata::rt::Ok) { (void) strata::rt::last_error(); return; }
    const auto t0 = std::chrono::steady_clock::now();
    constexpr int64_t T = 64, Nn = 64, K = 320;
    uint16_t *x = nullptr, *w = nullptr;
    float* y = nullptr;
    strata::rt::Stream st = nullptr;
    bool ok = strata::rt::stream_create(&st) == strata::rt::Ok && strata::rt::malloc((void**) &x, (size_t) T * K * 2) == strata::rt::Ok &&
              strata::rt::malloc((void**) &w, (size_t) Nn * K * 2) == strata::rt::Ok && strata::rt::malloc((void**) &y, (size_t) T * Nn * 4) == strata::rt::Ok;
    if (ok) {
        Gemm gm;
        std::string err;
        ok = gm.init((void*) st, T * K, err);
        if (ok) {
            strata::rt::memset_async(x, 0, (size_t) T * K * 2, st);
            strata::rt::memset_async(w, 0, (size_t) Nn * K * 2, st);
            gm.bf16(x, w, y, T, Nn, K);
            gm.f16(x, w, y, T, Nn, K);
            strata::rt::stream_sync(st);
        }
    }
    (void) strata::rt::last_error();
    if (x) strata::rt::free(x);
    if (w) strata::rt::free(w);
    if (y) strata::rt::free(y);
    if (st) strata::rt::stream_destroy(st);
    if (prev != device) strata::rt::set_device(prev);
    if (ok)
        std::fprintf(stderr, "strata prefill: warmed the BF16 and FP16 GEMM libraries on GPU %d in %.0f ms (STRATA_PREFILL_WARM=0 skips)\n",
                     device, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
}

bool Prefill::init(const core::WeightTable& wt, const core::ModelGeometry& g, core::SessionState& ss,
                   core::ExpertSource* src, const core::ExpertCache* cache, const int32_t* host_res, int64_t chunk,
                   void* stream, std::string& err, void* borrow, uint64_t borrow_bytes, bool borrow_spill) {
    Impl& m = *impl_;
    int64_t tr_last = pf_alloc_trace() ? pf_free_mib() : 0;
    pf_mark("init: start (chunk, then the sign tables)", tr_last);
    m.wt = &wt; m.g = &g; m.ss = &ss; m.src = src; m.cache = cache; m.host_res = host_res;
    m.model_desc = model::model_desc_from_geometry(g);
    m.topology = model::ModelTopology(m.model_desc.spec);
    m.model_graph = graph::build_model_graph(m.model_desc.spec);
    if (m.model_graph.empty()) {
        err = "prefill: model graph validation failed";
        return false;
    }
    if (!strata::compute::validate_op_bindings(m.model_graph, &err)) {
        err = "prefill: " + err;
        return false;
    }
    m.T = chunk; m.cs = (strata::rt::Stream) stream; m.stats = &stats_;
    m.routed_upload=prefill_policy_.routed;
    m.selector_op=selector_op_;
    m.upload_depth=prefill_policy_.depth;
    if (g.n_embd != N || g.hc != HC || g.hc_lr != LR || g.n_expert < 1 || ss.k != K) {
        err = "prefill: geometry differs from the artifact's"; return false;
    }
    {   // a native pack's experts: this path's expert buffers and products (and so their Hadamard rotations) are
        // N wide in and 640 wide in the middle; the sign vectors are looked up at the layout's own widths
        const strata::kernels::cpu::ExpertLayout& lay = strata::kernels::cpu::expert_layout();
        for (size_t l = 0; lay.native && l < lay.fmt.size(); ++l)
            if (lay.fmt[l].n_embd != N || lay.fmt[l].n_ff != kFF) {
                err = "prefill: layer " + std::to_string(l) + "'s experts are " + std::to_string(lay.fmt[l].n_embd) +
                      " x " + std::to_string(lay.fmt[l].n_ff) + ", not the artifact's 2560 x 640";
                return false;
            }
        // APR: the sign vectors on this device, once (hadamard_device_signs takes a mutex and, the first time per
        // device, cudaMallocs its copy): run_impl reads m.had_sx / m.had_sh
        m.had_sx.assign(lay.native ? lay.fmt.size() : 0, nullptr);
        m.had_sh.assign(m.had_sx.size(), nullptr);
        for (size_t l = 0; l < m.had_sx.size(); ++l) {
            if (lay.fmt[l].had_gu)
                m.had_sx[l] = strata::kernels::hadamard_device_signs(lay.fmt[l].gu_signs, (int) lay.fmt[l].n_embd);
            if (lay.fmt[l].had_d)
                m.had_sh[l] = strata::kernels::hadamard_device_signs(lay.fmt[l].d_signs, (int) lay.fmt[l].n_ff);
        }
    }
    strata::rt::get_device(&m.device);
    if (stage_le_ < 0) stage_le_ = g.n_layers;
    if (stage_lb_ < 0 || stage_lb_ >= stage_le_ || stage_le_ > g.n_layers || (stage_le_ < g.n_layers) != (next_ != nullptr)) {
        err = "prefill: the stage's layer range is wrong";
        return false;
    }
    // the CPU share's staged-chunk limit, before the ring is sized below (a caller that sizes loans first armed it)
    arm_cpu_share(cpu_pool_ != nullptr);
    if (strata::core::rdna23_active() && m.cpu_layers == 0 && !m.cpu_pend && m.cpu_c_ms == 0 && m.cpu_g_ms == 0) {
        m.cpu_share_now = strata::core::rdna23_rx6700xt() ? 0.55 : 0.45;
    }
    // a cyclic split: a stage hands rows on from each visit but the final one (and relays m_prev where one says so)
    bool cyc_writes = false, cyc_relays = false;
    if (cyc_ != nullptr)
        for (const strata::kernels::LoopVisit& v : cyc_->visits)
            if (v.owner == cyc_stage_ && !v.head) {
                cyc_writes = true;
                cyc_relays = cyc_relays || v.mprev_out;
            }
    for (int b = 0; (next_ != nullptr || cyc_writes) && b < 2; ++b)
        if (!m.hand[b] && strata::rt::host_alloc((void**) &m.hand[b], (size_t) chunk * D * 4, strata::rt::HostAllocPortable) != strata::rt::Ok) {
            err = "prefill: the layer split's hand-off buffers";
            return false;
        }
    for (int b = 0; cyc_relays && b < 2; ++b)
        if (!m.hand_mp[b] && strata::rt::host_alloc((void**) &m.hand_mp[b], (size_t) chunk * D * 4, strata::rt::HostAllocPortable) != strata::rt::Ok) {
            err = "prefill: the cyclic layer split's m_prev hand-off buffers";
            return false;
        }
    m.hand_rows = chunk;
    if (next_ != nullptr && handoff_pipe_pieces() > 0 && m.hand_pieces == 0) {   // events only: no device memory
        bool ok = true;
        auto make = [](strata::rt::Event& e) { return e != nullptr || strata::rt::event_create_with_flags(&e, strata::rt::EventDisableTiming) == strata::rt::Ok; };
        for (int b = 0; b < 2; ++b) {   // (a retry after a failed init keeps the events it made)
            ok = ok && make(m.hand_done[b]);
            for (int i = 0; ok && i < handoff_pipe_pieces(); ++i) ok = make(m.hand_ev[b][i]);
        }
        if (!ok) { err = "prefill: the layer split's hand-off events (STRATA_HANDOFF_PIPE)"; return false; }
        m.hand_pieces = handoff_pipe_pieces();
    }
    if (m.tok_dev == nullptr) {
        if (const strata::rt::Error e = strata::rt::malloc((void**) &m.tok_dev, (size_t) chunk * sizeof(int32_t)); e != strata::rt::Ok) {
            err = std::string("prefill: the token id buffer (") + strata::rt::error_string(e) + ")";
            return false;
        }
        m.owned.push_back(m.tok_dev);
        m.tok_host.resize((size_t) chunk);
        m.tok_up.init((size_t) chunk);
    }
    if (strata::rt::stream_create(&m.copy, strata::rt::StreamNonBlocking) != strata::rt::Ok) { err = "prefill: copy stream"; return false; }
    const size_t T = (size_t) chunk;
    m.T_max = chunk;
    m.borrowed = borrow != nullptr;
    m.borrow_spill = m.borrowed && borrow_spill;
    bool ok = true;
    // one-time: events, the stager, the host buffers (for the largest chunk), the identity page table
    for (int i = 0; i < ring_cap(); ++i) {
        if (strata::rt::event_create_with_flags(&m.copied[i], strata::rt::EventDisableTiming) != strata::rt::Ok) ok = false;
        if (strata::rt::event_create_with_flags(&m.used[i], strata::rt::EventDisableTiming) != strata::rt::Ok) ok = false;
    }
    if (!m.stager) {
        m.stager = std::make_unique<Stager>();
        const int hw = (int) std::thread::hardware_concurrency();
        const char* stv = std::getenv("STRATA_STAGER_THREADS");   // D-5: the host copy threads of unpinned blobs
        // A GGUF read in place (UD-Q4_K_XL beyond its RAM budget): most of a chunk's blobs are page faults on the
        // SSD, so the copies need many reads in flight - 32 threads and a 128-deep ring read a 4K chunk in 29 s
        // instead of 71 s on an RTX 5070 / NVMe PC (4 threads, 16 deep: the defaults, kept for every other source)
        bool files = false;
        for (int64_t l = 0; src != nullptr && !files && l < g.n_layers; ++l)
            for (int64_t e = 0; !files && e < g.n_expert; ++e) files = src->transient(l, e);
        // #1353: ... but a source answers transient() for every blob it copies out of the GGUF, including the ones whose
        // pages are already in the page cache (a Q8 pack on a big-RAM box with a warm cache).  Those copies are memcpy
        // from RAM, where 32 threads and a 128-deep ring ran 4-7x slower than the defaults.  So ask the OS: the SSD
        // profile only when fewer than 90% of a sample of the blobs' pages are resident (-1: it cannot tell, keep it).
        if (files && !stv) {
            const char* ev = std::getenv("STRATA_STAGER_SSD");   // 1 / 0: force the profile (A/B, support)
            if (ev != nullptr && ev[0] != '\0') files = ev[0] != '0';
            else if (const double warm = src->cached_share(256); warm >= 0.9) {
                files = false;
                std::fprintf(stderr, "prefill: the GGUF experts are %.0f%% in the page cache; the stager takes the RAM profile\n", warm * 100.0);
            }
        }
        const int gov_ssd_threads = std::clamp(hw / 2, 4, 16);
        const int threads = stv ? std::clamp(std::atoi(stv), 1, 32)
                                : files ? (cpu_governor_on() ? gov_ssd_threads : 32)
                                        : std::max(2, std::min(4, hw / 4));
        if (files && std::getenv("STRATA_STAGER_RING") == nullptr) m.stager->kRing = 4 * threads;
        // pp-opt: with files, each thread claims runs of neighbouring blobs and reads them as one request (copy_blobs);
        // STRATA_STAGER_BATCH=1 is the A/B arm (one blob per request, as before)
        {
            const char* bv = std::getenv("STRATA_STAGER_BATCH");
            const int want = bv ? std::atoi(bv) : files ? 8 : 1;
            m.stager->batch = std::clamp(want, 1, Stager::kMaxBatch);
        }
        if (!m.stager->init((size_t) MAXBLOB(), threads)) ok = false;
        m.stager->batch = std::min(m.stager->batch, m.stager->kRing);
    }
    pf_mark("init: stager ring (pinned host buffers)", tr_last, (uint64_t) m.stager->kRing * (uint64_t) MAXBLOB());
    if (!m.warmer && src != nullptr && src->warms()) {
        const char* wv = std::getenv("STRATA_PREFILL_WARM");
        if (wv != nullptr && std::atoi(wv) != 0) {
            m.warmer = std::make_unique<PrefillWarmer>(src);
            m.warm_prev.assign((size_t) g.n_layers, {});
            std::fprintf(stderr, "prefill: STRATA_PREFILL_WARM=1: the per-layer walk warms this layer's and the next "
                                 "layer's file-tier experts\n");
        }
    }
    m.steps_host.resize(T * strata::kernels::kStepCount);
    m.steps_up.init(T * strata::kernels::kStepCount);
    m.ids_host.resize(T * K); m.slot_host.resize(T * K); m.src_host.resize(T * K); m.cnt.resize(m.g->n_expert); m.off.resize(m.g->n_expert + 1);
    {
        // the routing tables, the MMQ group bounds (bounds_ints: with STRATA_PF_GROUP_SCRATCH, the sub-ranges' tables too);
        // STRATA_MMQ_WS: the in-place offsets (n_expert int64) and the weight-stationary layers' chunks (4 int32 each,
        // 16-byte aligned)
        const size_t need = 3 * T * K + bounds_ints(m.g->n_expert) +
                            (ws::mode() != 0 ? 2 * (size_t) m.g->n_expert + 4 * ws::max_chunks((int64_t) T * K, m.g->n_expert) + 3 : 0);
        const char* gc = std::getenv("STRATA_GROUP_COPY");
        if (m.grp_n < need && !(gc && gc[0] == '1')) {
            if (m.grp_host) strata::rt::free_host(m.grp_host);
            m.grp_host = m.grp_dev = nullptr;
            m.grp_n = m.grp_tk = 0;
            void *h = nullptr, *d = nullptr;
            if (!force_pageable() &&
                strata::rt::host_alloc(&h, need * 4, strata::rt::HostAllocMapped | (strata::mixture_of_experts::peer_portable() ? strata::rt::HostAllocPortable : 0)) == strata::rt::Ok &&
                strata::rt::host_get_device_pointer(&d, h, 0) == strata::rt::Ok) {
                m.grp_host = (int32_t*) h;
                m.grp_dev = (int32_t*) d;
                m.grp_n = need;
                m.grp_tk = T * K;
            } else {                              // the copies, as before
                if (h) strata::rt::free_host(h);
                strata::rt::last_error();
            }
        }
    }
    pf_mark("init: routing tables (pinned, mapped)", tr_last);
    for (int b = 0; b < 2; ++b) {
        if (!m.ple_emb_host[b] &&
            (force_pageable() || strata::rt::host_alloc((void**) &m.ple_emb_host[b], (size_t) T * N * 4, strata::rt::HostAllocDefault) != strata::rt::Ok)) {
            strata::rt::last_error();
            m.ple_pageable[b].resize(T * N);          // pageable: the upload is staged before it returns
            m.ple_emb_host[b] = m.ple_pageable[b].data();
        }
        if (!m.ple_copied[b] && strata::rt::event_create_with_flags(&m.ple_copied[b], strata::rt::EventDisableTiming) != strata::rt::Ok)
            ok = false;
        m.ple_rows[b].resize(T * strata::kernels::PLE_N_HEADS);
        // the raw rows' device buffer: max(IQ4_NL, Q8_0) bytes a row as before; a BF16 table's wider rows (two bytes a value) only when the
        // table is BF16 (every other table keeps the buffer it had)
        const bool ple_bf16_table = ss.ple.table != nullptr && std::strcmp(ss.ple.table->format(), "BF16") == 0;
        const size_t ple_raw_row_max =
            ple_bf16_table ? (size_t) strata::kernels::PLE_ROW_BYTES_BF16
                           : (size_t) std::max(strata::kernels::PLE_ROW_BYTES, strata::kernels::PLE_ROW_BYTES_Q8_0);
        if (ple_compact_on() && m.ple_raw_dev == nullptr &&
            strata::rt::malloc((void**) &m.ple_raw_dev, (size_t) T * strata::kernels::PLE_N_HEADS * ple_raw_row_max) != strata::rt::Ok) {
            m.ple_raw_dev = nullptr;
            (void) strata::rt::last_error();
        }
        if (m.ple_raw_dev != nullptr && m.ple_raw_row_cap == 0) m.ple_raw_row_cap = ple_raw_row_max;
    }
    // STRATA_PLE_COPY_STREAM: a stream of its own, not the expert copy stream - that one may hold a ring of blobs and
    // waits on their slots' release, so a wait on it could idle the compute stream for longer than the DMA itself
    const bool want_ple_copy = (ple_copy_stream_on() && m.ple_raw_dev != nullptr) ||
                               (strata::core::r9700_pf_active() && strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_PLE_ASYNC", true));
    if (want_ple_copy &&
        ((!m.ple_copy && strata::rt::stream_create(&m.ple_copy, strata::rt::StreamNonBlocking) != strata::rt::Ok) ||
         (!m.ple_raw_free && strata::rt::event_create_with_flags(&m.ple_raw_free, strata::rt::EventDisableTiming) != strata::rt::Ok))) {
        // an optional optimization: the raw rows go up on the compute stream as with STRATA_PLE_COMPACT alone
        if (m.ple_copy) { (void) strata::rt::stream_destroy(m.ple_copy); m.ple_copy = nullptr; }
        (void) strata::rt::last_error();
        std::fprintf(stderr, "prefill: STRATA_PLE_COPY_STREAM=1: the upload stream could not be created, the PLE rows go up on the compute stream\n");
    }
    if (ss.qsa_states[ss.qsa_primary()].kv_mode == 1) {   // KV streaming: the staging pool's identity page table
        const int64_t pages = ss.qsa_states[ss.qsa_primary()].n_pages;
        std::vector<int32_t> ident((size_t) pages);
        for (int64_t i = 0; i < pages; ++i) ident[(size_t) i] = (int32_t) i;
        if (strata::rt::malloc((void**) &m.ident_table, ident.size() * 4) != strata::rt::Ok ||
            strata::rt::memcpy(m.ident_table, ident.data(), ident.size() * 4, strata::rt::CopyHostToDevice) != strata::rt::Ok)
            ok = false;
        else
            m.owned.push_back(m.ident_table);
    }
    if (!ok) { err = "prefill: host buffers or events for a chunk of " + std::to_string(chunk) + " tokens"; return false; }
    // Pre-pin the CPU prompt share buffers + async D2H stream at init time on CUDA so Layer 0 never pays a 30-40 ms
    // cudaHostAlloc stall inside kPfHostGroup and wide cpu_share_nt never reallocates mid-prompt.
    if (T > 0 && cpu_pool_ != nullptr && cpu_share_on()) {
        const size_t ts = std::min<size_t>(T, (size_t) std::max<int64_t>(cpu_share_max(), 1));
        const int64_t nt_cap = std::max<int64_t>(cpu_share_nt(), strata::kernels::cpu::MAXT);
        const size_t rows = (size_t) std::min<int64_t>({(int64_t) ts * K, nt_cap * g.n_expert, share_rows_max()});
        auto pin = [](float*& p, size_t& n, size_t want) {
            if (p != nullptr && n >= want) return;
            if (p != nullptr) { strata::rt::free_host(p); p = nullptr; n = 0; }
            if (strata::rt::host_alloc((void**) &p, want * sizeof(float), strata::rt::HostAllocDefault) == strata::rt::Ok) {
                n = want;
            } else {
                p = nullptr;
                n = 0;
                (void) strata::rt::last_error();
            }
        };
        pin(m.cpu_x, m.cpu_x_n, ts * N);
        pin(m.cpu_rows, m.cpu_rows_n, rows * N);
        const bool ones_new = m.cpu_ones == nullptr || m.cpu_ones_n < rows;
        pin(m.cpu_ones, m.cpu_ones_n, rows);
        if (ones_new && m.cpu_ones != nullptr) std::fill(m.cpu_ones, m.cpu_ones + rows, 1.0f);
        if (!m.cpu_x_stream) {
            if (strata::rt::stream_create(&m.cpu_x_stream, strata::rt::StreamNonBlocking) != strata::rt::Ok ||
                strata::rt::event_create_with_flags(&m.cpu_x_ready, strata::rt::EventDisableTiming) != strata::rt::Ok ||
                strata::rt::event_create_with_flags(&m.cpu_x_done, strata::rt::EventDisableTiming) != strata::rt::Ok) {
                if (m.cpu_x_stream) { (void) strata::rt::stream_destroy(m.cpu_x_stream); m.cpu_x_stream = nullptr; }
                if (m.cpu_x_ready) { (void) strata::rt::event_destroy(m.cpu_x_ready); m.cpu_x_ready = nullptr; }
                if (m.cpu_x_done) { (void) strata::rt::event_destroy(m.cpu_x_done); m.cpu_x_done = nullptr; }
                (void) strata::rt::last_error();
            }
        }
    }
    pf_mark("init: host buffers, PLE rows, identity table", tr_last);
    Alloc o;
    o.base = m.slab ? m.slab : (uint8_t*) borrow;
    o.cap = m.slab ? m.slab_size : borrow_bytes;
    o.spill = m.borrow_spill;
    o.owned = &m.owned;
    {
        const int64_t gse = pf_gemm_scratch_elems();
        uint16_t* gs = o.take<uint16_t>((size_t) gse, ok);
        void* ws = o.take<uint8_t>(GEMM_WS, ok);
        // STRATA_DEQUANT_SIDE: the second dequant scratch (counted by bytes_needed_impl, retaken by relayout)
        uint16_t* gs2 = gemm_dequant_side() ? o.take<uint16_t>((size_t) gse, ok) : nullptr;
        if (!ok) { err = "prefill: GEMM scratch does not fit"; return false; }
        if (!m.gemm.init_external(stream, gs, gse, ws, GEMM_WS, err)) return false;
        { std::string side_err; if (!m.gemm.set_dequant_side(gs2, side_err)) std::fprintf(stderr, "prefill: STRATA_DEQUANT_SIDE=1 not taken (%s): the dense weights are dequantized in front of their GEMMs\n", side_err.c_str()); }
        // this stage's device decides, once, here (init runs on the stage's own device): its gr_* kernels write the
        // image its GEMMs read, and set_act_f16 writes that device's symbol
        const core::OnDevice on_stage(m.device);
        m.f16_io = prompt_f16();
        m.gemm.set_f16_io(m.f16_io);
        set_act_f16(m.f16_io);
        static const bool f16_range = std::getenv("STRATA_F16_RANGE") != nullptr;   // what reaches FP16's range
        if (f16_range) { set_f16_range(true); gemm_set_f16_range(true); }
        // the hyper-connection's xn16 straight as the FP16 the tensor-core GEMM reads (its two readers then skip the
        // conversion pass; the same values): STRATA_XN_F16=0 keeps the BF16 image
        static const bool xn_env = [] { const char* e = std::getenv("STRATA_XN_F16"); return e == nullptr || e[0] != '0'; }();
        m.xn_f16 = xn_env && !m.f16_io && m.gemm.bf16_converts_x();
    }
    pf_mark("init: GEMM scratch + workspace (Alloc takes so far)", tr_last, o.tr_asked);
    if (!carve(T, &o)) {
        size_t fb = 0, tb = 0;
        strata::rt::memory_info(&fb, &tb);
        (void) strata::rt::last_error();
        err = "prefill: device buffers for a chunk of " + std::to_string(chunk) + " tokens do not fit (" +
              std::to_string(fb >> 20) + " of " + std::to_string(tb >> 20) + " MiB free at the failure; " +
              std::to_string(o.used >> 20) + " MiB taken, the failing buffer wanted " +
              std::to_string(o.failed_bytes >> 20) + " MiB)";
        return false;
    }
    m.borrow_base = m.borrowed ? (uint8_t*) borrow : nullptr;
    m.borrow_cap = m.borrowed ? borrow_bytes : 0;
    m.borrow_used = m.borrowed ? o.used : 0;
    if (m.borrow_spill) m.pp_tracker.mark_all_dirty();
    pf_mark("init: carve (all buffers of the chunk)", tr_last, o.tr_asked);
    if (pf_alloc_trace())
        std::fprintf(stderr, "prefill alloc trace: Alloc takes: %llu cudaMallocs, asked %lld MiB, free fell %lld MiB over them (bytes_needed counts %lld MiB for this chunk's own buffers; o.used %lld MiB)\n",
                     (unsigned long long) o.tr_n, (long long) (o.tr_asked >> 20), (long long) o.tr_drop,
                     (long long) (Prefill::bytes_needed(g, ss, chunk, src != nullptr) >> 20), (long long) (o.used >> 20));
    { int wd = 0; if (strata::rt::get_device(&wd) == strata::rt::Ok) warm_gemm_libraries(wd); else (void) strata::rt::last_error(); }
    pf_mark("init: warm_gemm_libraries (BLAS handles, workspaces)", tr_last);
    return true;
}

// Every device buffer of a chunk of T tokens, from the Alloc `alloc` (after the GEMM scratch and workspace): `init`
// once, and `relayout` for a request's own chunk.  The order is `bytes_needed`'s.
bool Prefill::carve(size_t T, void* alloc) {
    Impl& m = *impl_;
    Alloc& o = *static_cast<Alloc*>(alloc);
    const core::ModelGeometry& g = *m.g;
    core::SessionState& ss = *m.ss;
    bool ok = true;
    Alloc second;
    second.base = m.persistent;
    second.cap = m.resident_layout.bytes;
    const bool partial = second.base && T == size_t(m.persistent_rows);
    Alloc& stable = partial ? second : o;
    m.emb = stable.take<float>(T * N, ok); m.R = stable.take<float>(T * D, ok);
    // Zero-extra-VRAM R16 alias: lives in the lower half of m.R; conversion uses idle m.region once at l==1 and once after L-1.
    m.R16 = pf_r16() ? reinterpret_cast<uint16_t*>(m.R) : nullptr;
    m.Rb16 = nullptr;
    if (const auto& la = strata::kernels::loop_adapter(); la.loaded()) {
        m.R_anchor = o.take<float>(T * D, ok);
        m.R_mprev = o.take<float>(T * D, ok);
        m.R_m0 = la.needs_separate_m0() ? o.take<float>(T * D, ok) : (la.dual_coda ? nullptr : m.R_mprev);
        m.cd_omega = o.take<float>(T, ok);
    } else {
        m.R_anchor = m.R_mprev = m.R_m0 = m.cd_omega = nullptr;
    }
    m.xn = gr_unfused() ? o.take<float>(T * D, ok) : nullptr;   // F-1: not needed (gr_mix_r reads R)
    m.grs = o.take<float>(T * HC, ok);
    const bool hcr = m.slab || pf_hc_region();   // STRATA_PF_HC_REGION: xn16 / lo / lo16 / gated (and their _lo) are taken in the region
    if (!hcr) {
        m.xn16 = o.take<uint16_t>(T * (D + (hc_pad() ? XN_PAD : 0)), ok); m.lo = o.take<float>(T * LR, ok); m.lo16 = o.take<uint16_t>(T * LR, ok);
        m.gated = o.take<float>(T * D, ok);
    }
    m.inj = o.take<float>(T * HC, ok);
    m.inj_next = o.take<float>(T * HC, ok);
    m.mixed = stable.take<float>(T * N, ok); m.mixed_bf = stable.take<uint16_t>(T * N, ok);
    m.mixed_h = stable.take<uint16_t>(T * N, ok);
    // Embedding rows are dead after gr_broadcast on m.cs; subsequent half outputs use the same stream.
    m.bo = m.emb;
    if (!hcr && bf16x2_hc(m.f16_io)) { m.xn16_lo = o.take<uint16_t>(T * D, ok); m.lo16_lo = o.take<uint16_t>(T * LR, ok); }
    if (bf16x2(m.f16_io)) m.mixed_bf_lo = o.take<uint16_t>(T * N, ok);
    m.steps_dev = o.take<int32_t>(T * strata::kernels::kStepCount, ok);
    strata::kernels::QsaShapes s = core::qsa_shapes(g);
    m.cap = strata::kernels::qsa_selection_width(strata::kernels::kTopkMaxCells, s);
    m.max_blocks = strata::kernels::tilecert_qsa::align_max_blocks(
        ss.qsa_states[ss.qsa_primary()].max_cells, s.idx_block, tilecert_qsa_on());
    {
        // one region for the attention half's and the MoE half's scratch (see gdn_set_bytes)
        const bool fz = fused_layout(T, m.src != nullptr);
        m.fused_bufs = fz;
        const MoeBufs mb = moe_bufs(T, m.g->n_expert, fz, m.tail_req);
        const uint64_t region = std::max({gdn_set_bytes(T), qsa_set_bytes(T, m.cap, m.max_blocks, m.sel_batch,
                                                                           m.attn_batch, s), moe_set_bytes(T, m.g->n_expert, fz, m.tail_req),
                                           hcr ? hc_set_bytes(T, m.f16_io) : (uint64_t) 0});
        uint8_t* base = o.take<uint8_t>((size_t) region, ok);
        // No region: the sub-allocators below would each cudaMalloc their share (hundreds of MiB) on a card that has just
        // shown it has no room, and leave those buffers in `owned`. The failure is reported by the caller.
        if (base == nullptr) return false;
        m.region = base;
        m.region_bytes = region;
        Alloc a;
        a.base = base; a.cap = region; a.owned = &m.owned;
        if (pf_gdn_alias_on()) {
            m.z = a.take<float>(T * ZV, ok); m.ab = a.take<float>(T * 2 * HV, ok);
            m.gate = a.take<float>(T * HV, ok); m.beta = a.take<float>(T * HV, ok); m.hbuf = a.take<float>(T * C, ok);
            const auto ul = strata::core::pf_alias_gdn_union(T, C, ZV, ZV + (pf_pad() ? ZV_PAD : 0));
            uint8_t* u_gdn = a.take<uint8_t>((size_t) ul.union_bytes, ok);
            m.qkv = reinterpret_cast<float*>(u_gdn);
            m.y = u_gdn ? reinterpret_cast<float*>(u_gdn + ul.y_off) : nullptr;
            m.y_h = u_gdn ? reinterpret_cast<uint16_t*>(u_gdn + ul.y_h_off) : nullptr;
        } else {
            m.qkv = a.take<float>(T * C, ok); m.z = a.take<float>(T * ZV, ok); m.ab = a.take<float>(T * 2 * HV, ok);
            m.gate = a.take<float>(T * HV, ok); m.beta = a.take<float>(T * HV, ok); m.hbuf = a.take<float>(T * C, ok);
            m.y = a.take<float>(T * ZV, ok); m.y_h = a.take<uint16_t>(T * (ZV + (pf_pad() ? ZV_PAD : 0)), ok);
        }
        Alloc b;
        b.base = base; b.cap = region; b.owned = &m.owned;
        if (pf_qsa_alias_on()) {
            m.Qf = b.take<float>(T * kQFull, ok); m.q = b.take<float>(T * kQW, ok); m.attn = b.take<float>(T * ZV, ok);
            m.sel_ids = b.take<int32_t>(T * (size_t) m.cap, ok);
            const auto ul = strata::core::pf_alias_qsa_union(
                T, kKvW, kIdxK, kIdxQW, ZV + (pf_pad() ? ZV_PAD : 0),
                (uint64_t) m.sel_batch, (uint64_t) m.max_blocks, (uint64_t) m.attn_batch,
                strata::kernels::qsa_decode_attn_scratch_floats(m.cap, s));
            uint8_t* u_qsa = b.take<uint8_t>((size_t) ul.union_bytes, ok);
            m.Kc = u_qsa ? reinterpret_cast<float*>(u_qsa + ul.kc_off) : nullptr;
            m.Vc = u_qsa ? reinterpret_cast<float*>(u_qsa + ul.vc_off) : nullptr;
            m.idx_raw = u_qsa ? reinterpret_cast<float*>(u_qsa + ul.idx_raw_off) : nullptr;
            m.q_idx = u_qsa ? reinterpret_cast<float*>(u_qsa + ul.q_idx_off) : nullptr;
            m.sel_scores = u_qsa ? reinterpret_cast<float*>(u_qsa + ul.sel_scores_off) : nullptr;
            m.attn_h = u_qsa ? reinterpret_cast<uint16_t*>(u_qsa + ul.attn_h_off) : nullptr;
            m.attn_scratch = u_qsa ? reinterpret_cast<float*>(u_qsa + ul.attn_scratch_off) : nullptr;
        } else {
            m.Kc = b.take<float>(T * kKvW, ok); m.Vc = b.take<float>(T * kKvW, ok); m.Qf = b.take<float>(T * kQFull, ok);
            m.q = b.take<float>(T * kQW, ok); m.idx_raw = b.take<float>(T * kIdxK, ok); m.q_idx = b.take<float>(T * kIdxQW, ok);
            m.attn = b.take<float>(T * ZV, ok); m.attn_h = b.take<uint16_t>(T * (ZV + (pf_pad() ? ZV_PAD : 0)), ok);
            m.sel_ids = b.take<int32_t>(T * (size_t) m.cap, ok);
            m.sel_scores = b.take<float>((size_t) m.sel_batch * (size_t) m.max_blocks, ok);
            m.attn_scratch = b.take<float>((size_t) m.attn_batch * strata::kernels::qsa_decode_attn_scratch_floats(m.cap, s), ok);
        }
        Alloc c;
        c.base = base; c.cap = region; c.owned = &m.owned;
        m.logits = c.take<float>(T * m.g->n_expert, ok); m.w = c.take<float>(T * K, ok); m.ids = c.take<int32_t>(T * K, ok);
        m.slot_dev = c.take<int32_t>(T * K, ok); m.src_dev = c.take<int32_t>(T * K, ok);
        const MmqPlan& mp = mmq_plan();
        const size_t Tf = (size_t) strata::prefill::fp16_buf_tokens((int64_t) T, fz, stream_all_min());   // (the tail below the floor in a fused layout: fp16_rows_rule.hpp)
        m.Xs = fp16_bufs(mp) ? c.take<uint16_t>(Tf * K * N, ok) : nullptr;
        m.GU = c.take<float>(mb.gu, ok);
        m.Hh = fp16_bufs(mp) ? c.take<uint16_t>(Tf * K * kFF, ok) : nullptr;
        m.Dm = c.take<float>(T * K * N, ok);
        m.sgate = c.take<float>(T * kFF, ok); m.sup = c.take<float>(T * kFF, ok); m.sh_h = c.take<uint16_t>(T * kFF, ok);
        m.shared = c.take<float>(T * N, ok); m.sg = c.take<float>(T, ok);
        if (mp.any) {
            m.Xq = c.take<uint8_t>(mb.xq, ok);
            m.H = c.take<float>(mb.h, ok);
            m.H_bytes = mb.h * sizeof(float);
            m.Hq = c.take<uint8_t>(mb.hq, ok);
            m.Xscale = c.take<float>(T * K, ok); m.Hscale = c.take<float>(T * K, ok);
            m.grp_tail = c.take<float>(MMQ_GROUP * 4, ok);
            m.row_sd = c.take<float>(T * K, ok);
            // APR: the rotated expert input (only for Hadamard-folded packs)
            m.Xr = strata::kernels::cpu::hadamard_spec().any() ? c.take<float>(T * N, ok) : nullptr;
        }
        if (hcr) {   // STRATA_PF_HC_REGION: place lo/lo16/gated at region start and xn16 at region end (dead post-MoE
                     // tail m.Xq/m.H/m.Hq) so fused moe_combine+gr_write_norm_rs writes xn16 disjoint from Dm/w/slot_dev/shared/sg
            Alloc h;
            h.base = base; h.cap = region; h.owned = &m.owned;
            m.lo = h.take<float>(T * LR, ok);
            m.lo16 = h.take<uint16_t>(T * LR, ok);
            m.gated = h.take<float>(T * D, ok);
            if (bf16x2_hc(m.f16_io)) { m.xn16_lo = h.take<uint16_t>(T * D, ok); m.lo16_lo = h.take<uint16_t>(T * LR, ok); }
            const size_t xn16_elems = T * (D + (hc_pad() ? XN_PAD : 0));
            const size_t xn16_bytes = (xn16_elems * sizeof(uint16_t) + 255) & ~(size_t) 255;
            const size_t end_al = (size_t) region & ~(size_t) 255;
            if (end_al >= h.used + xn16_bytes) {
                m.xn16 = reinterpret_cast<uint16_t*>(base + end_al - xn16_bytes);
            } else {
                m.xn16 = h.take<uint16_t>(xn16_elems, ok);
            }
        }
        if (base == nullptr) ok = false;
    }
    for (int i = 0; i < DQ; ++i) { m.dq_gu[i] = o.take<uint16_t>(kFF2 * kEmbd, ok); m.dq_d[i] = o.take<uint16_t>(kEmbd * kFF, ok); }
    if (mmq_plan().any) {
        const MmqPlan& mp = mmq_plan();
        const size_t ids_rows = mmq_ids_rows(T);
        if (ids_rows == 0) ok = false;
        m.ids_identity = o.take<int32_t>(ids_rows, ok);   // (its over-read slack: mmq_ids_rows)
        m.bounds_dev = o.take<int32_t>(bounds_ints(m.g->n_expert), ok);
        m.grp_gu = o.take<uint8_t>(MMQ_GROUP * mp.gu_max + MMQ_TAIL, ok);
        m.grp_d = o.take<uint8_t>(MMQ_GROUP * mp.d_max + MMQ_TAIL, ok);
        if (ws::mode() != 0) {   // STRATA_MMQ_WS: the offsets and chunks (bytes_needed_impl takes the same)
            m.xoff_dev = o.take<int64_t>((size_t) m.g->n_expert, ok);
            m.ws_chunks = (ws::Chunk*) o.take<int32_t>(4 * ws::max_chunks((int64_t) T * K, m.g->n_expert), ok);
        }
        // (written at every run's start, not here: when serving, these are live expert-cache slots until a request
        // lends them - a write now would corrupt a resident expert)
        if (!m.mmq_ctx) m.mmq_ctx = std::make_unique<mmq::Context>();
    } else if (i8_wants_identity()) {
        const size_t ids_rows = mmq_ids_rows(T);
        if (ids_rows == 0) ok = false;
        m.ids_identity = o.take<int32_t>(ids_rows, ok);   // OWN-I8: the identity row table of the int8 groups (no MMQ buffers in this layout)
    }
    m.ring = m.slab ? std::min(STAGE_GRP, ring_slots(T)) : ring_slots(T);
    const int nstage = m.slab ? STAGE_GRP : stage_slots(T);   // the staged walk may use STAGE_GRP of them
    m.ring_rule = m.ring;    // the rule's ring: inside the region, because the loan was sized for it
    m.ring_room = 0;         // THE PROMPT ROOM's slots on top of it (set_ring_room), the lender's own bytes
    m.ring_room_at = nstage; // the room starts past the layout's staging buffers (stage_slots(T) of them)
    // THE PROMPT ROOM (set_ring_room + set_ring_room_base): another device user's bytes - the MTP drafter's 512
    // routed experts, which only the decode reads - pointed at as so many more ring slots for one prompt.  The slots
    // ARE those bytes: nothing is allocated, nothing is owned, nothing spills, and the last layout of this path
    // keeps them, so a prompt takes them by moving `m.ring` alone (set_ring_room_active) and the lender's own bytes
    // are never left out of VRAM.  Never past ring_cap() (`copied`/`used` exist for i < ring_cap(), and the arrays
    // are RING_MAX) and never past what the lender said it has (one slot is one max_blob).
    if (ring_room_ > 0 && m.ring > STAGE && ring_room_base_ != nullptr) {
        const int64_t cap = std::min<int64_t>((int64_t) ring_cap() - m.ring_room_at,
                                              (int64_t) (ring_room_bytes_ / (uint64_t) MAXBLOB()));
        const int64_t room = std::min<int64_t>((int64_t) ring_room_, cap);
        if (room > 0) {
            m.ring_room = (int) room;
            if (ring_room_active_) m.ring = m.ring_room_at + (int) room;   // the room is this prompt's: the ring counts it
        }
    }
    const uint64_t ws_pre_hi = o.used;
    uint64_t ring_borrow_off = o.used;
    int ring_borrow_count = 0;
    if (o.base == nullptr && nstage > 0) {
        // OWNED buffers: the ring in ONE allocation.  384 separate 2.7 MiB cudaMallocs each round up to a 2 MiB page
        // (~1.3 MiB a slot, ~0.5 GiB in all) that no count ever saw.  A borrowed region keeps its per-slot layout (and
        // so its price, `bytes_needed`: the loans' slot counts do not move).
        uint8_t* ring_base = o.take<uint8_t>((size_t) nstage * (size_t) MAXBLOB(), ok);
        for (int i = 0; ok && i < nstage; ++i) {
            m.stage_dev[i] = ring_base + (size_t) i * (size_t) MAXBLOB();
            m.stage_live[i] = false;
            m.used_of[i] = i;
        }
    } else {
        ring_borrow_off = o.used;
        for (int i = 0; i < nstage; ++i) {
            Alloc& ring = partial && i < m.resident_layout.ring ? second : o;
            m.stage_dev[i] = ring.take<uint8_t>((size_t) MAXBLOB(), ok);
            m.stage_live[i] = false;                        // a new buffer: nothing of an earlier layout to wait for
            m.used_of[i] = i;
        }
        ring_borrow_count = (!partial && m.borrowed && !m.borrow_spill && m.slab == nullptr) ? nstage : 0;
    }
    const uint64_t post_ring_lo = o.used;
    if (m.ring_room > 0) {   // THE PROMPT ROOM's slots: the lender's bytes, at the lender's address, taken from nobody
        for (int i = m.ring_room_at; i < m.ring_room_at + m.ring_room; ++i) {
            m.stage_dev[i] = (uint8_t*) ring_room_base_ + (size_t) (i - m.ring_room_at) * (size_t) MAXBLOB();
            m.stage_live[i] = false;                        // the lender's bytes are live experts, not a staged blob
            m.used_of[i] = i;
        }
    }
    m.ple_emb = strata::core::pf_alias_ple_enabled(strata::core::pf_alias_enabled()) ? m.bo : o.take<float>(T * N, ok);
    m.ple_norm = o.take<float>((size_t) strata::kernels::NG_HC_DIM, ok);
    take_stage(o, ss, s, m.stage, ok);
    if (partial && second.used != second.cap) return false;
    if (ok && m.borrowed && !m.borrow_spill && !partial && m.slab == nullptr && !o.spilled && o.base != nullptr) {
        const uint64_t slot_stride = residency::charge((uint64_t) MAXBLOB());
        m.pp_tracker.configure(o.cap, 0, ws_pre_hi, post_ring_lo, o.used, ring_borrow_off, slot_stride, ring_borrow_count);
    } else if (m.borrowed) {
        m.pp_tracker.mark_all_dirty();
    }
    m.T = (int64_t) T;
    m.group_cap = pf_group_scratch() && !m.fused_bufs ? group_cap_rows(T, m.g->n_expert) : 0;
    if (m.group_cap > 0 || hcr || strata::core::pf_alias_enabled()) {   // activation evidence: once per layout (a chunk size), what the switches took
        std::fprintf(stderr, "strata prefill: chunk %zu tokens:%s%s%s\n", T,
                     m.group_cap > 0 ? (" STRATA_PF_GROUP_SCRATCH on (GU/H/Hq hold " + std::to_string(m.group_cap) + " rows, not " +
                                        std::to_string((long long) (T * K)) + ");").c_str() : "",
                     hcr ? " STRATA_PF_HC_REGION on (the hyper-connection read's scratch is in the shared region);" : "",
                     strata::core::pf_alias_enabled() ? " STRATA_PF_ALIAS=1 on (0-ULP GDN/QSA/PLE aliasing + geometry GEMM scratch);" : "");
    }
    return ok;
}

uint64_t Prefill::prepare_residency(int64_t chunk,execution::ExecutionBudget budget) {
    Impl& m = *impl_;
    if (!m.borrowed || m.borrow_spill || chunk < 16384 || chunk > m.T_max ||
        !ring_bytes_on() || !m.src || ring_room_base_) return 0;
    size_t before = 0, after = 0, total = 0;
    if (strata::rt::memory_info(&before, &total) != strata::rt::Ok) return 0;
    if (m.persistent) return before>=budget.reserved_bytes && chunk==m.persistent_rows ? m.resident_layout.bytes : 0;
    budget.available_bytes=std::min(budget.available_bytes,before);
    const auto plan = residency::plan(budget, chunk, N, D, stage_slots(chunk), MAXBLOB());
    if (!plan.bytes) return 0;
    void* buf = nullptr;
    if (strata::rt::malloc(&buf, plan.bytes) != strata::rt::Ok) {
        (void)strata::rt::last_error();
        return 0;
    }
    if (strata::rt::memory_info(&after, &total) != strata::rt::Ok || after < budget.reserved_bytes) {
        strata::rt::free(buf);
        return 0;
    }
    m.owned.push_back(buf);
    m.persistent = static_cast<uint8_t*>(buf);
    m.persistent_rows = chunk;
    m.resident_layout = plan;
    std::fprintf(stderr, "prefill residency: before=%zu after=%zu owned=%llu ring=%d stages=%d chunk=%lld\n",
                 before, after, (unsigned long long)plan.bytes, plan.ring, stage_slots(chunk), (long long)chunk);
    return plan.bytes;
}

bool Prefill::relayout(int64_t chunk, void* borrow, uint64_t borrow_bytes, std::string& err, int64_t tail) {
    Impl& m = *impl_;
    m.tail_req = tail;   // read by carve (a failure leaves the layout unusable as before; the caller ends the request)
    if (m.borrow_spill) {
        err = "prefill: a hybrid borrowed/owned layout cannot be changed between requests";
        return false;
    }
    if (!m.borrowed || borrow == nullptr || chunk <= 0 || chunk > m.T_max) {
        err = "prefill: relayout needs borrowed buffers and a chunk of at most " + std::to_string(m.T_max);
        return false;
    }
    if (strata::rt::stream_sync(m.cs) != strata::rt::Ok || strata::rt::stream_sync(m.copy) != strata::rt::Ok ||
        (m.kv_copy && strata::rt::stream_sync(m.kv_copy) != strata::rt::Ok)) {
        err = "prefill: relayout: the stream failed";
        return false;
    }
    bool ok = true;
    Alloc o;
    o.base = (uint8_t*) borrow;
    o.cap = borrow_bytes;
    o.owned = &m.owned;
    const int64_t gse = pf_gemm_scratch_elems();
    uint16_t* gs = o.take<uint16_t>((size_t) gse, ok);
    void* ws = o.take<uint8_t>(GEMM_WS, ok);
    uint16_t* gs2 = gemm_dequant_side() ? o.take<uint16_t>((size_t) gse, ok) : nullptr;   // STRATA_DEQUANT_SIDE
    if (ok) m.gemm.rebind(gs, gse, ws, GEMM_WS);
    if (ok) { std::string side_err; if (!m.gemm.set_dequant_side(gs2, side_err)) std::fprintf(stderr, "prefill: STRATA_DEQUANT_SIDE=1 not taken (%s): the dense weights are dequantized in front of their GEMMs\n", side_err.c_str()); }
    if (!ok || !carve((size_t) chunk, &o)) {
        size_t fb = 0, tb = 0;
        strata::rt::memory_info(&fb, &tb);
        (void) strata::rt::last_error();
        err = "prefill: device buffers for a chunk of " + std::to_string(chunk) + " tokens do not fit (" +
              std::to_string(fb >> 20) + " of " + std::to_string(tb >> 20) + " MiB free at the failure; " +
              std::to_string(o.used >> 20) + " MiB taken, the failing buffer wanted " +
              std::to_string(o.failed_bytes >> 20) + " MiB)";
        return false;
    }
    m.borrow_base = (uint8_t*) borrow;
    m.borrow_cap = borrow_bytes;
    m.borrow_used = o.used;
    return true;
}


}  // namespace strata::prefill
