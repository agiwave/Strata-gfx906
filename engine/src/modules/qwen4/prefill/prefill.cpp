// src/prefill/prefill.cpp - see include/strata/prefill/prefill.hpp.
#include "prefill_internal.hpp"

namespace strata::prefill {


Prefill::Prefill() : impl_(new Impl) {}
Prefill::~Prefill() {
    clear_taps();
    release();
}

bool Prefill::reserve_taps(const std::vector<int>& layers, int64_t cap_rows, int64_t n_embd, std::string& err, bool block_input) {
    tap_layers_ = layers;
    tap_cap_ = cap_rows;
    tap_block_ = block_input;
    if (tap_dev_ != nullptr) return true;
    const auto style = block_input ? core::tap_plan::Style::BlockInput : core::tap_plan::Style::Output;
    size_t mine = 0;   // a layer split's stage keeps the taps of the layers it runs (the others arrive from the other stages)
    if (impl_ && impl_->g) {
        const int nl = (int) impl_->g->n_layers;
        mine = core::tap_plan::stage_layers(layers, style, (int) stage_lb_, (int) (stage_le_ < 0 ? nl : stage_le_), nl).size();
    } else {
        for (int r : layers) {
            const int l = core::tap_plan::layer_of(r, style);
            if (l >= stage_lb_ && (stage_le_ < 0 || l < stage_le_)) ++mine;
        }
    }
    if (mine == 0) return true;
    if (strata::rt::malloc((void**) &tap_dev_, (size_t) cap_rows * mine * (size_t) n_embd * 4) != strata::rt::Ok) {
        (void) strata::rt::last_error();
        tap_dev_ = nullptr;
        err = "the prompt staging of the DFlash2 taps does not fit in VRAM";
        return false;
    }
    return true;
}

void Prefill::clear_taps() {
    if (tap_dev_ != nullptr) {
        strata::rt::free(tap_dev_);
        tap_dev_ = nullptr;
    }
    if (tap_land_dev_ != nullptr) {
        strata::rt::free(tap_land_dev_);
        tap_land_dev_ = nullptr;
    }
    tap_land_cap_ = 0;
    tap_land_end_ = 0;
    tap_land_stride_ = 0;
    tap_block_ = false;
    tap_layers_.clear();
    on_taps = nullptr;
    on_landmark_taps = nullptr;
}

void Prefill::set_compute_stream(void* stream, void* side_stream) {
    if (impl_ == nullptr) return;
    impl_->cs = (strata::rt::Stream) stream;
    impl_->gemm.set_stream(stream, side_stream);
}

void Prefill::reset() {
    release();
    impl_.reset(new Impl);
    stats_ = PrefillStats{};
}

void Prefill::release() {
    if (!impl_) return;
    impl_->hand_worker.reset();   // idle here (run drains the chain before it returns); joins its thread
    if (impl_->cs) strata::rt::stream_sync(impl_->cs);
    if (impl_->copy) strata::rt::stream_sync(impl_->copy);
    if (impl_->kv_copy) strata::rt::stream_sync(impl_->kv_copy);
    if (impl_->ple_copy) (void) strata::rt::stream_sync(impl_->ple_copy);
    for (int i = 0; i < RING_MAX; ++i) {
        if (impl_->copied[i]) strata::rt::event_destroy(impl_->copied[i]);
        if (impl_->used[i]) strata::rt::event_destroy(impl_->used[i]);
    }
    for (int b = 0; b < 2; ++b) {
        if (impl_->hand[b]) strata::rt::free_host(impl_->hand[b]);
        if (impl_->hand_mp[b]) strata::rt::free_host(impl_->hand_mp[b]);
        if (impl_->hand_done[b]) strata::rt::event_destroy(impl_->hand_done[b]);
        for (strata::rt::Event& e : impl_->hand_ev[b])
            if (e) strata::rt::event_destroy(e);
        if (impl_->ple_copied[b]) strata::rt::event_destroy(impl_->ple_copied[b]);
        if (impl_->ple_emb_host[b] && impl_->ple_pageable[b].empty()) strata::rt::free_host(impl_->ple_emb_host[b]);
        if (b == 0 && impl_->ple_raw_dev) { (void) strata::rt::free(impl_->ple_raw_dev); impl_->ple_raw_dev = nullptr; impl_->ple_raw_row_cap = 0; }
    }
    if (impl_->p2p_ev) strata::rt::event_destroy(impl_->p2p_ev);
    if (impl_->copy) strata::rt::stream_destroy(impl_->copy);
    if (impl_->fr_xq) strata::rt::free(impl_->fr_xq);
    if (impl_->fr_rec) strata::rt::free(impl_->fr_rec);
    if (impl_->fr_scr) strata::rt::free(impl_->fr_scr);
    if (impl_->i8_rec) strata::rt::free(impl_->i8_rec);
    if (impl_->kv_copy) strata::rt::stream_destroy(impl_->kv_copy);
    if (impl_->ple_copy) (void) strata::rt::stream_destroy(impl_->ple_copy);
    if (impl_->ple_raw_free) (void) strata::rt::event_destroy(impl_->ple_raw_free);
    if (impl_->kv_released) strata::rt::event_destroy(impl_->kv_released);
    if (impl_->kv_ready) strata::rt::event_destroy(impl_->kv_ready);
    for (int i = 0; i < Impl::EX_STREAMS; ++i) {
        if (impl_->ex_stream[i]) (void) strata::rt::stream_sync(impl_->ex_stream[i]);
        if (impl_->ex_blas[i]) Gemm::destroy_f16_handle(impl_->ex_blas[i]);
        if (impl_->ex_done[i]) (void) strata::rt::event_destroy(impl_->ex_done[i]);
        if (impl_->ex_stream[i]) (void) strata::rt::stream_destroy(impl_->ex_stream[i]);
        if (impl_->ex_dq_gu[i]) (void) strata::rt::free(impl_->ex_dq_gu[i]);
        if (impl_->ex_dq_d[i]) (void) strata::rt::free(impl_->ex_dq_d[i]);
    }
    if (impl_->ex_start) (void) strata::rt::event_destroy(impl_->ex_start);
    if (impl_->grp_host) strata::rt::free_host(impl_->grp_host);
    if (impl_->lm.dev) strata::rt::free(impl_->lm.dev);
    if (impl_->lm.R_host) strata::rt::free_host(impl_->lm.R_host);
    if (impl_->lm.tab_host) strata::rt::free_host(impl_->lm.tab_host);
    if (impl_->lm.idsw_host) strata::rt::free_host(impl_->lm.idsw_host);
    for (int b = 0; b < 2; ++b)
        for (strata::rt::Event e : {impl_->lm.ev_in[b], impl_->lm.ev_done[b], impl_->lm.ev_out[b]})
            if (e) strata::rt::event_destroy(e);
    impl_->steps_up.release();
    impl_->tok_up.release();
    impl_->up_ring.release();
    if (impl_->cpu_x_stream) { (void) strata::rt::stream_sync(impl_->cpu_x_stream); (void) strata::rt::stream_destroy(impl_->cpu_x_stream); }
    if (impl_->cpu_x_ready) (void) strata::rt::event_destroy(impl_->cpu_x_ready);
    if (impl_->cpu_x_done) (void) strata::rt::event_destroy(impl_->cpu_x_done);
    for (float* p : {impl_->cpu_x, impl_->cpu_rows, impl_->cpu_ones})
        if (p) strata::rt::free_host(p);
    for (strata::rt::Event e : impl_->cpu_ev)
        if (e) strata::rt::event_destroy(e);
    for (strata::rt::Event e : impl_->cpu_wall)
        if (e) strata::rt::event_destroy(e);
    for (void* p : impl_->owned) strata::rt::free(p);
}

int64_t Prefill::chunk() const { return impl_->T; }
int64_t Prefill::layout_tail() const { return impl_->tail_req; }
int64_t Prefill::tail_room() const {
    const Impl& m = *impl_;
    if (!m.fused_bufs) return std::numeric_limits<int64_t>::max();   // MMQ-sized buffers: any chunk the layout has
    const int64_t d = std::max<int64_t>(stream_all_min() - 1, 0);
    return m.tail_req >= 0 ? std::min(m.tail_req, d) : d;
}
bool Prefill::tail_matters(int64_t chunk, bool src) { return chunk > 0 && fused_layout((size_t) chunk, src); }

void Prefill::set_ring_room_active(bool on) {
    ring_room_active_ = on;
    Impl& m = *impl_;
    // the slots' own pointers do not move: the room is taken and given back by the ring's count alone
    if (m.ring_room > 0) m.ring = on ? m.ring_room_at + m.ring_room : m.ring_rule;
}

bool Prefill::idle(std::string& err) {
    Impl& m = *impl_;
    if ((m.cs && strata::rt::stream_sync(m.cs) != strata::rt::Ok) ||
        (m.copy && strata::rt::stream_sync(m.copy) != strata::rt::Ok) ||
        (m.kv_copy && strata::rt::stream_sync(m.kv_copy) != strata::rt::Ok)) {
        (void) strata::rt::last_error();
        err = "prefill: the prompt path's streams failed";
        return false;
    }
    return true;
}

bool Prefill::borrow_slot_touched(uint64_t rel_lo, uint64_t rel_hi) const {
    return impl_ ? impl_->pp_tracker.slot_touched(rel_lo, rel_hi) : true;
}

void Prefill::reset_borrow_tracking() {
    if (impl_) impl_->pp_tracker.reset_dirty();
}

int Prefill::pp_stg_used_hi() const {
    return impl_ ? impl_->pp_tracker.stg_used_hi() : 0;
}

bool Prefill::set_session(core::SessionState* ss, std::string& err) {
    Impl& m = *impl_;
    if (ss == nullptr || ss->meta_only) {
        err = "prefill: set_session requires a real (non-metadata) SessionState";
        return false;
    }
    if (m.ss != nullptr) {
        if (ss->layer_lo != m.ss->layer_lo || ss->layer_hi != m.ss->layer_hi ||
            ss->max_cells != m.ss->max_cells || ss->k != m.ss->k ||
            ss->gdn_ord0 != m.ss->gdn_ord0 || ss->qsa_ord0 != m.ss->qsa_ord0) {
            err = "prefill: set_session target does not match stage geometry or context";
            return false;
        }
    }
    m.ss = ss;
    return true;
}

bool Prefill::draft_kv(core::MtpDrafter& mtp, const float* R_rows, const int32_t* next_tokens, int64_t n, int64_t cell0,
                       std::string& err, const char** why) {
    Impl& m = *impl_;
    const core::OnDevice on_device(m.device);   // the stage's own GPU current (a layer split's drafter: the last stage)
    auto decline = [&](const char* reason) { if (why != nullptr) *why = reason; return false; };
    static const bool off = [] { const char* v = std::getenv("STRATA_MTP_BATCH"); return v != nullptr && v[0] == '0'; }();
    // A ring (KV streaming: the drafter's window, page p in slot p % n_slots over a host copy) takes the same appends
    // with its own page table and host copy, as a streamed main layer does; the cells written are those the window can
    // still reach (r0 below), which the ring holds, so no two of them share a slot.  STRATA_MTP_BATCH_RING=0: the
    // drafter's own pass for a ring (the A/B).
    static const bool ring_ok = [] { const char* v = std::getenv("STRATA_MTP_BATCH_RING"); return v == nullptr || v[0] != '0'; }();
    core::QsaState& st = mtp.kv_state_rw();
    if (!mtp.has_kv()) return decline("the drafter owns shared weights only (no private K/V)");
    if (off) return decline("STRATA_MTP_BATCH=0");
    if (n <= 0 || m.g == nullptr || m.region == nullptr) return decline("no prompt scratch region on this path");
    if (st.kv_mode != 0 && !(st.kv_mode == 2 && ring_ok))
        return decline(st.kv_mode == 2 ? "the drafter's K/V is a ring and STRATA_MTP_BATCH_RING=0" : "the drafter's K/V mode is not paged/ring");
    if (st.kv_hybrid) return decline("the drafter's K/V is hybrid (kv_hybrid)");
    if (mtp.device() != m.device) return decline("the drafter is on another device than this prefill path");
    const auto t0 = Clock::now();
    const core::ModelGeometry& g = *m.g;
    const int64_t Nn = g.n_embd, HCN = g.hc * g.n_embd, KV = g.n_head_kv * g.head_dim;
    constexpr int kQ8_0 = 8;   // GGML_TYPE_Q8_0
    const float* w_ne = mtp.tensor_f32("pre_fc_norm_embedding.weight");
    const void* w_fe = mtp.tensor_q8("fc_embedding.weight");
    const float* w_nh = mtp.tensor_f32("pre_fc_norm_hidden.weight");
    const void* w_fh = mtp.tensor_q8("fc_hidden.weight");
    const float* w_hn = mtp.tensor_f32("attn_hyper_connection.hc_norm.weight");
    const uint16_t* w_dn = mtp.tensor_bf16("attn_hyper_connection.input_mix_weight_down.weight");
    const uint16_t* w_up = mtp.tensor_bf16("attn_hyper_connection.input_mix_weight_up.weight");
    const void* w_k = mtp.tensor_q8("self_attn.k_proj.weight");
    const void* w_v = mtp.tensor_q8("self_attn.v_proj.weight");
    const float* w_kn = mtp.tensor_f32("self_attn.k_norm.weight");
    if (!w_ne || !w_fe || !w_nh || !w_fh || !w_hn || !w_dn || !w_up || !w_k || !w_v || !w_kn)
        return decline("a drafter tensor is missing (Q8_0 projections / norms)");
    const core::NativeEmbed* nemb = core::native_embed();
    const core::WeightRef* wemb = nemb ? nullptr : m.wt->find("token_embd.weight");
    if (!nemb && (wemb == nullptr || wemb->codebook_iq4nl || wemb->ne0 != g.n_embd || wemb->group_elems <= 0 ||
                  (wemb->code_bits != 2 && wemb->code_bits != 4 && wemb->code_bits != 8)))
        return decline("the token embedding is not gatherable on this path");
    // the cells the drafter's window can still reach
    mtp.note_prefill_tokens(next_tokens, n, cell0);
    const int64_t r0 = std::max<int64_t>(0, mtp.first_needed() - cell0);
    if (r0 >= n) {
        if (st.shared_kv && n > 0) {
            if (!mtp.idle(err)) return false;
            if (!core::shared_kv_prepare_write(*st.shared_kv, cell0, n, m.cs, err)) return false;
            if (strata::rt::stream_sync(m.cs) != strata::rt::Ok) {
                err = std::string("prefill: the draft layer's shared KV upload: ") +
                      strata::rt::error_string(strata::rt::last_error());
                return false;
            }
        }
        return true;
    }
    // per row: emb/e2 (N), en16 (N half), hn/h2/Rm/gated (HCN), hn16/xn16 (HCN half), lo (LR) + lo16, grs, mixed (N) +
    // mixed_h, K and V (KV each), the token id
    // E-9: the drafter's Q8_0 matrices through FP16 GEMMs (Gemm::native: dequantize + cuBLAS / hipBLAS), our own code
    // instead of llama.cpp's MMQ.  Measured on an RTX PRO 5000 (IQ3_S, 5 rounds, 20 decode prompts of five classes, lane
    // P4-FALLBACK 11-11): the same tokens in 100 of 100 requests, prompt time 1.001 of MMQ's form, decode 0.993-1.000 by
    // class, acceptance 0.7447 against 0.7470.  STRATA_MTP_BATCH_F16=0: the Q8_1 x Q8_0 MMQ form (as the drafter's own
    // integer dot products, mmvq), kept until MMQ leaves the build.
    static const bool f16_only = [] { const char* v = std::getenv("STRATA_MTP_BATCH_F16"); return v == nullptr || v[0] != '0'; }();
    const bool q8 = !f16_only && mmq::built() && mmq::fits(kQ8_0, Nn) && mmq::fits(kQ8_0, KV);   // #420
    const uint64_t per_row = 4 * (2 * Nn + 4 * HCN + LR + HC + Nn + 2 * KV + 1) + 2 * (Nn + 2 * HCN + LR + Nn) + 64 +
                             (q8 ? (uint64_t) mmq::q8_bytes(g.hc, Nn) + 8 * g.hc : 0);   // (8 * hc: the row table twice, see its margin below)
    int64_t B = std::min<int64_t>(n - r0, (int64_t) (m.region_bytes / per_row) & ~(int64_t) 63);
    if (st.kv_mode == 2)   // a ring: one batch's cells must not share a slot (a batch can straddle one page more)
        B = std::min<int64_t>(B, ((st.n_slots - 1) * strata::kernels::qsa_real_shapes().page_size) & ~(int64_t) 63);
    if (const int64_t cap = ple_batch_cap(); cap > 0) {
        ple_batch_cap_log_once(cap);
        B = draft_kv_batch_size(B, cap);
    }
    if (B < 64) return decline("too little scratch for a 64-row batch");
    uint8_t* q = m.region;
    auto carve = [&](size_t bytes) { void* p = q; q += (bytes + 255) & ~(size_t) 255; return p; };
    float* emb = (float*) carve((size_t) B * Nn * 4);
    float* e2 = (float*) carve((size_t) B * Nn * 4);
    uint16_t* en16 = (uint16_t*) carve((size_t) B * Nn * 2);
    float* hn = (float*) carve((size_t) B * HCN * 4);
    float* h2 = (float*) carve((size_t) B * HCN * 4);
    float* Rm = (float*) carve((size_t) B * HCN * 4);
    float* gated = (float*) carve((size_t) B * HCN * 4);
    uint16_t* hn16 = (uint16_t*) carve((size_t) B * HCN * 2);
    uint16_t* xn16 = (uint16_t*) carve((size_t) B * HCN * 2);
    float* lo = (float*) carve((size_t) B * LR * 4);
    uint16_t* lo16 = (uint16_t*) carve((size_t) B * LR * 2);
    float* grs = (float*) carve((size_t) B * HC * 4);
    float* mixed = (float*) carve((size_t) B * Nn * 4);
    uint16_t* mixed_h = (uint16_t*) carve((size_t) B * Nn * 2);
    float* Kc = (float*) carve((size_t) B * KV * 4);
    float* Vc = (float*) carve((size_t) B * KV * 4);
    int32_t* tok = (int32_t*) carve((size_t) B * 4);
    void* xq = q8 ? carve(mmq::q8_bytes(B * g.hc, Nn)) : nullptr;
    // The row table is read past its end by llama.cpp's MMQ (a whole J-column tile from the start of each tile; the stream-k fixup up to roundup(max_rows, J)
    // from the expert's first row; J up to 128): rows + the margin of mmq_ids_margin.hpp, max_rows <= B * hc (one expert, p.n = 1), the identity over all of it.
    const uint64_t ids_rows = q8 ? mmq::mmq_ids_table_rows((uint64_t) (B * g.hc), (uint64_t) (B * g.hc)) : 0;
    int32_t* ident = q8 ? (int32_t*) carve((size_t) ids_rows * 4) : nullptr;
    int32_t* bnd = q8 ? (int32_t*) carve(16) : nullptr;
    if ((uint64_t) (q - m.region) > m.region_bytes) return decline("the batch buffers do not fit the scratch region");
    static const bool timing = strata::core::env_flag_is_1(std::getenv("STRATA_DRAFT_TIMING"));   // debug: where this pass's time goes
    if (timing) strata::rt::stream_sync(m.cs);
    const auto ti0 = Clock::now();
    if (!mtp.idle(err)) return false;   // the drafter's own stream (its graph uploads) before this writes its K/V
    if (st.shared_kv && n > 0 && !core::shared_kv_prepare_write(*st.shared_kv, cell0, n, m.cs, err)) return false;
    const double ms_idle = ms_since(ti0);
    const auto tl0 = Clock::now();
    strata::kernels::QsaShapes s = core::qsa_shapes(g);
    std::vector<int32_t> tk((size_t) B);
    if (q8) {
        if (!m.mmq_ctx) m.mmq_ctx = std::make_unique<mmq::Context>();
        mmq::iota(ident, (int64_t) ids_rows, m.cs);
    }
    // y[rows, n_out] = x[rows, k] . w^T for a Q8_0 matrix: MMQ from the FP32 rows (bounds slot 0: rows, 1: rows*hc)
    auto proj = [&](const float* x, const uint16_t* x16, const void* w, float* y, int64_t rows, int64_t n_out,
                    int64_t k, int slot) {
        if (!q8) { m.gemm.native(x16, kQ8_0, w, y, rows, n_out, k); return; }
        mmq::quantize(x, nullptr, xq, kQ8_0, k, k, rows, m.cs);
        mmq::Product p;
        p.w = w; p.type = kQ8_0; p.w_rows = n_out; p.w_cols = k; p.expert_bytes = mmq::matrix_bytes(kQ8_0, n_out, k);
        p.n = 1; p.xq = xq; p.bounds = bnd + 2 * slot; p.ids = ident; p.total_rows = rows; p.max_rows = rows;
        p.dst = y; p.ld_dst = n_out;
        m.mmq_ctx->run(p, m.cs);
    };
    for (int64_t b0 = r0; b0 < n; b0 += B) {
        const int64_t nb = std::min(B, n - b0), c0 = cell0 + b0;
        for (int64_t i = 0; i < nb; ++i) tk[(size_t) i] = next_tokens[b0 + i];
        const int32_t bh[4] = {0, (int32_t) nb, 0, (int32_t) (nb * g.hc)};
        // #1996: bh is on this stack and tk is refilled every pass: both go up through pinned slots
        if (q8 && m.up_ring.h2d(bnd, bh, sizeof bh, m.cs) != strata::rt::Ok) {
            err = "prefill: the draft bounds' upload failed";
            return false;
        }
        if (m.up_ring.h2d(tok, tk.data(), (size_t) nb * 4, m.cs) != strata::rt::Ok) {
            err = "prefill: the draft tokens' upload failed";
            return false;
        }
        // the input branches: the next token's embedding, and this cell's final residual rows
        if (nemb) {
            nemb->gather_dev(tok, nb, emb, m.cs);
        } else {
            const auto* codes = (const uint8_t*) wemb->data;
            const auto* scales = (const float*) (codes + wemb->codes_bytes);
            const auto* offsets = wemb->has_offset ? (const float*) (codes + wemb->codes_bytes + wemb->scales_bytes)
                                                   : nullptr;
            strata::kernels::embedding_gather_dev(codes, scales, offsets, tok, (int) nb, wemb->ne0, wemb->code_bits,
                                                  wemb->code_bias, wemb->group_elems,
                                                  (uint64_t) (wemb->ne0 / (8 / wemb->code_bits)),
                                                  (uint64_t) (wemb->ne0 / wemb->group_elems), emb, m.cs);
        }
        rms_rows(emb, w_ne, nb, Nn, Nn, EPS, m.cs);
        if (!q8) to_f16(emb, en16, nb * Nn, m.cs);
        proj(emb, en16, w_fe, e2, nb, Nn, Nn, 0);
        strata::rt::memcpy_async(hn, R_rows + (size_t) b0 * HCN, (size_t) nb * HCN * 4, strata::rt::CopyDeviceToDevice, m.cs);
        if (mtp.hnorm_per_stream())   // --mtp-hnorm stream: as the drafter's own pass (mtp.cpp)
            strata::kernels::native_qsa_rms_norm_grouped(hn, w_nh, hn, (int) Nn, (int) g.hc, (int) (nb * g.hc), EPS, m.cs);
        else
            rms_rows(hn, w_nh, nb, HCN, HCN, EPS, m.cs);
        if (!q8) to_f16(hn, hn16, nb * HCN, m.cs);
        proj(hn, hn16, w_fh, h2, nb * g.hc, Nn, Nn, 1);   // every stream through fc_hidden
        strata::kernels::add_streams_broadcast(h2, e2, Rm, Nn, (int) g.hc, (int) nb, m.cs);
        // the attention hyper-connection's read (its mixed input only: this pass writes nothing back)
        gr_norm_rs(Rm, w_hn, EPS, grs, xn16, nb, m.cs);
        m.gemm.bf16(xn16, w_dn, lo, nb, LR, HCN);
        gr_silu(lo, lo16, nb, m.cs);
        m.gemm.bf16(lo16, w_up, gated, nb, HCN, LR);
        gr_mix_r(Rm, grs, w_hn, gated, mixed, nullptr, nb, m.cs, mixed_h);
        // K and V into the drafter's cache, as the prompt path's QSA layers append theirs
        proj(mixed, mixed_h, w_k, Kc, nb, KV, Nn, 0);
        proj(mixed, mixed_h, w_v, Vc, nb, KV, Nn, 0);
        rms_rows(Kc, w_kn, nb * g.n_head_kv, g.head_dim, g.head_dim, EPS, m.cs);
        rope(Kc, nb, g.n_head_kv, g.head_dim, KV, c0, strata::kernels::rope_scaling(), m.cs);
        if (st.kv_rot) {   // rotated as the drafter's own decode stores them (mtp.cpp)
            strata::kernels::fwht256_inplace_cuda(Kc, nb * g.n_head_kv, m.cs);
            strata::kernels::fwht256_inplace_cuda(Vc, nb * g.n_head_kv, m.cs);
        }
        if (st.kv_q4) {
            strata::kernels::kv_append_q4(st.k_q4, st.v_q4, st.page_table, c0, nb, Kc, Vc, s, m.cs, &st.host);
        } else {
            kv_append(Kc, Vc, nb, c0, st.page_table, s.page_size, st.kv_int8 ? nullptr : st.k_pool,
                      st.kv_int8 ? nullptr : st.v_pool, st.k_q, st.v_q, st.k_scale, st.v_scale, m.cs, &st.host, nullptr, 0, st.storage);
        }
    }
    if (strata::rt::stream_sync(m.cs) != strata::rt::Ok) {
        err = std::string("prefill: the draft layer's K/V: ") + strata::rt::error_string(strata::rt::last_error());
        return false;
    }
    mtp.ms_prefill += ms_since(t0);
    if (timing)
        std::fprintf(stderr, "strata draft kv: %lld cells from %lld (first needed %lld), batch %lld: drafter idle %.1f ms, "
                     "the batches %.1f ms, all %.1f ms\n", (long long) n, (long long) cell0, (long long) (cell0 + r0),
                     (long long) B, ms_idle, ms_since(tl0), ms_since(t0));
    return true;
}

bool Prefill::set_stage_helper(Prefill* helper, std::string& err) {
    Impl& m = *impl_;
    m.help_pp.reset();
    if (helper == nullptr || helper == this || !split_help_env()) return true;
    const Impl& h = *helper->impl_;
    if (m.device < 0 || h.device < 0 || h.device == m.device || !mmq_plan().any) return true;
    return true;   // (P4-SPLIT: the helper stage computes on MMQ only)
    auto pp = std::make_unique<PeerPrefill>();
    pp->peer = nullptr;   // stream-only: it holds no experts, it streams a share of this stage's
    pp->compact = true;
    pp->p2p = false;      // the mapped host route, whether or not the cards could reach each other (measured there)
    pp->out_pipe = true;
    bool ok;
    {
        const core::OnDevice on(m.device);
        ok = strata::rt::event_create_with_flags(&pp->ev_in, strata::rt::EventDisableTiming) == strata::rt::Ok;
    }
    int prev = 0;
    strata::rt::get_device(&prev);
    pp->dev = h.device;
    strata::rt::set_device(pp->dev);
    ok = ok && strata::rt::stream_create(&pp->s, strata::rt::StreamNonBlocking) == strata::rt::Ok &&
         strata::rt::stream_create(&pp->s_out, strata::rt::StreamNonBlocking) == strata::rt::Ok &&
         strata::rt::stream_create(&pp->s_cp, strata::rt::StreamNonBlocking) == strata::rt::Ok &&
         strata::rt::event_create_with_flags(&pp->ev_done, strata::rt::EventDisableTiming) == strata::rt::Ok;
    for (int i = 0; ok && i < PeerPrefill::kGrpEv; ++i)
        ok = strata::rt::event_create_with_flags(&pp->ev_grp[i], strata::rt::EventDisableTiming) == strata::rt::Ok;
    for (int b = 0; ok && b < 2; ++b) ok = strata::rt::event_create_with_flags(&pp->ev_dm[b], strata::rt::EventDisableTiming) == strata::rt::Ok;
    // the ring's events; its slots are the helper stage's own ring, bound per prompt (bind_stage_helper)
    pp->pcopied.assign((size_t) kSplitHelpRing, nullptr);
    pp->pused.assign((size_t) kSplitHelpRing, nullptr);
    for (int i = 0; ok && i < kSplitHelpRing; ++i)
        ok = strata::rt::event_create_with_flags(&pp->pcopied[(size_t) i], strata::rt::EventDisableTiming) == strata::rt::Ok &&
             strata::rt::event_create_with_flags(&pp->pused[(size_t) i], strata::rt::EventDisableTiming) == strata::rt::Ok;
    if (ok) peer_had_signs(*pp);   // APR: on the helper's device
    strata::rt::set_device(prev);
    if (!ok) { err = "prefill: the layer split's prompt help (streams and events)"; return false; }
    helper_ = helper;
    m.help_pp = std::move(pp);
    return true;
}

// A one-chunk prompt of T tokens on a layer split: binds the stream-only peer to the helper stage's prompt buffers
// (that stage idles until this one hands its rows over).  False when it cannot help this prompt.
bool Prefill::bind_stage_helper(int64_t T) {
    Impl& m = *impl_;
    if (!m.help_pp || helper_ == nullptr || m.pp) return false;
    const double frac = split_help_frac(T);
    if (frac <= 0.0 || T < stream_all_min() || m.src == nullptr || m.ring <= STAGE || fused_ring()) return false;
    const strata::kernels::cpu::ExpertLayout& lay = strata::kernels::cpu::expert_layout();
    for (int64_t l = stage_lb_; l < stage_le_; ++l) {
        if (!(mmq_plan().any && mmq_plan().layer[(size_t) l])) return false;   // the peer computes on MMQ only
        if (lay.native && fused::native_supported(lay.fmt[(size_t) l].gu_type, lay.fmt[(size_t) l].d_type)) return false;
    }
    Impl& h = *helper_->impl_;
    // the helper's buffers must be laid out for this chunk (the serve path lends every stage's at once)
    if (h.T < T || h.mixed == nullptr || h.Xq == nullptr || h.Hq == nullptr || h.GU == nullptr || h.H == nullptr ||
        h.Dm == nullptr || h.src_dev == nullptr || h.ids_identity == nullptr || h.bounds_dev == nullptr ||
        h.grp_gu == nullptr || h.grp_d == nullptr || !h.mmq_ctx || h.ring <= STAGE)
        return false;
    PeerPrefill& P = *m.help_pp;
    P.T_max = T;
    P.cap_rows = T * K;
    P.G = T;                                  // one expert never has more rows than the chunk has tokens
    P.mixed = h.mixed;
    P.Xq_g = h.Xq;                            // the helper's per-layer buffers hold T * K rows: a group's T fit
    P.Hq_g = h.Hq;
    P.GU_g = h.GU;
    P.H_g = h.H;
    P.Dm_b[0] = h.Dm;
    P.Dm_b[1] = h.Dm + (size_t) T * N;
    P.src = h.src_dev;
    P.ident = h.ids_identity;
    P.bounds = h.bounds_dev;
    P.grp_gu = h.grp_gu;
    P.grp_d = h.grp_d;
    P.run_ctx = h.mmq_ctx.get();
    P.RP = std::min(h.ring, kSplitHelpRing);
    P.pstage.assign(h.stage_dev, h.stage_dev + P.RP);
    P.plive.assign((size_t) P.RP, 0);
    P.dm_live[0] = P.dm_live[1] = false;
    P.out_pending = false;
    P.ps_frac = frac;
    if (!P.p2p) {   // grown once to the largest chunk it helped
        auto grow = [](auto*& p, size_t& cap, size_t n) {
            if (cap >= n) return true;
            if (p) strata::rt::free_host(p);
            p = nullptr;
            cap = 0;
            if (strata::rt::host_alloc((void**) &p, n * sizeof(*p), strata::rt::HostAllocPortable | strata::rt::HostAllocMapped) != strata::rt::Ok) {
                strata::rt::last_error();
                p = nullptr;
                return false;
            }
            cap = n;
            return true;
        };
        size_t bounds_cap = P.host_bounds ? PeerPrefill::kHostBounds : 0;
        if (!grow(P.host_x, P.host_x_cap, (size_t) T * N) || !grow(P.host_rows, P.host_rows_cap, (size_t) T * K * N) ||
            !grow(P.host_src, P.host_src_cap, (size_t) T * K) || !grow(P.host_bounds, bounds_cap, PeerPrefill::kHostBounds))
            return false;
    }
    const core::OnDevice on(P.dev);
    mmq::iota(P.ident, (int64_t) mmq_ids_rows((size_t) T), P.s);   // the helper's row table (h.T >= T): a refill may have overwritten its slots
    return true;
}

bool Prefill::set_peer(strata::mixture_of_experts::PeerExpertTier* peer, int64_t cap_rows, std::string& err) {
    Impl& m = *impl_;
    if (peer == nullptr || !peer->valid()) { m.pp.reset(); return true; }
    // Without P2P the activations and the result rows take the mapped host route of the layer split's helper
    // (STRATA_PF_PEER_HOST=0: refuse as before, the prompt path then stays on the primary)
    const bool host_route_ok = [] { const char* v = std::getenv("STRATA_PF_PEER_HOST"); return v == nullptr || std::atoi(v) != 0; }();
    if (!peer->p2p() && !host_route_ok) { err = "prefill peer: the two GPUs cannot access each other (no P2P)"; return false; }
    const MmqPlan& mp = mmq_plan();
    const auto& lay = strata::kernels::cpu::expert_layout();
    const int64_t n_layers_p = lay.native ? (int64_t) lay.fmt.size() : lay.n_layers;
    bool any_peer_i8 = false, any_peer_layer = false, all_peer_layers = n_layers_p > 0;
    for (int64_t l = 0; l < n_layers_p; ++l) {
        const bool i8_ok = peer_layer_i8_ok(l);
        if (i8_ok) any_peer_i8 = true;
        const bool mmq_ok = mp.any && (size_t) l < mp.layer.size() && mp.layer[(size_t) l] != 0 && pf_wmma();
        const bool ok_l = mmq_ok || i8_ok;
        if (ok_l) any_peer_layer = true;
        else all_peer_layers = false;
    }
    if (!any_peer_layer) {
        err = "prefill peer: no layer supports peer int8 or WMMA prompt kernels";
        return false;
    }
    {   // NVFP4: the peer's MMQ products have no per-expert scales (grp_tail, row_sd); its decode rows do
        for (const auto& f : lay.fmt)
            if (lay.native && f.tail_off) { err = "prefill peer: not for NVFP4 experts yet"; return false; }
    }
    if (strata::kernels::cpu::hadamard_spec().any()) {   // APR: the peer's MMQ share does not rotate; declined
        std::fprintf(stderr, "strata: prefill peer: not used for a Hadamard-folded (APR) pack\n");
        m.pp.reset();
        return true;
    }
    auto pp = std::make_unique<PeerPrefill>();
    pp->peer = peer;
    pp->p2p = peer->p2p();
    pp->T_max = m.T_max;
    pp->cap_rows = std::max<int64_t>(1, std::min<int64_t>(cap_rows, m.T_max * K));
    const int64_t R = pp->cap_rows;
    if (strata::rt::event_create_with_flags(&pp->ev_in, strata::rt::EventDisableTiming) != strata::rt::Ok) { err = "prefill peer: event"; return false; }
    if (!pp->p2p) {   // the host route's copies on a stream of their own (STRATA_PF_PEER_XSTREAM=0: the compute stream)
        const char* xv = std::getenv("STRATA_PF_PEER_XSTREAM");
        if ((xv == nullptr || std::atoi(xv) != 0) &&
            (strata::rt::stream_create(&pp->x_stream, strata::rt::StreamNonBlocking) != strata::rt::Ok ||
             strata::rt::event_create_with_flags(&pp->ev_x, strata::rt::EventDisableTiming) != strata::rt::Ok)) {
            err = "prefill peer: copy stream";
            return false;
        }
    }
    int prev = 0;
    strata::rt::get_device(&prev);
    pp->dev = peer->device();
    {
        strata::rt::DeviceProps a{}, b{};
        if (strata::rt::get_device_properties(&a, prev) == strata::rt::Ok &&
            strata::rt::get_device_properties(&b, pp->dev) == strata::rt::Ok)
            pp->cross_backend = a.type != b.type;
    }
    strata::rt::set_device(pp->dev);
    bool ok = strata::rt::stream_create(&pp->s, strata::rt::StreamNonBlocking) == strata::rt::Ok &&
              strata::rt::event_create_with_flags(&pp->ev_done, strata::rt::EventDisableTiming) == strata::rt::Ok;
    {
        const char* v = std::getenv("STRATA_PF_PEER_OUT_PIPE");   // =0: one copy after the last group (the A/B)
        pp->out_pipe = (v == nullptr || std::atoi(v) != 0) || pp->compact;   // compact always pipes
    }
    if (ok && pp->out_pipe) {
        ok = strata::rt::stream_create(&pp->s_out, strata::rt::StreamNonBlocking) == strata::rt::Ok;
        for (int i = 0; ok && i < PeerPrefill::kGrpEv; ++i)
            ok = strata::rt::event_create_with_flags(&pp->ev_grp[i], strata::rt::EventDisableTiming) == strata::rt::Ok;
    }
    auto take = [&](size_t bytes) -> void* {
        void* p = nullptr;
        if (!ok || strata::rt::malloc(&p, bytes) != strata::rt::Ok) { ok = false; return nullptr; }
        pp->owned.push_back(p);
        return p;
    };
    pp->mixed = (float*) take((size_t) m.T_max * N * 4);
    {
        const char* v = std::getenv("STRATA_PF_PEER_COMPACT");
        pp->compact = (v == nullptr || std::atoi(v) != 0) || !pp->p2p;   // the layer-sized path copies over P2P only
    }
    if (pp->compact) {
        pp->cap_rows = m.T_max * K;   // no row cap: only the row tables grow with it
        pp->G = m.T_max;              // one expert never has more rows than the chunk has tokens
        const int64_t Gr = pp->G;
        const bool need_mmq_peer_bufs = pf_wmma() && mp.any;
        if (need_mmq_peer_bufs) {
            pp->Xq_g = take(std::max<size_t>(mmq::q8_bytes(Gr, N), pf_wmma() ? (size_t) Gr * (size_t) N * sizeof(uint16_t) : (size_t) 0));
            pp->Hq_g = take(mmq::q8_bytes(Gr, kFF));
            pp->H_g = (float*) take((size_t) Gr * kFF * 4);
        }
        if (any_peer_i8) {
            pp->fr_xq = take((size_t) m.T_max * (size_t) (N / 32) * 36);
            pp->i8_rec = (uint8_t*) take(strata::prefill::i8grp::kRecBytes);
        }
        pp->GU_g = (float*) take((size_t) Gr * kFF2 * 4);
        pp->Dm_b[0] = (float*) take((size_t) Gr * N * 4);
        pp->Dm_b[1] = (float*) take((size_t) Gr * N * 4);
        for (int b = 0; b < 2 && ok; ++b) ok = strata::rt::event_create_with_flags(&pp->ev_dm[b], strata::rt::EventDisableTiming) == strata::rt::Ok;
        const char* fs = std::getenv("STRATA_PF_PEER_STREAM");
        // measured: 0.25-0.5 all ~1950-1970 at 32K, 0.35 best.  Not on an MMQ-free build's int8 peer layers unless named: with the peer's
        // streamed experts (#6023's ring of peer-streamed blobs read by the int8 kernels) 2x V100-SXM2 + IQ3_XXS ended every prompt of 2K
        // tokens or more in non-finite logits (also over the host route, STRATA_PEER_NO_P2P=1); with STRATA_PF_PEER_STREAM=0 the answers
        // were bit-identical to the build without the peer prompt path.
        const double ps_default = (kPfOwnOnlyBuild && any_peer_i8) ? 0.0 : 0.35;
        pp->ps_frac = fs ? std::atof(fs) : ps_default;
        if (pp->ps_frac > 0.0 && all_peer_layers && m.T_max >= stream_all_min()) {
            pp->RP = 48;
            if (const char* pr = std::getenv("STRATA_PF_PEER_RING"); pr != nullptr) pp->RP = std::atoi(pr);
            pp->pstage.assign((size_t) pp->RP, nullptr);
            pp->pcopied.assign((size_t) pp->RP, nullptr);
            pp->pused.assign((size_t) pp->RP, nullptr);
            pp->plive.assign((size_t) pp->RP, 0);
            ok = ok && strata::rt::stream_create(&pp->s_cp, strata::rt::StreamNonBlocking) == strata::rt::Ok;
            for (int i = 0; ok && i < pp->RP; ++i) {
                pp->pstage[(size_t) i] = (uint8_t*) take((size_t) MAXBLOB());
                ok = ok && strata::rt::event_create_with_flags(&pp->pcopied[(size_t) i], strata::rt::EventDisableTiming) == strata::rt::Ok &&
                     strata::rt::event_create_with_flags(&pp->pused[(size_t) i], strata::rt::EventDisableTiming) == strata::rt::Ok;
            }
        } else {
            pp->ps_frac = 0.0;
        }
    } else {
        pp->Xq = take(mmq::q8_bytes(R, N));
        pp->Hq = take(mmq::q8_bytes(R, kFF));
        pp->GU = (float*) take((size_t) R * kFF2 * 4);
        pp->H = (float*) take((size_t) R * kFF * 4);
        pp->Dm = (float*) take((size_t) R * N * 4);
    }
    const int64_t Rt = pp->cap_rows;
    if (!pp->p2p && pp->compact) {
        const char* v = std::getenv("STRATA_PF_PEER_SUMS");
        pp->sums = v == nullptr || std::atoi(v) != 0;
    }
    if (pp->sums) {
        const char* v = std::getenv("STRATA_PF_PEER_F16");
        pp->f16 = (v == nullptr || std::atoi(v) != 0) && N % 8 == 0;
        if (pp->f16) pp->sum16 = (uint16_t*) take((size_t) m.T_max * N * 2);
        const char* gv = std::getenv("STRATA_PF_PEER_GATHER");
        pp->gather = gv == nullptr || std::atoi(gv) != 0;
        if (pp->gather) {   // tokens and starts (<= 2 rows + 1 per group) and rows: <= 3 x the rows + 2 per expert
            pp->adds_cap = 3 * (size_t) Rt + 2 * NE + 64;
            pp->adds = (int32_t*) take(pp->adds_cap * 4);
            pp->tcur.assign((size_t) m.T_max, 0);
        }
        pp->sum = (float*) take((size_t) m.T_max * N * 4);
        pp->wk = (float*) take((size_t) m.T_max * K * 4);
        pp->pair = (int32_t*) take((size_t) Rt * 4);
    }
    pp->src = (int32_t*) take((size_t) Rt * 4);
    const uint64_t ident_rows = mmq::mmq_ids_table_rows((uint64_t) Rt, (uint64_t) m.T_max);   // + the stream-k fixup's over-read
    if (ident_rows == 0) ok = false;
    pp->ident = (int32_t*) take((size_t) ident_rows * 4);
    pp->bounds = (int32_t*) take((size_t) (2 * (NE + NE / MMQ_GROUP + 2)) * 4);
    if (mp.gu_max > 0) pp->grp_gu = (uint8_t*) take(MMQ_GROUP * mp.gu_max + MMQ_TAIL);
    if (mp.d_max > 0) pp->grp_d = (uint8_t*) take(MMQ_GROUP * mp.d_max + MMQ_TAIL);
    if (ok) {
        pp->ctx = std::make_unique<mmq::Context>();
        pp->run_ctx = pp->ctx.get();
        mmq::iota(pp->ident, (int64_t) ident_rows, pp->s);
        peer_had_signs(*pp);   // APR: on the peer's device
        ok = strata::rt::stream_sync(pp->s) == strata::rt::Ok;
    }
    if (ok && !pp->p2p) {   // the host route's mapped buffers, sized for the largest chunk
        auto host = [&](auto*& ptr, size_t& cap, size_t n) {
            if (strata::rt::host_alloc((void**) &ptr, n * sizeof(*ptr), strata::rt::HostAllocPortable | strata::rt::HostAllocMapped) != strata::rt::Ok) {
                strata::rt::last_error();
                ptr = nullptr;
                ok = false;
                return;
            }
            cap = n;
        };
        size_t bounds_cap = 0, w_cap = 0, sum_cap = 0, pair_cap = 0;
        size_t x16_cap = 0, sum16_cap = 0;
        if (pp->f16) host(pp->host_x16, x16_cap, (size_t) m.T_max * N);
        else host(pp->host_x, pp->host_x_cap, (size_t) m.T_max * N);
        if (ok && pp->sums) {
            host(pp->host_w, w_cap, (size_t) m.T_max * K);
            if (ok && pp->f16) host(pp->host_sum16, sum16_cap, (size_t) m.T_max * N);
            else if (ok) host(pp->host_sum, sum_cap, (size_t) m.T_max * N);
            if (ok) host(pp->host_pair, pair_cap, (size_t) pp->cap_rows);
            size_t adds_cap = 0;
            if (ok && pp->gather) host(pp->host_adds, adds_cap, pp->adds_cap);
        } else if (ok) {
            host(pp->host_rows, pp->host_rows_cap, (size_t) pp->cap_rows * N);
        }
        if (ok) host(pp->host_src, pp->host_src_cap, (size_t) pp->cap_rows);
        if (ok) host(pp->host_bounds, bounds_cap, PeerPrefill::kHostBounds);
        if (ok && pp->cross_backend) {
            // 跨后端：主设备的 GPU 需要读/写自己的宿主映射缓冲，不能被另一家的映射指针代替。
            auto host_p = [&](auto*& ptr, size_t& cap, size_t n) {
                if (strata::rt::host_alloc((void**) &ptr, n * sizeof(*ptr),
                                           strata::rt::HostAllocPortable | strata::rt::HostAllocMapped, prev) != strata::rt::Ok) {
                    strata::rt::last_error();
                    ptr = nullptr;
                    ok = false;
                    return;
                }
                cap = n;
            };
            if (pp->f16) host_p(pp->host_x16_p, pp->host_x16_p_cap, (size_t) m.T_max * N);
            else host_p(pp->host_x_p, pp->host_x_p_cap, (size_t) m.T_max * N);
            if (ok && pp->sums) {
                host_p(pp->host_w_p, pp->host_w_p_cap, (size_t) m.T_max * K);
                if (ok && pp->f16) host_p(pp->host_sum16_p, pp->host_sum16_p_cap, (size_t) m.T_max * N);
                else if (ok) host_p(pp->host_sum_p, pp->host_sum_p_cap, (size_t) m.T_max * N);
            } else if (ok) {
                host_p(pp->host_rows_p, pp->host_rows_p_cap, (size_t) pp->cap_rows * N);
            }
        }
        if (!ok) {
            strata::rt::set_device(prev);
            err = "prefill peer: the host route's pinned buffers (" +
                  std::to_string(((size_t) pp->cap_rows * N * 4 + (size_t) m.T_max * N * 4) >> 20) + " MiB) do not fit in RAM";
            return false;
        }
    }
    size_t fb = 0, tb = 0;
    strata::rt::memory_info(&fb, &tb);
    strata::rt::set_device(prev);
    if (!ok) { err = "prefill peer: the peer's buffers do not fit (raise --peer-reserve-mib or lower --peer-prefill-rows)"; return false; }
    std::fprintf(stderr, "strata prefill: peer GPU %d computes its experts' rows of each prompt chunk (up to %lld rows per "
                         "layer%s%s); %zu MiB left free on it\n", pp->dev, (long long) pp->cap_rows,
                 pp->p2p ? "" : (pp->sums ? (pp->f16 ? ", no P2P: through mapped host memory in FP16, one weighted sum per token back"
                                                     : ", no P2P: through mapped host memory, one weighted sum per token back")
                                          : ", no P2P: through mapped host memory"),
                 pp->compact ? (pp->ps_frac > 0.0 ? (", compact group buffers, streams " + std::to_string((int) (pp->ps_frac * 100 + 0.5)) +
                                                    "% of the primary's streamed experts through a " + std::to_string(pp->RP) + "-slot ring").c_str()
                                                 : ", compact group buffers") : "", fb >> 20);
    // APR: this path rotates on the peer too (peer_had_signs), but no P2P pair has run it end to end with a
    // Hadamard-folded pack yet (the validated two-GPU runs had no P2P, so their prompts stayed on the first GPU)
    if (strata::kernels::cpu::hadamard_spec().any())
        std::fprintf(stderr, "strata prefill: warning: prompt processing on a P2P peer GPU is not validated end to end "
                             "with Hadamard-folded experts yet\n");
    m.pp = std::move(pp);
    return true;
}

void Prefill::set_pinned_share(double share) { g_pinned_share = share; }
void Prefill::set_ring_override(int slots) { g_ring_override = slots > 0 ? slots : 0; }
void Prefill::set_ring_budget(int slots, int64_t small_max) {
    g_ring_budget = slots > 0 ? slots : 0;
    g_ring_small_max = small_max > 0 ? small_max : 0;
}
double Prefill::pinned_share() { return g_pinned_share; }
int64_t Prefill::stream_all_min_tokens() { return stream_all_min(); }
int64_t Prefill::short_read_default(int64_t base) {
    const auto& lay = strata::kernels::cpu::expert_layout();
    if (!lay.native || lay.fmt.empty()) return base;
    const bool cls = stream_floor_class_measured();
    // a CUDA compute capability 12.0 card (BW-12: the batched read of a 17 to 64 token piece is 1.3 to 2.3 times faster than the windows on an RTX 5090)
    bool sm120 = false;
    return strata::prefill::short_read_default(base, cls, cls && layers_all_fused_only(), staged_fo_on(), trellis_g1151_all_fused() && layers_any_folded(),
                                               sm120 && layers_all_fused_only());
}
void Prefill::set_card_expert_share(int64_t resident_slots, int64_t total_pairs, double blob_mb, double link_gbps, int pool_workers) {
    g_sp_blob_mb = blob_mb;
    g_sp_link_gbps = link_gbps;
    g_sp_pool_workers = pool_workers;
    g_sp_total.store(total_pairs, std::memory_order_release);
    g_sp_resident.store(resident_slots, std::memory_order_release);
}
void Prefill::set_pipe(double value) { g_pipe = value; }
void Prefill::set_pipe_request(double value) { g_pipe_req = value; }
double Prefill::pipe_setting() { return pipe_value(); }
int64_t Prefill::pipe_key(double value) { return !(value > 0.0) ? -1 : value <= 1.0 ? 0 : ratio_tokens(value); }
// In whole tokens (r rounded): integer sums and a 97/100 test, so a near-tie cannot fall one way in one build and the
// other way in another (the same chunks as the double version for every whole r: an exact 97% is not better).
int64_t Prefill::pipeline_chunk(int64_t n, int64_t cap, int stages, double ratio) {
    if (stages < 2 || n <= 0 || cap <= 0) return cap;
    const int64_t r = ratio_tokens(ratio), S1 = stages - 1;
    if (r == 0) {
        // `--prefill-pipe 1`: STRATA_PREFILL_EQUAL's rule (#693, generate.cpp equal_chunk) - today's chunk count, evened
        // out on the 256-token grid, only when today's last chunk streams every expert anyway (stream_all_min tokens or
        // more): evening a short tail out would add a full pass over the experts (two RTX 4090: 25% slower)
        const int64_t k = (n + cap - 1) / cap;
        const int64_t last = n - (k - 1) * cap;
        if (k <= 1 || last < stream_all_min()) return cap;
        const int64_t per = (n + k - 1) / k;
        return std::min(cap, ((per + 255) / 256) * 256);
    }
    auto cost = [&](int64_t c) {   // chunks of c tokens, the last the rest
        const int64_t k = (n + c - 1) / c;
        return k * r + n + S1 * (r + std::min(c, n));
    };
    const int64_t today = std::min(n, cap);
    const int64_t today_cost = cost(today);
    const int64_t k_min = (n + cap - 1) / cap;
    const int64_t lo = pipe_floor();
    const int64_t k_max = ratio > 0.0 ? std::max<int64_t>(k_min, std::min<int64_t>(64, (n + lo - 1) / lo)) : k_min;
    int64_t best = today;
    int64_t best_cost = today_cost;
    for (int64_t k = k_min; k <= k_max; ++k) {
        const int64_t c = std::min(cap, std::max<int64_t>(lo, (((n + k - 1) / k + 255) / 256) * 256));
        const int64_t v = cost(c);
        if (v < best_cost) { best_cost = v; best = c; }
    }
    return (best < today && 100 * best_cost < 97 * today_cost) ? best : cap;
}
int Prefill::stage_count() const {
    int stages = 1;
    for (const Prefill* p = next_; p != nullptr; p = p->next_) ++stages;
    return stages;
}
int64_t Prefill::plan_chunk(int64_t n) const {
    const double pipe = pipe_value();
    const int stages = stage_count();
    if (pipe <= 0.0 || hand_in_ != nullptr || stages < 2) return 0;
    return pipeline_chunk(n, impl_->T, stages, pipe > 1.0 ? pipe : 0.0);
}
void Prefill::force_chunk(int64_t chunk, bool single, bool planned) {
    force_chunk_ = chunk;
    force_single_ = single;
    force_planned_ = planned;
}
void Prefill::log_plan(int64_t n, int64_t chunk, int stages) {
    const double pipe = pipe_value();
    std::fprintf(stderr, "strata prefill: %lld tokens in %lld-token chunks over %d stages (--prefill-pipe %s)\n",
                 (long long) n, (long long) chunk, stages,
                 pipe > 1.0 ? (std::to_string((long long) ratio_tokens(pipe)) + ": b/a").c_str()
                            : "1: today's chunk count, evened out");
}
int64_t Prefill::chain_experts_streamed() const {
    int64_t sum = 0;
    for (const Prefill* p = this; p != nullptr; p = p->next_) sum += p->stats_.experts_streamed;
    return sum;
}

uint64_t Prefill::bytes_needed(const core::ModelGeometry& g, const core::SessionState& ss, int64_t chunk, bool src, int64_t tail) {
    return bytes_needed_impl(g, ss, chunk, false, src, tail);
}

// What `init` really allocates when the prompt path owns its buffers (no loan): every cudaMalloc rounds up to a 2 MiB
// page, and the ring is one allocation (carve).  `bytes_needed` stays the borrowed region's sum.
uint64_t Prefill::bytes_needed_owned(const core::ModelGeometry& g, const core::SessionState& ss, int64_t chunk,
                                      bool src) {
    return bytes_needed_impl(g, ss, chunk, true, src);
}

// An all-resident model never needs to stream an expert. Keep the staged walk's small
// fallback ring, and use the existing disjoint HC scratch layout. Both are local
// to this object: unsupported shapes, low memory and user overrides keep the loan.
uint64_t Prefill::reserve_resident_slab(const core::ModelGeometry& g, const core::SessionState& ss,
                                       int64_t chunk, uint64_t keep) {
    Impl& m = *impl_;
    if (m.T || m.slab || chunk < 1 || chunk > 4096 || g.n_embd != 2048 || g.n_layers != 40 ||
        g.n_expert != 256 || g.n_expert_used != 8 || g.n_ff != 512 ||
        gr_unfused() || !ring_bytes_on() || stage_own() || std::getenv("STRATA_PREFILL_RING") ||
        std::getenv("STRATA_PF_HC_REGION") || std::getenv("STRATA_PREFILL_LAYER_MAJOR")) return 0;
    int dev;
    strata::rt::DeviceProps p{};
    if (strata::rt::get_device(&dev) != strata::rt::Ok || strata::rt::get_device_properties(&p, dev) != strata::rt::Ok ||
        p.major != 8 || p.minor != 9 || p.multiProcessorCount != 114 || p.memoryBusWidth != 384 ||
        p.l2CacheSize < (72 << 20)) return 0;
    const uint64_t need = bytes_needed_impl(g, ss, chunk, false, true, -1, true);
    const uint64_t bytes = (need + (2ull << 20) - 1) & ~((2ull << 20) - 1);
    size_t fb = 0, tb = 0;
    if (strata::rt::memory_info(&fb, &tb) != strata::rt::Ok) return 0;
    if (fb < keep || bytes > fb - keep) {
        std::fprintf(stderr, "strata serve: resident slab declined: %llu MiB needed, %zu MiB free, %llu MiB held back\n",
                     (unsigned long long)(bytes >> 20), fb >> 20, (unsigned long long)(keep >> 20));
        return 0;
    }
    void* mem = nullptr;
    const auto rc = strata::rt::malloc(&mem, bytes);
    if (rc != strata::rt::Ok) {
        if (rc == strata::rt::ErrorMemory) (void)strata::rt::last_error();
        return 0;
    }
    m.owned.push_back(mem);
    m.slab = static_cast<uint8_t*>(mem);
    m.slab_size = bytes;
    std::fprintf(stderr, "strata serve: resident slab: %llu MiB, ring %d, %zu MiB free before, %llu MiB held back\n",
                 (unsigned long long)(bytes >> 20), STAGE_GRP, fb >> 20, (unsigned long long)(keep >> 20));
    return bytes;
}

uint64_t Prefill::bytes_needed_impl(const core::ModelGeometry& g, const core::SessionState& ss, int64_t chunk,
                                    bool owned_pages, bool src, int64_t tail, bool compact) {
    // the same allocation sequence as `init` (`carve`), counted - with the MoE layout `carve` picks for the same source
    const size_t T = (size_t) chunk;
    bool ok = true;
    Alloc o;
    o.count_only = true;
    if (owned_pages) o.granule = 2ull << 20;
    const int64_t gse = pf_gemm_scratch_elems();
    o.take<uint16_t>((size_t) gse, ok);
    o.take<uint8_t>(GEMM_WS, ok);
    if (gemm_dequant_side()) o.take<uint16_t>((size_t) gse, ok);   // STRATA_DEQUANT_SIDE: the second scratch
    auto f = [&](size_t n) { o.take<float>(n, ok); };
    // `carve`'s order, buffer for buffer: emb, R, xn, grs, xn16, lo, lo16, gated, inj, mixed, mixed_bf, mixed_h,
    // bo aliases emb. This counted `xn` unconditionally (carve takes it only under STRATA_GR_UNFUSED) and never counted
    // `grs`.  Net over-count T*(D-HC)*4 bytes: 42 MB at a 1024-token chunk, 252 MB (48 Q8_0 slots) at 6144 - the
    // prompt path was told it had less room than it did.  Safe - the direction is over-estimating, and `take`
    // still bounds-checks - but it under-sizes every loan, so every chunk the scan picks is one step smaller.
    if (ring_bytes_on()) {
        f(T * N); f(T * D);
        if (const auto& la = strata::kernels::loop_adapter(); la.loaded()) {
            f(T * D); f(T * D);
            if (la.needs_separate_m0()) f(T * D);
            f(T);
        }
        if (gr_unfused()) f(T * D);
        f(T * HC);
    } else {   // STRATA_RING_BYTES=0: 0.1.39's count
        f(T * N); f(T * D);
        if (const auto& la = strata::kernels::loop_adapter(); la.loaded()) {
            f(T * D); f(T * D);
            if (la.needs_separate_m0()) f(T * D);
            f(T);
        }
        f(T * D);
    }
    const bool hcr = compact || pf_hc_region();
    if (!hcr) { o.take<uint16_t>(T * (D + (hc_pad() ? XN_PAD : 0)), ok); f(T * LR); o.take<uint16_t>(T * LR, ok); f(T * D); }
    f(T * HC); f(T * HC); f(T * N); o.take<uint16_t>(T * N, ok); o.take<uint16_t>(T * N, ok);
    if (!compact && !emb_reuse_account()) f(T * N);   // bo: aliases emb in carve; still counted unless STRATA_EMB_REUSE_ACCOUNT=1
    const bool f16_io = prompt_f16();   // the current device's mode (the stage's), as Prefill::init will decide it
    if (!hcr && bf16x2_hc(f16_io)) { o.take<uint16_t>(T * D, ok); o.take<uint16_t>(T * LR, ok); }
    if (bf16x2(f16_io)) o.take<uint16_t>(T * N, ok);
    o.take<int32_t>(T * strata::kernels::kStepCount, ok);
    strata::kernels::QsaShapes s = core::qsa_shapes(g);
    const int64_t cap = strata::kernels::qsa_selection_width(strata::kernels::kTopkMaxCells, s);
    const int64_t max_blocks = strata::kernels::tilecert_qsa::align_max_blocks(
        ss.qsa_states[ss.qsa_primary()].max_cells, s.idx_block, tilecert_qsa_on());
    int64_t sb = 256;
    o.take<uint8_t>((size_t) std::max({gdn_set_bytes(T), qsa_set_bytes(T, cap, max_blocks, sb, 32, s),
                                       moe_set_bytes(T, g.n_expert, fused_layout(T, src), tail),
                                       hcr ? hc_set_bytes(T, f16_io) : (uint64_t) 0}), ok);
    for (int i = 0; i < DQ; ++i) { o.take<uint16_t>(kFF2 * kEmbd, ok); o.take<uint16_t>(kEmbd * kFF, ok); }
    if (mmq_plan().any) {
        const MmqPlan& mp = mmq_plan();
        const size_t ids_rows = mmq_ids_rows(T);
        if (ids_rows == 0) ok = false;
        o.take<int32_t>(ids_rows, ok);   // ids_identity
        o.take<int32_t>(bounds_ints(g.n_expert), ok);
        o.take<uint8_t>(MMQ_GROUP * mp.gu_max + MMQ_TAIL, ok);
        o.take<uint8_t>(MMQ_GROUP * mp.d_max + MMQ_TAIL, ok);
        if (ws::mode() != 0) {   // carve's STRATA_MMQ_WS offsets and chunks
            o.take<int64_t>((size_t) g.n_expert, ok);
            o.take<int32_t>(4 * ws::max_chunks((int64_t) T * K, g.n_expert), ok);
        }
    } else if (i8_wants_identity()) {
        const size_t ids_rows = mmq_ids_rows(T);
        if (ids_rows == 0) ok = false;
        o.take<int32_t>(ids_rows, ok);   // ids_identity (OWN-I8, a build without MMQ buffers)
    }
    if (owned_pages) {
        if (stage_slots(T) > 0) o.take<uint8_t>((size_t) stage_slots(T) * (size_t) MAXBLOB(), ok);   // one allocation
    } else {
        for (int i = 0; i < (compact ? STAGE_GRP : stage_slots(T)); ++i) o.take<uint8_t>((size_t) MAXBLOB(), ok);
    }
    if (!strata::core::pf_alias_ple_enabled(strata::core::pf_alias_enabled())) f(T * N);
    f((size_t) strata::kernels::NG_HC_DIM);
    strata::kernels::KvHostPools stage;
    take_stage(o, ss, s, stage, ok);
    return o.used + (8u << 20);   // alignment slack
}

uint64_t Prefill::bytes_needed_no_ring(const core::ModelGeometry& g, const core::SessionState& ss, int64_t chunk,
                                        bool src) {
    return bytes_needed(g, ss, chunk, src) - (uint64_t) stage_slots((size_t) chunk) * (uint64_t) MAXBLOB();
}

int64_t Prefill::ring_default_slots() {
    const int r = g_pinned_share >= 0.9 ? (fused_ring_deep() ? 1024 : 384) : 96;
    return (int64_t) std::min(r, ring_cap());
}

int64_t Prefill::ring_cap_for(int64_t old_chunk) {
    // 0.1.39b (#583, measured on the RTX 5070): giving up ring slots for a bigger chunk paid where 0.1.39's ring held
    // the chunk at 4096 or less (IQ3_XXS 32K prompts +14% to +26%: 4096/384 -> 6656/56) and lost where 0.1.39 already
    // read 6144-token chunks (the Coder: 6144/384 -> 7936/199, 32K -12%).  From kKeepRingChunk on the ring keeps its
    // 0.1.39 size and the scan only looks for a bigger chunk next to it (IQ3_XXS unpinned 6144/96 -> 6912/96: +9%).
    constexpr int64_t kKeepRingChunk = 6144;
    return old_chunk >= kKeepRingChunk ? ring_default_slots() : ring_max_slots();
}

// the unpinned arm keeps its measured 96 (the PR's rule; the byte budget would have been ~49 slots on IQ3_S)
int64_t Prefill::ring_max_slots() {
    return g_pinned_share >= 0.9 ? (int64_t) ring_budget_slots() : (int64_t) std::min(96, ring_cap());
}

int64_t Prefill::ring_slots_for(int64_t chunk) { return ring_slots((size_t) chunk); }
void Prefill::set_cpu_pool(kernels::cpu::ExpertPool* pool) { cpu_pool_ = pool; }
void Prefill::arm_cpu_share(bool applies, bool by_default) {
    (void) by_default;
    if (applies && cpu_share_on()) g_stream_min_share = cpu_share_max();
    {   // the floor is final now (the card answered before this call): the start-up line of a build without MMQ
        std::lock_guard<std::mutex> lk(g_own_line_mu);
        g_own_line.mark_ready();
    }
    own_only_line_flush();
}

// BW-H: a layer split arms the default share only where the link rule raises the limit above 3,072 (the stream floor summed over the stages is large: a slow link in the chain); a split of fast links keeps the
// share off, as before.  Call before arm_cpu_share (whose tail takes the limit as the stream floor).  Returns whether it armed.
bool Prefill::arm_cpu_share_split(bool applies, double floor_ms, int pool_workers, bool all_cc120) {
    (void) applies; (void) floor_ms; (void) pool_workers; (void) all_cc120;
    return false;
}

void Prefill::disarm_default_cpu_share() {
    if (!g_share_default) return;
    g_share_default = false;
    g_share_limit_arch = 0;
    g_share_nt_arch = 0;
    if (cpu_share_explicit() == -2.0) g_stream_min_share = 0;
}

void Prefill::set_share_blocked(bool blocked) { g_share_blocked.store(blocked, std::memory_order_release); }

void Prefill::fix_cpu_share(double share) { g_share_fixed = share >= 0.0 ? std::clamp(share, 0.0, 1.0) : -1.0; }

bool Prefill::cpu_share_balancing() { return cpu_share_env() < 0.0; }
bool Prefill::ring_bytes_enabled() { return ring_bytes_on(); }
size_t Prefill::slot_guard_bytes() { return mmq::direct_slot_guard(); }

bool Prefill::nibble_prompt_check(std::string& why) {
    const auto& lay = strata::kernels::cpu::expert_layout();
    if (mmq::direct_mode() != 0) {
        why = "STRATA_MMQ_DIRECT (the prompt MMQ would read the 4-bit slots in place)";
        return false;
    }
    for (int64_t l = 0; lay.native && l < (int64_t) lay.fmt.size(); ++l) {
        if (!core::nibble::layer(l).on) continue;
        const auto& f = lay.fmt[(size_t) l];
        const char* w = !mmq_plan().any || (size_t) l >= mmq_plan().layer.size() || !mmq_plan().layer[(size_t) l]
                            ? "no prompt MMQ for it (the FP16 path dequantizes GGUF blocks)"
                        : mmq_plan().wmma_only[(size_t) l] ? "the WMMA tiles read GGUF blocks"
                        : fused::native_supported(f.gu_type, f.d_type) ? "the fused prompt kernels read GGUF blocks"
                        : mmq::matrix_bytes(f.gu_type, kFF2, N) != (size_t) core::nibble::kRows * f.gu_row ||
                                  mmq::matrix_bytes(f.d_type, N, kFF) != f.bytes - f.down_off
                            ? "MMQ's matrices are not the blob's [gate | up] and down"
                            : nullptr;
        if (w != nullptr) {
            why = "layer " + std::to_string(l) + ": " + w;
            return false;
        }
    }
    return true;
}

bool Prefill::run_impl(const int64_t* tokens, int64_t n, int64_t pos0, std::string& err) {
    err.clear();
    // force_chunk is for this run only: taken before any early return can leave it to the next one
    const int64_t forced = hand_in_ == nullptr ? std::exchange(force_chunk_, 0) : 0;
    const bool forced_single = force_single_, forced_planned = force_planned_;
    Impl& m = *impl_;
    const core::OnDevice on_device(m.device);
    // the stall report asks this stream (the one the waits below block on) whether its work is done (#5718 follow-up)
    const core::WatchedStream watched("the prompt's GPU work", (void*) m.cs, m.device);
    const core::ModelGeometry& g = *m.g;
    if (m.ss == nullptr || m.ss->meta_only) {
        err = "prefill: cannot run on a metadata-only session";
        return false;
    }
    if (m.borrowed) m.pp_tracker.note_workspace_active();
    core::SessionState& ss = *m.ss;
    const auto t_start = Clock::now();
    const int64_t LB = stage_lb_, LE = stage_le_;
    // STRATA_KVA: the approximate-prefix plan of this run, if it qualifies (a cold read of one long prompt, one
    // stage, no capture).  Positions [0, kva_frontier) are approximated in the layers at and after the split.
    const KvaConfig& kva = kva_config();
    const KvaEngine& kva_eng = kva_engine();
    const int64_t kva_suffix = kva.effective_suffix();
    bool kva_routine = false;
    const char* kva_why_not = kva.decline(kva_eng, pos0, n, LB, LE < 0 ? -1 : LE, (int64_t) g.n_layers,
                                          embd_rows != nullptr, !tap_layers_.empty(), &kva_routine,
                                          g.n_layers != 48 || g.n_expert != 512);
    if (kva_why_not == nullptr && (g.n_layers != 48 || g.n_expert != 512)) {
        // STRATA_KVA_ANY_MODEL=1 (research): allowed on a shape KVA was not measured on, with a warning once
        static std::atomic<bool> warned{false};
        if (!warned.exchange(true))
            std::fprintf(stderr, "strata prefill: WARNING: STRATA_KVA_ANY_MODEL=1: KVA was only measured on Qwen3.8-Flash-Next "
                                 "(48 layers, 512 experts); this model has %lld layers and %lld experts\n",
                         (long long) g.n_layers, (long long) g.n_expert);
    }
    const bool kva_run = kva_why_not == nullptr;
    const int64_t kva_split = std::min<int64_t>(std::max<int64_t>(kva.split, 1), g.n_layers);
    const int64_t kva_frontier = std::max<int64_t>(0, n - kva_suffix);
    static KvaTap kva_capture;   // process-wide: one cold read at a time, so the per-layer position is enough
    static KvaTap kva_oracle;
    int64_t kva_positions = 0, kva_chunks = 0;   // what actually took the approximate path (diagnostics)
    kva_floor_ = 0;   // this run's: raised below as chunks are approximated
    if (kva.capture && kva_capture.f.empty()) kva_capture.open(kva.capture_dir, kva.capture_fp32);
    if (kva.capture && pos0 == 0 && hand_in_ == nullptr) kva_capture.begin_prompt();   // one prompt per capture
    if (kva_run && kva.mode == KvaConfig::Mode::Oracle && kva_oracle.f.empty())
        kva_oracle.open(kva.oracle_dir, kva.oracle_fp32);
    // The direct successor's future lives on the Prefill object. Intermediate
    // stages therefore do not drain the complete remaining GPU chain here.
    double host_sync_ms = 0, host_chunk_ms = 0, host_setup_ms = 0;   // STRATA_PREFILL_TIMING: the host's share
    strata::kernels::QsaShapes s = core::qsa_shapes(g);
    // read once (STRATA_KV_PREFETCH=1/0: the next streamed layer's KV prefix is staged on its own stream)
    static const bool kv_prefetch_on = [] {
        const char* e = std::getenv("STRATA_KV_PREFETCH");
        return e ? std::atoi(e) != 0 : false;
    }();
    const bool kv_prefetch = kv_prefetch_on;
    if (kv_prefetch) {
        if ((!m.kv_copy && strata::rt::stream_create(&m.kv_copy, strata::rt::StreamNonBlocking) != strata::rt::Ok) ||
            (!m.kv_released && strata::rt::event_create_with_flags(&m.kv_released, strata::rt::EventDisableTiming) != strata::rt::Ok) ||
            (!m.kv_ready && strata::rt::event_create_with_flags(&m.kv_ready, strata::rt::EventDisableTiming) != strata::rt::Ok)) {
            err = "prefill: KV prefetch stream/events";
            return false;
        }
    }
    // An early return must drain DMA before the caller refills the borrowed expert slots.
    struct KvDrain {
        strata::rt::Stream stream;
        ~KvDrain() { if (stream) strata::rt::stream_sync(stream); }
    } kv_drain{kv_prefetch ? m.kv_copy : nullptr};
    KvDrain ple_drain{m.ple_copy};   // STRATA_PLE_COPY_STREAM: no upload left in flight from a buffer the next run refills
    int64_t kv_prefetches = 0;
    const uint64_t gdn_floats = (uint64_t) strata::model::state_schema_from_geometry(g).recurrent_layer_floats();
    int32_t prev[2] = {ss.ple_prev[0], ss.ple_prev[1]};
    // layer split: a prompt of one chunk runs the stages one after the other, so the next stage's GPU idles while
    // this one reads; it streams and computes a share of this stage's experts then (set_stage_helper), in the
    // place of a --peer-device peer, and gives the stage back its own buffers when the run ends
    // the chunk this prompt is read in: the buffers' size, or with --prefill-pipe on a layer split the one that keeps
    // every stage busy (pipeline_chunk: 1 evens today's chunk count out, a number > 1 is the rig's b/a). Only the first
    // stage chooses: a later one is handed one chunk at a time. A run the engine forced (force_chunk: one part of a
    // segment it planned on its whole length) reads in that chunk and keeps the segment's single/planned flags.
    if (forced > m.T) {
        err = "prefill: a forced chunk of " + std::to_string((long long) forced) + " tokens is larger than the buffers' " +
              std::to_string((long long) m.T);
        return false;
    }
    const int64_t planned_C = forced > 0 ? 0 : plan_chunk(n);
    const int64_t C = forced > 0 ? forced : planned_C > 0 ? planned_C : m.T;
    if (planned_C > 0 && C < std::min(n, m.T)) log_plan(n, C, stage_count());
    const bool single_chunk = hand_in_ == nullptr ? (forced > 0 ? forced_single : n <= C) : single_chunk_;
    // a read the pipe chunked takes no CPU share: its chunks overlap on the stages by design, and which stage won the
    // pool would decide which experts the CPU computed (other bits) - timing, where the chunks are a function of n
    const bool pipe_chunked = hand_in_ == nullptr ? (forced > 0 ? forced_planned : planned_C > 0 && C < std::min(n, m.T))
                                                  : pipe_chunked_;
    const bool helped = single_chunk && cyc_vis_ == nullptr && bind_stage_helper(n);
    if (helped) std::swap(m.pp, m.help_pp);
    struct HelpScope {
        Impl& m;
        bool on;
        ~HelpScope() {
            if (!on) return;
            const core::OnDevice d(m.pp->dev);   // its work is done before the stage hands over; settle its streams
            strata::rt::stream_sync(m.pp->s_cp);
            strata::rt::stream_sync(m.pp->s_out);
            strata::rt::stream_sync(m.pp->s);
            std::swap(m.pp, m.help_pp);
        }
    } help_scope{m, helped};
    PfTimer pt;
    PeTimer pe;
    if (m.pp) pe.dev = m.pp->dev; else pe.on = false;
    const strata::rt::Stream cs = (strata::rt::Stream) m.cs;
    // the MMQ row table lives in the borrowed cache slots, which the refill after a prompt overwrites with experts:
    // write it again for every prompt (a layout is reused as long as the chunk and the slots are the same)
    if (m.ids_identity != nullptr) mmq::iota(m.ids_identity, (int64_t) mmq_ids_rows((size_t) m.T), m.cs);
    // The PLE rows of a chunk are read from the model file on the host (an SSD read per missed row): the chunk
    // after this one is read on a thread while the GPU runs this one, into the other of two buffers.  The rows
    // depend only on the tokens (the two before a position name its n-grams), so this is the same data.
    const bool ple_on = ss.ple.ready() && LB <= 1 && 1 < LE && (cyc_vis_ == nullptr || cyc_vis_->ple);
    // the PLE block batched over the chunk: the pinned postops and a BF16 or GGUF-native key (else token by token);
    // STRATA_PLE_BATCH=0 keeps the per-token block (the A/B)
    const bool ple_batch_env = ple_batch_enabled();
    const bool ple_batch = ple_on && ple_batch_env && strata::kernels::ple_native_postops_enabled() &&
                           (ss.ple.w.key_bf16 != nullptr || ss.ple.w.key_native_data != nullptr) &&
                           m.region_bytes / ((uint64_t) (3 * strata::kernels::NG_HC_DIM + N + 4) * 4 + (uint64_t) N * 2 + 4096) >= 64;
    const int32_t prev0[2] = {prev[0], prev[1]};
    auto ple_gather = [&m, &ss, tokens, n, prev0, C](int64_t c0, int buf, std::string& e) -> bool {
        const int64_t T = std::min(C, n - c0);
        auto at = [&](int64_t i) { return i < 2 ? prev0[i] : (int32_t) tokens[i - 2]; };   // prev0, then the tokens
        int32_t pv[2] = {at(c0), at(c0 + 1)};
        for (int64_t t = 0; t < T; ++t) {
            const int32_t tok = (int32_t) tokens[c0 + t];
            strata::kernels::ngram_rows(&tok, pv, 1, ss.ple.consts,
                                        m.ple_rows[buf].data() + t * strata::kernels::PLE_N_HEADS);
            pv[0] = pv[1];
            pv[1] = tok;
        }
        // STRATA_PLE_COMPACT=1: raw IQ4_NL or Q8_0 rows into the same pinned buffer; ple_land uploads and dequantizes on GPU.
        if (ple_compact_on() && m.ple_pageable[buf].empty() && m.ple_raw_dev != nullptr) {
            if (ss.ple.table->gather_raw_iq4nl(m.ple_rows[buf].data(), (size_t) T, (uint8_t*) m.ple_emb_host[buf])) {
                m.ple_compact[buf] = 1;
                return true;
            }
            if (ss.ple.table->gather_raw_q8_0(m.ple_rows[buf].data(), (size_t) T, (uint8_t*) m.ple_emb_host[buf])) {
                m.ple_compact[buf] = 2;
                return true;
            }
            if (m.ple_raw_row_cap >= (size_t) strata::kernels::PLE_ROW_BYTES_BF16 &&
                ss.ple.table->gather_raw_bf16(m.ple_rows[buf].data(), (size_t) T, (uint8_t*) m.ple_emb_host[buf])) {
                m.ple_compact[buf] = 3;
                return true;
            }
        }
        m.ple_compact[buf] = 0;
        return ss.ple.table->gather_batch(m.ple_rows[buf].data(), (size_t) T, m.ple_emb_host[buf], e);
    };
    std::string ple_next_err;
    std::future<bool> ple_next;             // declared after everything it reads: an early return waits for it
    int ple_buf = 0;

    if (hand_in_ == nullptr) stopped_at_ = -1;
    std::vector<int> tap_slot;
    // the taps of the layers THIS stage runs (the whole model without a split), at [row][its taps][n_embd]; on a split the callback of each stage
    // gets its own share and the engine lands them on the drafter's card
    const auto tap_style = tap_block_ ? core::tap_plan::Style::BlockInput : core::tap_plan::Style::Output;
    tap_local_ = core::tap_plan::stage_layers(tap_layers_, tap_style, (int) stage_lb_,
                                              (int) (stage_le_ < 0 ? g.n_layers : stage_le_), (int) g.n_layers);
    if (!tap_local_.empty()) {
        if (tap_dev_ == nullptr &&
            strata::rt::malloc((void**) &tap_dev_, (size_t) tap_cap_ * tap_local_.size() * (size_t) g.n_embd * 4) != strata::rt::Ok) {
            (void) strata::rt::last_error();
            tap_dev_ = nullptr;
            err = "prefill: the DFlash2 tap staging does not fit in VRAM";
            return false;
        }
        tap_slot.assign((size_t) g.n_layers, -1);
        for (size_t i = 0; i < tap_local_.size(); ++i) tap_slot[(size_t) tap_local_[i]] = (int) i;
    }
    const auto& la_pf = strata::kernels::loop_adapter();
    const bool loop_on = la_pf.loaded() && !loop_bypass_;
    const float eff_cd_omega = loop_on ? (loop_req_set_ ? loop_cd_omega_ : la_pf.cd_omega) : 0.0f;
    const bool eff_cd_thinking = loop_req_set_ ? loop_cd_thinking_ : la_pf.cd_thinking;
    std::vector<float> cd_omega_host;
    if (eff_cd_omega != 0.0f && cyc_cd_omega_ == nullptr) {
        cd_omega_host.resize((size_t) n, 0.0f);
        strata::kernels::loop_cd_fill_omega(tokens, n, eff_cd_omega, eff_cd_thinking, la_pf.think_start_id,
                                            la_pf.think_end_id, loop_cd_in_thinking_, cd_omega_host.data());
    }
    bool chunk_think_state = loop_cd_in_thinking_;
    for (int64_t c0 = 0; c0 < n; c0 += C) {
        if (should_stop && should_stop()) { err = "cancelled"; return false; }
        // the first stage: end the run before this chunk (every chunk before it is handed on; the caller's drain
        // waits for the later stages to read them)
        if (c0 > 0 && hand_in_ == nullptr && stop_at_chunk && stop_at_chunk()) {
            stopped_at_ = c0;
            break;
        }
        if (std::getenv("STRATA_TRACE")) {
            static Clock::time_point t0;   // process-wide: the stages run on different threads
            static bool set = false;
            if (!set) { t0 = Clock::now(); set = true; }
            const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            std::fprintf(stderr, "strata trace: prompt chunk %lld of %lld stage [%lld,%lld) %.1f ms\n", (long long) c0,
                         (long long) n, (long long) stage_lb_, (long long) stage_le_, ms);
            std::fflush(stderr);
        }
        const int64_t T = std::min(C, n - c0), p0 = pos0 + c0;
        // A fused layout carved with a tail (relayout's `tail`, loan_rules.hpp) holds MMQ's rows for that many tokens of a
        // chunk below the stream floor: a longer one would overrun GU / H / Xq / Hq (an illegal access, or a hang).  The
        // lend sizes the tail from the segment, so this is the clean error for anything that drifts from it.
        if (m.fused_bufs && T < stream_all_min() && T > tail_room()) {
            err = "prefill: a chunk of " + std::to_string((long long) T) + " tokens below the stream floor does not fit the fused layout's tail of " +
                  std::to_string((long long) tail_room()) + " tokens";
            return false;
        }
        // STRATA_KVA: this chunk is approximated in the layers at and after the split when its last position is
        // before the request's full-computation suffix; a chunk in the suffix runs the ordinary path everywhere.
        const bool kva_approx = kva_run && (p0 + T <= kva_frontier);
        const auto* bound = TerminalRead::current;
        const char* wide_prune_env = std::getenv("STRATA_PF_TERMINAL_PRUNE_WIDE");
        const bool wide_terminal = bound && (wide_prune_env != nullptr && wide_prune_env[0] != '\0' && std::strcmp(wide_prune_env, "0") != 0) &&
            ss.qsa_states && ss.qsa_alloc == 10 && !ss.qsa_states[9].kv_int8 &&
            !ss.qsa_states[9].kv_q4 && ss.qsa_states[9].k_pool && ss.qsa_states[9].v_pool &&
            qsa_fuse_gate() && std::getenv("STRATA_QSA_PA_V3") &&
            std::strcmp(std::getenv("STRATA_QSA_PA_V3"), "1") == 0;
        const bool terminal_ok = bound && bound->owner==this && bound->prune &&
            pos0==0 && n>=32768 && LB==0 && (LE==40 || LE<0) && g.n_layers==40 && g.n_qsa_layers()==10 &&
            on_chunk && !on_stage_chunk && !hand_in_ && !embd_rows && tap_layers_.empty() &&
            !kva_run && !kva.capture && !std::getenv("STRATA_QSA_DUMP") &&
            !std::getenv("STRATA_PREFILL_DUMP_R") && !std::getenv("STRATA_PREFILL_DUMP_R_ALL") &&
            !loop_on &&
            ss.qsa_states && ss.qsa_alloc==10 && (ss.qsa_states[9].kv_int8 || wide_terminal) && ss.qsa_states[9].kv_mode==0 && !ss.qsa_states[9].kv_rot &&
            !ss.qsa_states[9].kv_hybrid && !std::getenv("STRATA_PROMPT_ATTN_OLD");
        const int64_t ignored = terminal_ok ? std::clamp<int64_t>(bound->first-p0,0,T) : 0;
        const bool prune_all = ignored==T && bound->prune;
        int64_t pruned_rows=0;
        if (kva_approx) {
            kva_positions += T;
            ++kva_chunks;
            kva_floor_ = p0 + T;   // the chunks are a prefix of the run: this is the first position with real rows
        }
        core::progress_at("reading the prompt (batched): preparing the chunk from token", p0);   // #251
        // DFlash2 prompt taps: the rows of this chunk at positions >= tap_first_ (the drafter looks back one window)
        const int64_t tap_t0 = tap_dev_ != nullptr && !tap_local_.empty() ? std::min<int64_t>(T, std::max<int64_t>(0, tap_first_ - p0)) : T;
        const int64_t tap_rows = T - tap_t0;
        if (tap_rows > tap_cap_) { err = "prefill: the DFlash2 tap staging is smaller than the chunk's tapped rows"; return false; }
        int64_t land_t0 = 0, land_rows = 0;
        if (tap_land_stride_ > 0 && tap_land_end_ > p0 && !tap_local_.empty() && on_landmark_taps) {
            const int64_t l_end = std::min<int64_t>(p0 + T, tap_land_end_);
            const int64_t l_p0 = ((p0 + tap_land_stride_ - 1) / tap_land_stride_) * tap_land_stride_;
            if (l_p0 < l_end) {
                land_t0 = l_p0 - p0;
                land_rows = (l_end - l_p0 + tap_land_stride_ - 1) / tap_land_stride_;
                if (land_rows > tap_land_cap_) {
                    if (tap_land_dev_ != nullptr) { strata::rt::free(tap_land_dev_); tap_land_dev_ = nullptr; tap_land_cap_ = 0; }
                    const int64_t need_cap = std::max<int64_t>(2048, land_rows);
                    if (strata::rt::malloc((void**) &tap_land_dev_, (size_t) need_cap * tap_local_.size() * (size_t) N * 4) == strata::rt::Ok) {
                        tap_land_cap_ = need_cap;
                    } else {
                        (void) strata::rt::last_error();
                        land_rows = 0;
                    }
                }
            }
        }
        if (cyc_vis_ == nullptr || cyc_vis_->owner_first) ++stats_.chunks;
        pt.mark(kPfStart, cs);
        const auto tsetup = Clock::now();
        // ---- embeddings, broadcast to the four streams - or, in a later stage of a layer split, the rows the
        // previous stage handed on
        if (hand_in_ != nullptr && hand_ev_ != nullptr && hand_pieces_ > 0) {
            // STRATA_HANDOFF_PIPE: each piece's upload waits on the GPU for its download on the stage before.  The
            // stage before split the chunk it handed on (n rows); one chunk here is all of it, otherwise (a smaller
            // chunk here) every piece is waited for before the one copy.
            const auto* ev = static_cast<const strata::rt::Event*>(hand_ev_);
            const bool whole = c0 == 0 && T == n;
            bool ok = true;
            for (int i = 0; ok && i < hand_pieces_; ++i) {
                int64_t r0 = 0, nr = 0;
                handoff_piece(n, hand_pieces_, i, r0, nr);
                ok = strata::rt::stream_wait_event(m.cs, ev[i], 0) == strata::rt::Ok;
                if (ok && whole && nr > 0)
                    ok = strata::rt::memcpy_async(m.R + (size_t) r0 * D, hand_in_ + (size_t) r0 * D, (size_t) nr * D * 4,
                                         strata::rt::CopyHostToDevice, m.cs) == strata::rt::Ok;
            }
            if (ok && !whole)
                ok = strata::rt::memcpy_async(m.R, hand_in_ + (size_t) c0 * D, (size_t) T * D * 4, strata::rt::CopyHostToDevice,
                                     m.cs) == strata::rt::Ok;
            if (!ok) {
                err = std::string("prefill: the layer split's hand-off upload failed (STRATA_HANDOFF_PIPE): ") +
                      strata::rt::error_string(strata::rt::last_error());
                return false;
            }
        } else if (hand_in_ != nullptr && hand_in_ == m.R && hand_ev_ != nullptr) {
            // Async NVLink P2P stage hand-off: wait on the previous stage's copy event on the GPU stream
            const auto* ev = static_cast<const strata::rt::Event*>(hand_ev_);
            if (strata::rt::stream_wait_event(m.cs, *ev, 0) != strata::rt::Ok) {
                err = std::string("prefill: the layer split's P2P hand-off wait failed: ") +
                      strata::rt::error_string(strata::rt::last_error());
                return false;
            }
        } else if (hand_in_ != nullptr && hand_in_ != m.R) {
            if (strata::rt::memcpy_async(m.R, hand_in_ + (size_t) c0 * D, (size_t) T * D * 4, strata::rt::CopyHostToDevice, m.cs) !=
                strata::rt::Ok) {
                err = "prefill: the layer split's hand-off upload failed";
                return false;
            }
        }
        // a cyclic visit on a later pass: the previous pass's core output - the handed-in rows themselves on the wrap
        // into the core's first stage, else relayed beside them (the workspace entry overwrites R: never an alias)
        if (cyc_vis_ != nullptr && cyc_vis_->mprev_in != 0 &&
            (cyc_vis_->mprev_in == 1
                 ? strata::rt::memcpy_async(m.R_mprev, m.R, (size_t) T * D * 4, strata::rt::CopyDeviceToDevice, m.cs)
                 : strata::rt::memcpy_async(m.R_mprev, cyc_mprev_in_, (size_t) T * D * 4, strata::rt::CopyHostToDevice, m.cs)) != strata::rt::Ok) {
            err = "prefill: the cyclic layer split's m_prev upload failed";
            return false;
        }
        // C-4: the whole chunk's rows in one gather (the same per-element arithmetic as the per-token path, so the
        // same bits); a chunk with picture rows, or a token outside the table, takes the per-token path
        bool batched = hand_in_ == nullptr && m.tok_dev != nullptr;
        const core::NativeEmbed* nemb = core::native_embed();
        const core::WeightRef* wemb = nemb ? nullptr : m.wt->find("token_embd.weight");
        if (batched && nemb == nullptr &&
            (wemb == nullptr || wemb->codebook_iq4nl || wemb->ne0 != g.n_embd || wemb->group_elems <= 0 ||
             (wemb->code_bits != 2 && wemb->code_bits != 4 && wemb->code_bits != 8)))
            batched = false;
        for (int64_t t = 0; batched && t < T; ++t) {
            const int64_t tok = tokens[c0 + t];
            if ((embd_rows && embd_rows[p0 + t]) || tok < 0 || (wemb && tok >= wemb->ne1)) batched = false;
            else m.tok_host[(size_t) t] = (int32_t) tok;
        }
        if (batched) {
            if (!m.tok_up.upload(m.tok_dev, m.tok_host.data(), (size_t) T, m.cs)) {
                err = "prefill: the token id upload failed";
                return false;
            }
            if (nemb) {
                nemb->gather_dev(m.tok_dev, T, m.emb, m.cs);
            } else {
                const auto* codes = (const uint8_t*) wemb->data;
                const auto* scales = (const float*) (codes + wemb->codes_bytes);
                const auto* offsets = wemb->has_offset ? (const float*) (codes + wemb->codes_bytes + wemb->scales_bytes)
                                                       : nullptr;
                strata::kernels::embedding_gather_dev(codes, scales, offsets, m.tok_dev, (int) T, wemb->ne0,
                                                      wemb->code_bits, wemb->code_bias, wemb->group_elems,
                                                      (uint64_t) (wemb->ne0 / (8 / wemb->code_bits)),
                                                      (uint64_t) (wemb->ne0 / wemb->group_elems), m.emb, m.cs);
            }
        }
        for (int64_t t = 0; hand_in_ == nullptr && !batched && t < T;) {
            const float* row = embd_rows ? embd_rows[p0 + t] : nullptr;
            if (row) {
                // #1996: the picture's rows live in the caller's (pageable) memory.  A run of consecutive rows is
                // gathered into one pinned slot and goes up as one copy; the slot is guarded by its event.
                const int64_t row_bytes = N * 4, run_max = std::max<int64_t>(1, (4 << 20) / row_bytes);
                int64_t t1 = t + 1;
                while (t1 < T && t1 - t < run_max && embd_rows[p0 + t1]) ++t1;
                void* stage = m.up_ring.acquire((size_t) ((t1 - t) * row_bytes));
                strata::rt::Error e = strata::rt::Ok;
                if (stage != nullptr) {
                    for (int64_t r = t; r < t1; ++r)
                        std::memcpy((char*) stage + (size_t) ((r - t) * row_bytes), embd_rows[p0 + r], (size_t) row_bytes);
                    e = m.up_ring.submit(m.emb + t * N, stage, (size_t) ((t1 - t) * row_bytes), m.cs);
                } else {   // no pinned RAM: row by row from the caller's memory, each waited for
                    for (int64_t r = t; r < t1 && e == strata::rt::Ok; ++r)
                        e = core::PinnedRing::direct(m.emb + r * N, embd_rows[p0 + r], (size_t) row_bytes, m.cs);
                }
                if (e != strata::rt::Ok) {
                    err = "prefill: the image embedding upload failed";
                    return false;
                }
                t = t1;
            } else {
                if (!core::embed_row(*m.wt, g, tokens[c0 + t], m.emb + t * N, m.cs, err)) return false;
                ++t;
            }
        }
        const bool use_r16 = (m.Rb16 != nullptr) && !m.f16_io && hand_in_ == nullptr && !gr_unfused()
                             && !loop_on
                             && (strata::kernels::cvec().n_embd == 0);
        if (hand_in_ == nullptr) {
            if (use_r16) gr_broadcast_r16(m.emb, m.Rb16, T, m.cs);
            else gr_broadcast(m.emb, m.R, T, m.cs);
        }
        // ---- the PLE rows of the whole chunk, one batched SSD request on a thread (see ple_gather).  A later chunk's
        // were read ahead during the previous chunk; the first chunk's are read beside layer 0 - they are needed from
        // layer 1 on, and gathering them here first left the GPU idle for the whole read (~0.4 s of a 32K prompt)
        if (ple_on && !ple_next.valid())
            ple_next = std::async(std::launch::async, [&ple_gather, &ple_next_err, c0, b = ple_buf] {
                static const bool unpin = strata::core::r9700_pf_active() &&
                                          strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_PLE_UNPIN", true);
                if (!unpin) strata::aux_cpus::pin_current_thread();
                return ple_gather(c0, b, ple_next_err);
            });
        bool ple_pending = ple_on;
        bool ple_pre_uploaded = false;
        if (ple_on && m.ple_copy != nullptr && m.ple_raw_free != nullptr &&
            strata::core::r9700_pf_active() && strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_PLE_ASYNC", true) &&
            ple_next.valid() && ple_next.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
            if (!ple_next.get()) {
                err = ple_next_err;
                return false;
            }
            if (!m.ple_compact[ple_buf] && m.ple_pageable[ple_buf].empty()) {
                if ((c0 > 0 && strata::rt::stream_wait_event(m.ple_copy, m.ple_raw_free, 0) != strata::rt::Ok) ||
                    strata::rt::memcpy_async(m.ple_emb, m.ple_emb_host[ple_buf], (size_t) T * N * 4, strata::rt::CopyHostToDevice, m.ple_copy) != strata::rt::Ok ||
                    strata::rt::event_record(m.ple_copied[ple_buf], m.ple_copy) != strata::rt::Ok) {
                    err = std::string("prefill: async PLE rows' upload failed: ") + strata::rt::error_string(strata::rt::last_error());
                    return false;
                }
                ple_pre_uploaded = true;
            } else {
                // Already consumed ple_next; fall through to normal upload in ple_land via already-fetched buffer
                ple_pre_uploaded = false;
                // Re-wrap true future so ple_land's ple_next.get() succeeds cleanly
                std::promise<bool> pr;
                pr.set_value(true);
                ple_next = pr.get_future();
            }
        }
        // the chunk's rows onto the device just before layer 1 reads them, and the next chunk's gather started
        auto ple_land = [&]() -> bool {
            if (!ple_pending) return true;
            ple_pending = false;
            const auto tp = Clock::now();
            if (ple_pre_uploaded) {
                if (strata::rt::stream_wait_event(m.cs, m.ple_copied[ple_buf], 0) != strata::rt::Ok) {
                    err = std::string("prefill: async PLE wait failed: ") + strata::rt::error_string(strata::rt::last_error());
                    return false;
                }
                if (c0 + C < n) {
                    if (strata::rt::event_sync(m.ple_copied[ple_buf ^ 1]) != strata::rt::Ok) {
                        err = std::string("prefill: the PLE rows' upload failed: ") + strata::rt::error_string(strata::rt::last_error());
                        return false;
                    }
                    ple_next = std::async(std::launch::async, [&ple_gather, &ple_next_err, c1 = c0 + C, b = ple_buf ^ 1] {
                        static const bool unpin = strata::core::r9700_pf_active() &&
                                                  strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_PLE_UNPIN", true);
                        if (!unpin) strata::aux_cpus::pin_current_thread();
                        return ple_gather(c1, b, ple_next_err);
                    });
                }
                ple_buf ^= 1;
                stats_.ms_ple += ms_since(tp);
                return true;
            }
            if (!ple_next.get()) {
                err = ple_next_err;
                return false;
            }
            // #1996: the pageable fallback (no RAM to pin) goes up through a pinned slot; the pinned buffers as before
            const int compact_fmt = m.ple_compact[ple_buf];
            const size_t raw_row_b = compact_fmt == 3   ? (size_t) strata::kernels::PLE_ROW_BYTES_BF16
                                     : compact_fmt == 2 ? (size_t) strata::kernels::PLE_ROW_BYTES_Q8_0
                                                        : (size_t) strata::kernels::PLE_ROW_BYTES;
            const size_t raw_bytes = (size_t) T * strata::kernels::PLE_N_HEADS * raw_row_b;
            // STRATA_PLE_COPY_STREAM: the raw rows go up on their own stream once the previous chunk's dequant has read
            // the buffer (ple_raw_free), and the compute stream waits for them (ple_copied) only at the dequant - the
            // DMA overlaps layer 0 instead of idling the compute queue.  ple_copied still marks that buffer's upload
            // done, on whichever stream ran it, for the host-side reuse guard below.
            const bool ple_side = compact_fmt != 0 && m.ple_copy != nullptr;
            const strata::rt::Stream ple_up = ple_side ? m.ple_copy : m.cs;
            if ((ple_side && strata::rt::stream_wait_event(m.ple_copy, m.ple_raw_free, 0) != strata::rt::Ok) ||
                (compact_fmt != 0
                     ? strata::rt::memcpy_async(m.ple_raw_dev, m.ple_emb_host[ple_buf], raw_bytes, strata::rt::CopyHostToDevice, ple_up)
                     : m.ple_pageable[ple_buf].empty()
                     ? strata::rt::memcpy_async(m.ple_emb, m.ple_emb_host[ple_buf], (size_t) T * N * 4, strata::rt::CopyHostToDevice, m.cs)
                     : m.up_ring.h2d(m.ple_emb, m.ple_emb_host[ple_buf], (size_t) T * N * 4, m.cs)) !=
                    strata::rt::Ok ||
                strata::rt::event_record(m.ple_copied[ple_buf], ple_up) != strata::rt::Ok ||
                (ple_side && strata::rt::stream_wait_event(m.cs, m.ple_copied[ple_buf], 0) != strata::rt::Ok)) {
                err = std::string("prefill: the PLE rows' upload failed: ") + strata::rt::error_string(strata::rt::last_error());
                return false;
            }
            if (compact_fmt != 0) {
                if (compact_fmt == 3) {
                    strata::kernels::ple_bf16_dequant(m.ple_raw_dev, T * strata::kernels::PLE_N_HEADS, m.ple_emb, m.cs);
                } else if (compact_fmt == 2) {
                    strata::kernels::ple_q8_0_dequant(m.ple_raw_dev, T * strata::kernels::PLE_N_HEADS, m.ple_emb, m.cs);
                } else {
                    strata::kernels::ple_iq4nl_dequant(m.ple_raw_dev, T * strata::kernels::PLE_N_HEADS, m.ple_emb, m.cs);
                }
                if (ple_side && strata::rt::event_record(m.ple_raw_free, m.cs) != strata::rt::Ok) {
                    err = std::string("prefill: the PLE rows' upload failed: ") + strata::rt::error_string(strata::rt::last_error());
                    return false;
                }
            }
            if (c0 + C < n) {
                // the other buffer's upload (a chunk ago) is done before the SSD thread refills it
                if (strata::rt::event_sync(m.ple_copied[ple_buf ^ 1]) != strata::rt::Ok) {
                    err = std::string("prefill: the PLE rows' upload failed: ") + strata::rt::error_string(strata::rt::last_error());
                    return false;
                }
                ple_next = std::async(std::launch::async, [&ple_gather, &ple_next_err, c1 = c0 + C, b = ple_buf ^ 1] {
                    static const bool unpin = strata::core::r9700_pf_active() &&
                                              strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_PLE_UNPIN", true);
                    if (!unpin) strata::aux_cpus::pin_current_thread();
                    return ple_gather(c1, b, ple_next_err);
                });
            }
            ple_buf ^= 1;
            stats_.ms_ple += ms_since(tp);
            return true;
        };
        for (int64_t t = 0; t < T; ++t) { prev[0] = prev[1]; prev[1] = (int32_t) tokens[c0 + t]; }
        // ---- the QSA step records of every position in the chunk
        for (int64_t t = 0; t < T; ++t) strata::kernels::qsa_step_fill(m.steps_host.data() + t * strata::kernels::kStepCount, p0 + t, s);
        if (!m.steps_up.upload(m.steps_dev, m.steps_host.data(), (size_t) T * strata::kernels::kStepCount, m.cs)) {
            err = "prefill: the QSA step records' upload failed";
            return false;
        }

        const bool chunk_think_before = chunk_think_state;
        if (next_ != nullptr && cyc_vis_ == nullptr && loop_on && eff_cd_thinking) {
            chunk_think_state = strata::kernels::loop_think_state_after(
                tokens + c0, T, la_pf.think_start_id, la_pf.think_end_id, chunk_think_before);
        }
        if (eff_cd_omega != 0.0f && m.cd_omega != nullptr) {
            const float* src_om = cyc_cd_omega_ != nullptr ? cyc_cd_omega_ : (cd_omega_host.data() + c0);
            if (strata::rt::memcpy_async(m.cd_omega, src_om, (size_t) T * sizeof(float), strata::rt::CopyHostToDevice, m.cs) !=
                strata::rt::Ok) {
                err = "prefill: LoopCD per-token omega upload failed";
                return false;
            }
        }
        const auto loop_plan =
            cyc_vis_ != nullptr ? cyc_vis_->steps
                                : strata::kernels::build_loop_schedule(g.n_layers, g.qsa_interval, LB, LE, loop_bypass_);
        int64_t qsa_index = 0, gdn_index = 0;
        for (int64_t l = 0; l < LB; ++l) (m.topology.is_qsa(l) ? qsa_index : gdn_index) += 1;
        int64_t kv_pending = -1;
        auto kv_prefetch_after = [&](int64_t layer, int64_t ordinal) -> bool {
            if (!kv_prefetch || p0 <= 0 || loop_on) return true;
            if (kv_pending >= 0) return true;   // one staging pool: the pending prefetch has not been consumed yet
            for (int64_t l = layer; l < LE; ++l) {
                if (!m.topology.is_qsa(l)) continue;
                const core::QsaState& state = ss.qsa_states[ordinal];
                if (state.kv_mode != 1) { ++ordinal; continue; }
                // Reuse one KV pool only after its last attention reader completes. The next layer's
                // [0, p0) host prefix is immutable throughout this chunk; its new rows are appended later.
                if (strata::rt::event_record(m.kv_released, cs) != strata::rt::Ok ||
                    strata::rt::stream_wait_event(m.kv_copy, m.kv_released, 0) != strata::rt::Ok) {
                    err = "prefill: releasing KV staging pool";
                    return false;
                }
                strata::kernels::kv_stage_from_host(pools_of(m.stage, m.ident_table, state.storage), state.host,
                    core::qsa_kv_format(state), (p0 + s.page_size - 1) / s.page_size, s, m.kv_copy);
                if (strata::rt::peek_error() != strata::rt::Ok ||
                    strata::rt::event_record(m.kv_ready, m.kv_copy) != strata::rt::Ok) {
                    err = "prefill: enqueueing KV prefetch";
                    return false;
                }
                kv_pending = ordinal;
                ++kv_prefetches;
                break;
            }
            return true;
        };
        if (!kv_prefetch_after(LB, qsa_index)) return false;
        // step 3: this chunk's stream - every non-resident expert of every layer, layer by layer in id order (entry
        // k lands in ring slot k % ring); a copy is issued once the entry `ring` before it is consumed (its slot's
        // `used` event recorded), so the copy stream never waits on an event that is not queued yet
        const strata::kernels::cpu::ExpertLayout& lay0 = strata::kernels::cpu::expert_layout();
        const bool stream_all = m.ring > STAGE && T >= stream_all_min() && m.src != nullptr;
        // the CPU share: this chunk takes the pool if no other stage of a layer split has it now (released at the end
        // of the chunk, after the last layer's CPU thread is joined)
        struct PoolHold {
            bool held = false;
            ~PoolHold() { if (held) g_cpu_pool_busy.store(false, std::memory_order_release); }
        } pool_hold;
        if (cpu_pool_ != nullptr && cpu_share_on() && !stream_all && !pipe_chunked &&
            !g_share_blocked.load(std::memory_order_acquire)) {
            bool expect = false;
            pool_hold.held = g_cpu_pool_busy.compare_exchange_strong(expect, true, std::memory_order_acq_rel);
        }
        const bool ps_on = stream_all && m.pp && m.pp->ps_frac > 0.0;
        if (m.pp && !ps_on) m.pp->ps_flag.clear();
        // multi-GPU: the peer's ring - issue its copies up to `limit` / give entries back (the peer device is current)
        auto p_issue_until = [&](size_t limit) {
            PeerPrefill& P = *m.pp;
            limit = std::min(limit, P.pseq.size());
            while (P.p_issued < limit) {
                const PeerPrefill::PsEntry& en = P.pseq[P.p_issued];
                const size_t sl = P.p_issued % (size_t) P.RP;
                if (P.plive[sl]) strata::rt::stream_wait_event(P.s_cp, P.pused[sl], 0);
                strata::rt::memcpy_async(P.pstage[sl], en.blob, (size_t) strata::kernels::cpu::expert_layout().blob_bytes(en.l),
                                strata::rt::CopyHostToDevice, P.s_cp);
                strata::rt::event_record(P.pcopied[sl], P.s_cp);
                P.plive[sl] = 1;
                ++P.p_issued;
            }
        };
        auto p_release_to = [&](size_t sidx_arg, int32_t e_stop, strata::rt::Stream ps) {
            PeerPrefill& P = *m.pp;
            while (P.pk < P.pseq_start[sidx_arg + 1] && P.pseq[P.pk].e < e_stop) {
                strata::rt::event_record(P.pused[P.pk % (size_t) P.RP], ps);
                ++P.pk;
                p_issue_until(P.pk + (size_t) P.RP);
            }
        };
        struct StreamEntry { int32_t l, e; const uint8_t* blob; int job; };
        std::vector<StreamEntry> seq;
        std::vector<size_t> seq_start;
        size_t issued = 0, consumed = 0;
        if (stream_all) {
            seq_start.assign(loop_plan.size() + 1, 0);
            std::vector<Stager::Job> js;
            if (ps_on) {
                m.pp->pseq.clear();
                m.pp->pseq_start.assign(loop_plan.size() + 1, 0);
                m.pp->ps_flag.assign((size_t) g.n_layers * m.g->n_expert, 0);
                m.pp->p_issued = m.pp->pk = 0;
            }
            double ps_acc = 0.0;
            // STRATA_KVA: a layer that will not run its MoE half must not queue expert transfers either - the
            // transfer plan is where the avoidable cost lives (the research handoff's "expert transfers must be
            // skipped too").  `kva_skips_layer` is the one place the two conditions meet.
            auto kva_skips_layer = [&](int64_t l) {
                return kva_approx && !loop_on && l >= kva_split &&
                       (kva.only == KvaConfig::Only::All ||
                        (kva.only == KvaConfig::Only::Gdn) == !m.topology.is_qsa(l));
            };
            for (size_t si = 0; si < loop_plan.size(); ++si) {
                const int64_t l = loop_plan[si].layer;
                seq_start[si] = seq.size();
                if (ps_on) m.pp->pseq_start[si] = m.pp->pseq.size();
                if (kva_skips_layer(l) || (prune_all && l==39)) continue;   // no transfer for a layer whose MoE half is skipped
                for (int32_t e = 0; e < m.g->n_expert; ++e) {
                    if (m.host_res && m.cache && m.host_res[(size_t) l * m.g->n_expert + e] >= 0) continue;
                    if (m.pp && m.pp->peer && m.pp->peer->has(l, e)) continue;   // multi-GPU: computed on (or read from) the peer
                    int job = -1;
                    const uint8_t* b = nullptr;
                    if (m.src->transient(l, e)) {   // CS-T: copied by the source into the stager's buffer
                        job = (int) js.size();
                        js.push_back({nullptr, (size_t) lay0.blob_bytes(l), m.src, (int32_t) l, e});
                    } else {
                        b = m.src->blob_stable(l, e);
                        if (!b) { err = "prefill: expert source has no blob"; return false; }
                        if (ps_on && m.src->pinned(l, e)) {   // multi-GPU: every ps_frac-th one goes to the peer's ring
                            ps_acc += m.pp->ps_frac;
                            if (ps_acc >= 1.0) {
                                ps_acc -= 1.0;
                                m.pp->pseq.push_back({(int32_t) l, e, b});
                                m.pp->ps_flag[(size_t) l * m.g->n_expert + e] = 1;
                                continue;
                            }
                        }
                        if (!m.src->pinned(l, e)) {
                            job = (int) js.size();
                            js.push_back({b, (size_t) lay0.blob_bytes(l)});
                        }
                    }
                    seq.push_back({(int32_t) l, e, b, job});
                }
            }
            seq_start[loop_plan.size()] = seq.size();
            if (ps_on) m.pp->pseq_start[loop_plan.size()] = m.pp->pseq.size();
            m.stager->start(std::move(js));
        }
        struct StagerDone {
            Stager* st;
            ~StagerDone() { if (st) st->finish(); }
        } chunk_stager_done{stream_all ? m.stager.get() : nullptr};
        auto issue_until = [&](size_t limit) {
            limit = std::min(limit, seq.size());
            while (issued < limit) {
                const StreamEntry& en = seq[issued];
                const int sl = (int) (issued % (size_t) m.ring);
                const auto th = Clock::now();
                const size_t bytes = (size_t) lay0.blob_bytes(en.l);
                if (m.stage_live[sl]) strata::rt::stream_wait_event(m.copy, m.used[m.used_of[sl]], 0);
                m.pp_tracker.note_stg_slot(sl);
                if (en.job < 0) {
                    strata::rt::memcpy_async(m.stage_dev[sl], en.blob, bytes, strata::rt::CopyHostToDevice, m.copy);
                    ++stats_.experts_dma;
                } else {
                    const uint8_t* hb = m.stager->wait(en.job);
                    strata::rt::memcpy_async(m.stage_dev[sl], hb, bytes, strata::rt::CopyHostToDevice, m.copy);
                    m.stager->issued_one(en.job, m.copy);
                }
                strata::rt::event_record(m.copied[sl], m.copy);
                m.stage_live[sl] = true;
                stats_.ms_experts_host += ms_since(th);
                ++stats_.experts_streamed;
                ++issued;
            }
        };
        // D-5: the stream is issued by its own host thread, so the thread launching the layers' kernels never waits
        // behind a host copy of an unpinned blob (that wait left the GPU idle: the 'wait copy' / 'dequant' time of the
        // i-quant prompts).  The same copies in the same order into the same slots, and a slot is refilled only once
        // the compute stream has recorded that it is done with it: the same results.  STRATA_PREFILL_ISSUER=0: inline.
        static const bool issuer_on = [] {
            const char* v = std::getenv("STRATA_PREFILL_ISSUER");
            return v == nullptr || std::atoi(v) != 0;
        }();
        static const int copy_event_every = [] {
            const char* v = std::getenv("STRATA_PREFILL_COPY_EVENT_EVERY");
            return strata::prefill::copy_event_every_from(v ? std::atoi(v) : 1);
        }();
        static const bool copy_wait_dedupe = [] {
            const char* v = std::getenv("STRATA_PREFILL_COPY_WAIT_DEDUPE");
            return v != nullptr && std::atoi(v) != 0;
        }();
        // STRATA_PREFILL_ROUTED_STREAM=1 (opt-in, routed_stream.hpp): the issuer keeps at most a few copies queued
        // ahead of the link (STRATA_PREFILL_ROUTED_STREAM_DEPTH, default 16), each layer's routing is published once
        // its router has run (host grouping below), and an entry not yet issued that no token of the chunk routes to
        // is dropped.  Routed entries are copied as below, into the same slots: the same bits.  The threaded issuer
        // on one GPU only (no peer prompt ring), and not with STRATA_PREFILL_COPY_EVENT_EVERY > 1 or
        // STRATA_PREFILL_COPY_WAIT_DEDUPE=1, whose copy records the routed walk does not write (routed_stream::eligible);
        // unset, nothing here runs and the loop below is the walk.  Declared
        // before the issuer thread, so they outlive it on every return (IssuerJoin joins it first).
        const bool rs_env = m.routed_upload;
        const int rs_depth = m.upload_depth;
        const bool rs_on = !loop_on && rs_env && routed_stream::eligible(
            stream_all, issuer_on, m.pp != nullptr, copy_event_every, copy_wait_dedupe);
        routed_stream::RouteGate rs_gate;
        size_t rs_dropped = 0;
        if (rs_on) {
            rs_gate.reset(g.n_layers, (int32_t) m.g->n_expert);
            if (static bool said = false; !said) {
                said = true;
                std::fprintf(stderr, "strata: STRATA_PREFILL_ROUTED_STREAM=1: a streamed prompt chunk drops the experts no token "
                                     "routes to before they are copied (at most %d copies queued ahead of the link)\n", rs_depth);
            }
        } else if (rs_env && stream_all) {
            if (static bool said_off = false; !said_off) {
                said_off = true;
                std::fprintf(stderr, "strata: STRATA_PREFILL_ROUTED_STREAM=1 is not used: %s\n",
                             routed_stream::held_off(issuer_on, m.pp != nullptr, copy_event_every, copy_wait_dedupe));
            }
        }
        std::atomic<size_t> a_issued{0}, a_consumed{0};
        std::atomic<bool> a_stop{false};
        double iss_ms = 0;
        int64_t iss_streamed = 0, iss_dma = 0;
        std::thread issuer;
        struct IssuerJoin {
            std::atomic<bool>* stop;
            std::thread* t;
            ~IssuerJoin() { if (t->joinable()) { stop->store(true); t->join(); } }
        } issuer_join{&a_stop, &issuer};
        const bool threaded_issue = stream_all && issuer_on && !seq.empty();
        // Opt-in, the threaded issuer only: under WDDM every cudaEventRecord and cross-stream wait is a
        // submission of its own (~80 / ~45 us each on a 6900 XT under Windows 11, ~3 / ~0 us on Linux), and the
        // streamed walk paid one record and one wait per expert although a group gathers after ONE wait on its last
        // copy and is released by ONE event.  STRATA_PREFILL_COPY_EVENT_EVERY=N records the copied event every N-th
        // entry (and before the issuer waits, and on the last), and the consumer waits on the first recorded entry at or
        // after the one it needs (the copy stream is in order).  STRATA_PREFILL_COPY_WAIT_DEDUPE=1 skips the copy
        // stream's wait on a slot's release event when the previous slot was released by the same event (one flush).
        // The same copies into the same slots: the same bytes.
        const bool sparse_copied = threaded_issue && copy_event_every > 1;
        if (threaded_issue && (sparse_copied || copy_wait_dedupe)) {
            static bool said = false;
            if (!said) {
                said = true;
                std::fprintf(stderr, "strata: prompt copies: a copied event every %d streamed experts "
                                     "(STRATA_PREFILL_COPY_EVENT_EVERY), %s (STRATA_PREFILL_COPY_WAIT_DEDUPE)\n",
                             copy_event_every, copy_wait_dedupe ? "one wait per release event" : "a wait per slot");
            }
        }
        std::vector<std::atomic<int64_t>> rec_of(sparse_copied ? (size_t) m.ring : 0);   // the entry a slot's event marks
        for (auto& r : rec_of) r.store(-1, std::memory_order_relaxed);
        std::atomic<size_t> a_rec{0};   // 1 + the last entry whose copied event is recorded
        int64_t iss_waits = 0, iss_dedup = 0;
        if (threaded_issue) {
            issuer = std::thread([&] {
                strata::platform::name_this_thread("strata-issue");
                strata::aux_cpus::pin_current_thread();
                const core::OnDevice od(m.device);
                if (rs_on) {
                    auto ops = routed_stream::make_ops(
                        [&] { return a_consumed.load(std::memory_order_acquire); },
                        [&] { return a_stop.load(std::memory_order_acquire); },
                        [&](int sl) { return strata::rt::event_query(m.copied[sl]) != strata::rt::ErrorNotReady; },
                        [](const StreamEntry& en) { return en.job < 0; },
                        [&](size_t idx, int sl) {   // the copy of the loop below, unchanged
                            const StreamEntry& en = seq[idx];
                            const auto th = Clock::now();
                            const size_t bytes = (size_t) lay0.blob_bytes(en.l);
                            if (m.stage_live[sl]) strata::rt::stream_wait_event(m.copy, m.used[m.used_of[sl]], 0);
                            m.pp_tracker.note_stg_slot(sl);
                            if (en.job < 0) {
                                strata::rt::memcpy_async(m.stage_dev[sl], en.blob, bytes, strata::rt::CopyHostToDevice, m.copy);
                                ++iss_dma;
                            } else {
                                const uint8_t* hb = m.stager->wait(en.job);
                                strata::rt::memcpy_async(m.stage_dev[sl], hb, bytes, strata::rt::CopyHostToDevice, m.copy);
                                m.stager->issued_one(en.job, m.copy);
                            }
                            strata::rt::event_record(m.copied[sl], m.copy);
                            m.stage_live[sl] = true;
                            iss_ms += ms_since(th);
                            ++iss_streamed;
                        },
                        [] { std::this_thread::yield(); });
                    rs_dropped = routed_stream::issue_walk(seq, (size_t) m.ring, rs_depth, rs_gate, a_issued, ops).dropped;
                    return;
                }
                int64_t last_rec = -1;   // sparse_copied: the last entry whose copied event is recorded
                int prev_rel = -1;       // dedupe: the release event the copy stream waited on for the previous entry
                auto record = [&](size_t i) {
                    strata::rt::event_record(m.copied[i % (size_t) m.ring], m.copy);
                    rec_of[i % (size_t) m.ring].store((int64_t) i, std::memory_order_release);
                    a_rec.store(i + 1, std::memory_order_release);
                    last_rec = (int64_t) i;
                };
                // before the issuer waits: what it issued is covered, so no consumer waits on an entry with no event
                auto cover = [&](size_t idx) { if (sparse_copied && idx > 0 && last_rec < (int64_t) idx - 1) record(idx - 1); };
                for (size_t idx = 0; idx < seq.size(); ++idx) {
                    while (idx >= a_consumed.load(std::memory_order_acquire) + (size_t) m.ring) {
                        cover(idx);
                        if (a_stop.load(std::memory_order_acquire)) return;
                        std::this_thread::yield();
                    }
                    const StreamEntry& en = seq[idx];
                    const int sl = (int) (idx % (size_t) m.ring);
                    const auto th = Clock::now();
                    const size_t bytes = (size_t) lay0.blob_bytes(en.l);
                    if (m.stage_live[sl]) {
                        // Both this slot and the previous one must have been released in THIS walk (idx - 1 >= ring: the
                        // previous slot's event of an earlier walk could be re-recorded by this walk's first flush), and
                        // the ring must be longer than one MMQ group (a flush of a whole ring would re-record the event
                        // after the previous slot's wait).  Then the same event means the same flush, and the wait for
                        // the previous slot already covers this one.
                        const int rel = m.used_of[sl];
                        if (copy_wait_dedupe && strata::prefill::copy_wait_dedupe_ok(idx, m.ring, MMQ_GROUP, rel, prev_rel)) {
                            ++iss_dedup;
                        } else {
                            strata::rt::stream_wait_event(m.copy, m.used[rel], 0);
                            ++iss_waits;
                        }
                        prev_rel = rel;
                    } else {
                        prev_rel = -1;
                    }
                    m.pp_tracker.note_stg_slot(sl);
                    if (en.job < 0) {
                        strata::rt::memcpy_async(m.stage_dev[sl], en.blob, bytes, strata::rt::CopyHostToDevice, m.copy);
                        ++iss_dma;
                    } else {
                        cover(idx);   // the stager may make the issuer wait
                        const uint8_t* hb = m.stager->wait(en.job);
                        strata::rt::memcpy_async(m.stage_dev[sl], hb, bytes, strata::rt::CopyHostToDevice, m.copy);
                        m.stager->issued_one(en.job, m.copy);
                    }
                    if (!sparse_copied) strata::rt::event_record(m.copied[sl], m.copy);
                    else if (strata::prefill::copy_event_due(idx, seq.size(), copy_event_every)) record(idx);
                    m.stage_live[sl] = true;
                    iss_ms += ms_since(th);
                    ++iss_streamed;
                    a_issued.store(idx + 1, std::memory_order_release);
                }
            });
        } else if (stream_all) {
            issue_until((size_t) m.ring);   // layer 0's first experts, behind the embedding and the PLE
        }
        // the consumer's side: entry k's copy is on the copy stream (the thread issued it), then k is given back
        auto wait_issued = [&](size_t k) {
            if (!threaded_issue) return;
            while (a_issued.load(std::memory_order_acquire) <= k) std::this_thread::yield();
        };
        // the compute stream waits for entry k's copy: on its slot's event (`slot`, as before this switch existed), or
        // (sparse_copied) on the first recorded entry at or after it.  That event's slot cannot be re-recorded before k
        // is given back (the issuer stays a ring ahead).
        auto wait_copied = [&](size_t k, size_t slot) {
            if (!sparse_copied) {
                strata::rt::stream_wait_event(m.cs, m.copied[slot], 0);
                return;
            }
            while (a_rec.load(std::memory_order_acquire) <= k) std::this_thread::yield();
            const size_t hi = a_rec.load(std::memory_order_acquire);
            // (hi - 1 is always recorded, so the last entry is only the fallback that covers k all the same)
            const size_t r = strata::prefill::copy_event_entry(k, hi, [&](size_t e) {
                return rec_of[e % (size_t) m.ring].load(std::memory_order_acquire) == (int64_t) e;
            });
            strata::rt::stream_wait_event(m.cs, m.copied[r % (size_t) m.ring], 0);
        };
        size_t given_upto = 0;   // STRATA_I8_DEFER: the last count handed back to the stager
        auto give_back = [&](size_t upto) {
            given_upto = upto;
            if (threaded_issue) a_consumed.store(upto, std::memory_order_release);
            else issue_until(upto + (size_t) m.ring);
        };
        if (ps_on) {
            int pd = 0;
            strata::rt::get_device(&pd);
            strata::rt::set_device(m.pp->dev);
            p_issue_until((size_t) m.pp->RP);
            strata::rt::set_device(pd);
        }
        host_setup_ms += ms_since(tsetup);
        bool normed = false;   // F-2: the previous half's write already normed R for this half (grs, xn16)
        bool inj_ready = false;   // K9-C2: the previous half's write already computed this half's inj into inj_cur
        float* inj_cur = m.inj;
        float* inj_alt = m.inj_next;
        // #579 #613 (opt-in diagnosis, STRATA_PF_STEP_SYNC=1): the compute and copy streams are waited for after each
        // step named below, a step that took over 250 ms is logged, and a stall's report names the step it is in.
        // Slower (a sync per step); the bytes are the same.
        static const bool step_sync = [] { const char* e = std::getenv("STRATA_PF_STEP_SYNC"); return e && e[0] == '1'; }();
        auto pf_step = [&](const char* what, int64_t layer) {
            if (!step_sync) return;
            core::progress_at(what, layer, p0);
            const auto ts = Clock::now();
            const strata::rt::Error a = strata::rt::stream_sync(m.cs), b = strata::rt::stream_sync(m.copy);
            const double ms = ms_since(ts);
            if (ms > 250.0 || a != strata::rt::Ok || b != strata::rt::Ok)
                std::fprintf(stderr, "strata pf-step: chunk from token %lld, layer %lld: %s took %.0f ms (%s / %s)\n",
                             (long long) p0, (long long) layer, what, ms, strata::rt::error_string(a), strata::rt::error_string(b));
        };
        // STOP between two layers (STRATA_STOP_LAYERS=0: only between chunks, as before).  A cancelled batched read keeps none
        // of its session, only the checkpoints saved before it (generate.cpp: pp_exact), so the chunk is given up where it is:
        // the expert copies end, then this card finishes what was queued, so the next request starts on a quiet card.
        static const bool stop_in_chunk = [] {
            const char* v = std::getenv("STRATA_STOP_LAYERS");
            return v == nullptr || std::atoi(v) != 0;
        }();
        for (size_t sidx = 0; sidx < loop_plan.size(); ++sidx) {
            const strata::kernels::LoopStep& stp = loop_plan[sidx];
            const int64_t l = stp.layer;
            const int pass = stp.pass;
            if (sidx > 0 && stop_in_chunk && should_stop && should_stop()) {
                a_stop.store(true, std::memory_order_release);
                if (issuer.joinable()) issuer.join();
                if (stream_all) m.stager->finish();
                if (m.pp != nullptr && m.pp->s != nullptr) {
                    const core::OnDevice od(m.pp->dev);
                    (void) strata::rt::stream_sync(m.pp->s);
                    if (m.pp->s_out != nullptr) (void) strata::rt::stream_sync(m.pp->s_out);
                }
                (void) strata::rt::device_sync();
                std::fprintf(stderr, "strata prefill: stopped in the chunk from token %lld before layer %lld (STOP)\n",
                             (long long) p0, (long long) l);
                err = "cancelled";
                return false;
            }
            core::progress_beat();   // the serve watchdog: a prompt chunk of 8192 tokens is still moving
            if (sidx > 0) pf_step("reading the prompt (batched, step sync): the experts and the rest of layer", loop_plan[sidx - 1].layer);
            core::progress_at("reading the prompt (batched): layer", l, p0);   // #251: a stall names layer and chunk
            const core::LayerView v(*m.wt, l);
            // STRATA_KVA: `kva_layer` means this layer's output has no consumer left for this chunk, so only its
            // state advances; `kva_subst` means the block input itself is replayed from a capture (oracle mode).
            const bool kva_layer = kva_approx && !loop_on && l >= kva_split &&
                                   (kva.only == KvaConfig::Only::All ||
                                    (kva.only == KvaConfig::Only::Gdn) == !m.topology.is_qsa(l));
            // STRATA_KVA_SKIP=moe: the layer's attention half (GDN or QSA, outputs included) runs in full and only the MoE
            // half is skipped; `kva_state_only` is the default form, where only the state advances
            const bool kva_moe_only = kva_layer && kva.skip == KvaConfig::Skip::Moe;
            const bool kva_state_only = kva_layer && !kva_moe_only;
            const bool kva_subst = kva_layer && kva.mode == KvaConfig::Mode::Oracle;
            const bool kva_cap_layer = !loop_on && kva.capture && LB == 0 && (LE < 0 || LE == g.n_layers) && l >= kva_split;
            if (pass == 0 && l == std::max<int64_t>(LB, 1)) {   // the PLE rows, read from layer 1 on (a wait for the SSD read of the first chunk lands on "ple")
                pt.mark(kPfPle, cs);
                if (!ple_land()) return false;
            }
            // ---- the PLE block at layer 1, token by token (its conv reads the previous tokens' rows)
            if (l == 1 && pass == 0 && ple_on && ple_batch) {
                // the whole chunk at once, in sub-batches carved from the idle scratch region: the key and value
                // projections as GEMMs (a token at a time they re-read ~52 MB of BF16 key per token on the IQ
                // files), the rest with the per-token kernels' arithmetic (native_ple_postops_batch)
                pt.mark(kPfPle, cs);
                const auto tp = Clock::now();
                const strata::kernels::PleWeights& pw = ss.ple.w;
                constexpr int64_t HD = strata::kernels::NG_HC_DIM;
                const uint64_t per_token = (uint64_t) (3 * HD + N + 4) * 4 + (uint64_t) N * (bf16x2(m.f16_io) ? 4 : 2) + 4096;
                const int64_t ple_cap = ple_batch_cap();
                if (ple_cap > 0) ple_batch_cap_log_once(ple_cap);
                const int64_t SB = ple_batch_size(T, m.region_bytes, per_token, ple_cap);
                if (SB <= 0) { err = "prefill PLE: scratch region too small for one token"; return false; }
                for (int64_t s0 = 0; s0 < T; s0 += SB) {
                    const int64_t nb = std::min(SB, T - s0);
                    uint8_t* q = m.region;
                    auto carve_f = [&](size_t n) { float* p = (float*) q; q += (n * 4 + 255) & ~(size_t) 255; return p; };
                    float* key = carve_f((size_t) nb * HD);
                    float* qn = carve_f((size_t) nb * HD);
                    float* gated = carve_f((size_t) nb * HD);
                    float* val = carve_f((size_t) nb * N);
                    float* gate = carve_f((size_t) nb * 4);
                    uint16_t* e16 = (uint16_t*) carve_f((size_t) nb * N / 2);
                    uint16_t* e16_lo = bf16x2(m.f16_io) ? (uint16_t*) carve_f((size_t) nb * N / 2) : nullptr;
                    const float* emb = m.ple_emb + s0 * N;
                    if (pw.key_bf16 != nullptr) {
                        to_bf16(emb, e16, nb * N, m.cs, e16_lo);
                        m.gemm.bf16(e16, pw.key_bf16, key, nb, HD, N);
                        if (e16_lo) m.gemm.bf16(e16_lo, pw.key_bf16, key, nb, HD, N, 0, 1.0f);
                    } else if (strata::core::r9700_pf_fast() && !e16_lo && m.gemm.w16_bf16_cached(pw.key_native_data)) {
                        to_bf16(emb, e16, nb * N, m.cs, nullptr);
                        m.gemm.native(e16, pw.key_native_type, pw.key_native_data, key, nb, HD, N, 0, 0.0f, 0, e16);
                    } else {
                        to_f16(emb, e16, nb * N, m.cs);
                        m.gemm.native(e16, pw.key_native_type, pw.key_native_data, key, nb, HD, N);
                        to_bf16(emb, e16, nb * N, m.cs, e16_lo);
                    }
                    m.gemm.bf16(e16, pw.value_bf16, val, nb, N, N);
                    if (e16_lo) m.gemm.bf16(e16_lo, pw.value_bf16, val, nb, N, N, 0, 1.0f);
                    if (use_r16) r16_to_f32(m.Rb16 + s0 * D, m.R + s0 * D, nb * D, m.cs);
                    try {
                        strata::kernels::native_ple_postops_batch(key, m.R + s0 * D, val, ss.ple.hist, pw, qn, gated,
                                                                  gate, (int) nb, m.cs);
                    } catch (const std::exception& e) { err = std::string("prefill PLE: ") + e.what(); return false; }
                    if (use_r16) f32_to_r16(m.R + s0 * D, m.Rb16 + s0 * D, nb * D, m.cs);
                }
                stats_.ms_ple += ms_since(tp);
            } else if (l == 1 && pass == 0 && ple_on) {
                pt.mark(kPfPle, cs);
                const auto tp = Clock::now();
                for (int64_t t = 0; t < T; ++t) {
                    strata::kernels::PleOut po;
                    po.normalized = m.ple_norm;
                    po.result = m.R + t * D;
                    try {
                        strata::kernels::ple_block(m.ple_emb + t * N, m.R + t * D, ss.ple.hist, ss.ple.w, po,
                                                   ss.ple.scratch, m.cs);
                    } catch (const std::exception& e) { err = std::string("prefill PLE: ") + e.what(); return false; }
                    strata::kernels::ple_history_advance(ss.ple.hist, m.ple_norm, m.cs);
                }
                stats_.ms_ple += ms_since(tp);
            }
            if (l == 1 && ple_on && m.ple_copy != nullptr && m.ple_raw_free != nullptr) {
                (void) strata::rt::event_record(m.ple_raw_free, m.cs);
            }
            // STRATA_KVA: the capture and the oracle hook the residual ENTERING the layer - the vector a projector
            // has to produce for it.  A capture run is an ordinary full read; the oracle replaces the input.
            if (kva_cap_layer && !kva_capture.write(l, m.R, T, p0, D, cs)) { err = kva_capture.err; return false; }
            if (kva_subst) {
                if (!kva_oracle.read(l, m.R, T, p0, D, cs)) { err = kva_oracle.err; return false; }
                normed = false;   // the previous half's norm of R is stale once the input is replaced
                inj_ready = false;
            }
            if (stp.save_anchor_before) {
                strata::rt::memcpy_async(m.R_anchor, m.R, (size_t) T * D * sizeof(float), strata::rt::CopyDeviceToDevice, m.cs);
            }
            if (stp.run_workspace_entry) {
                strata::kernels::loop_workspace_entry(m.R_anchor, m.R_mprev, m.R, pass - 1, (int) T, m.cs);
                normed = false;
                inj_ready = false;
            }
            if (stp.run_cross_pass_mixer) {
                strata::kernels::loop_cross_pass_mixer(m.R, m.R_mprev, m.R, pass - 1, stp.core_step, (int) T, m.cs);
                normed = false;
                inj_ready = false;
            }
            for (int half = 0; half < 2; ++half) {
                if (kva_moe_only && half == 1) {
                    // KVA moe-skip: the attention half wrote its output into R; this layer's MoE half has no consumer
                    // left for an approximated chunk, so it (and its expert transfers) is skipped.  R is not normed for
                    // it (the write after the attention half normed it with this layer's FFN weights).
                    normed = false;
                    inj_ready = false;
                    if (!stream_all) break;   // only streamed chunks have expert transfer offsets
                    consumed = std::max(consumed, seq_start[sidx + 1]);
                    give_back(consumed);
                    break;
                }
                // the xn16 token stride of this chunk (the writers of both halves and of the fused write-backs use it)
                const int64_t ldx = hc_pad() && T >= std::max<int64_t>(pf_switch_min_t(), 64) && !gr_unfused() &&
                                            !m.xn16_lo ? D + XN_PAD : D;
                const bool xf16 = m.xn_f16 && !m.xn16_lo && ldx == D;   // xn16 holds FP16 (its writers and readers below)
                bool tap_bf16 = false;
                // ---- the hyper-connection read of this half
                const char* pre = half == 0 ? "hc_attn_" : "hc_ffn_";
                const std::string sn = std::string(pre) + "norm.weight", sd = std::string(pre) + "down.weight",
                                  su = std::string(pre) + "up.weight", si = std::string(pre) + "inject.weight";
                const core::WeightRef *wn = need(v, sn.c_str(), err), *wd = need(v, sd.c_str(), err),
                                      *wu = need(v, su.c_str(), err), *wi = need(v, si.c_str(), err);
                if (!wn || !wd || !wu || !wi) return false;
                // STRATA_HC_Q8 without a bf16 copy: this path's GEMMs read bf16, so the matrices are dequantized per half
                core::WeightRef wd_q8, wu_q8;
                if (!wd->data && wd->hc_q8 && !wu->data && wu->hc_q8) {
                    wd_q8 = *wd; wu_q8 = *wu;
                    wd_q8.data = core::NativeDense::hc_bf16_view(*wd, m.cs, 0, 0);
                    wu_q8.data = core::NativeDense::hc_bf16_view(*wu, m.cs, 1, 0);
                    if (!wd_q8.data || !wu_q8.data) { err = "prefill: the Q8_0 hyper-connection projections could not be dequantized"; return false; }
                    wd = &wd_q8; wu = &wu_q8;
                }
                pt.mark(kPfHc, cs);
                if (gr_unfused()) {
                    gr_norm(m.R, (const float*) wn->data, EPS, m.xn, m.xn16, T, m.cs, m.xn16_lo, xf16);
                    inj_ready = false;
                } else if (!normed) {
                    if (use_r16 && !m.xn16_lo) gr_norm_rs_rb16(m.Rb16, (const float*) wn->data, EPS, m.grs, m.xn16, T, m.cs, ldx, xf16);
                    else gr_norm_rs(m.R, (const float*) wn->data, EPS, m.grs, m.xn16, T, m.cs, m.xn16_lo, ldx, xf16);
                    inj_ready = false;
                }
                normed = false;
                pt.mark(kPfHcDown, cs);   // STRATA_PREFILL_TIMING: the hyper-connection read's parts on their own lines (norm stays on "hc read")
                bool hcd = false;
                bool hdown = false;
                if (!hdown && wd->q8_scale == nullptr && ldx != D && !pf_hcdown()) {   // not with STRATA_HC_REQ8's int8 rows   // STRATA_HCD_EXACT: the exact-order down kernel when hipBLASLt would take 1176 / 1177
                    hdown = wd->kind == core::WeightKind::Bf16InF32 && wd->data && wd->ne0 == D && wd->ne1 == LR &&
                            m.gemm.bf16_hcd_exact(m.xn16, ldx, (const uint16_t*) wd->data, m.lo, T, LR, D);
                } else if (!hdown && wd->q8_scale == nullptr && ldx != D) {
                    if (wd->kind != core::WeightKind::Bf16InF32 || !wd->data || wd->ne0 != D || wd->ne1 != LR ||
                        wi->kind != core::WeightKind::Bf16InF32 || !wi->data || wi->ne0 != D || wi->ne1 != HC ||
                        !strata_pf_hcdown_bf16(m.xn16, ldx, (const uint16_t*) wd->data, (const uint16_t*) wi->data, LR,
                                               HC, m.lo, inj_cur, T, D, m.cs)) {
                        err = "prefill: STRATA_PF_HCDOWN could not run the hyper-connection projections";
                        return false;
                    }
                    hcd = true;
                }
                bool hdown_silu = false;
                static const bool r97_fuse_down = strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_FUSE_DOWN", true);
                if (use_r16 && !gr_unfused() && !hcd && !hdown && !m.xn16_lo && !m.lo16_lo && !xf16 &&
                    wd->q8_scale == nullptr && wd->kind == core::WeightKind::Bf16InF32 && wd->data &&
                    wd->ne0 == D && wd->ne1 == LR && strata::core::r9700_pf_fast() && r97_fuse_down) {
                    hdown_silu = gr_norm_down_silu_r16(m.Rb16, m.grs, (const float*) wn->data, (const uint16_t*) wd->data,
                                                       m.lo16, T, m.cs);
                }
                if (!hdown_silu && !hcd && !hdown && !m.xn16_lo && !m.lo16_lo && !xf16 && wd->q8_scale == nullptr &&
                    wd->kind == core::WeightKind::Bf16InF32 && wd->data && wd->ne0 == D && wd->ne1 == LR) {
                    hdown_silu = gr_down_silu(m.xn16, ldx, (const uint16_t*) wd->data, m.lo16, T, m.cs);
                }
                if (!hdown_silu) {
                    if (!hcd && !hdown && !bf16_proj(m.gemm, wd, m.xn16, m.lo, T, sd, err, 0, m.xn16_lo, ldx != D ? ldx : 0, m.cs, xf16)) return false;
                    gr_silu(m.lo, m.lo16, T, m.cs, m.lo16_lo);
                }
                pt.mark(kPfHcUp, cs);
                // On half == 0 (GDN / QSA) without a looped adapter or DFlash2 hidden-state tap on this layer, every
                // consumer reads m.mixed_h or m.mixed_bf; skipping the dead FP32 m.mixed write is 100% bit-exact
                // (v0.2.31's rule on every backend; it holds with and without STRATA_PF_R16).
                bool need_mixed_f32 = (half == 1);

                bool need_mixed_h = true;
                if (loop_on) need_mixed_f32 = true;
                if (!tap_bf16 && half == 0 && tap_block_ && (tap_rows > 0 || (land_rows > 0 && tap_land_dev_ != nullptr)) && tap_slot[(size_t) l] >= 0 &&
                    strata::kernels::loop_tap_pass(stp, la_pf, loop_bypass_))
                    need_mixed_f32 = true;
                float* const mixed_out = need_mixed_f32 ? m.mixed : nullptr;
                uint16_t* const mixed_h_out = need_mixed_h ? m.mixed_h : nullptr;
                bool upmixed = false;
                // on the FP16 prompt path (m.f16_io) lo16 holds FP16 bits (act16) and gr_upmix reads it on the FP16 matrix-core builtin (g_act_f16)
                if (wu->q8_scale == nullptr && hc_upmix() && T >= std::max(pf_switch_min_t(), hc_upmix_min_t()) && !gr_unfused() && !m.lo16_lo && !m.mixed_bf_lo &&
                    wu->kind == core::WeightKind::Bf16InF32 && wu->data && wu->ne0 == LR && wu->ne1 == D) {
                    static int checks = [] { const char* e = std::getenv("STRATA_HC_UPMIX_CHECK"); return e ? std::atoi(e) : 0; }();
                    if (checks > 0) {   // the default pair first, kept for the comparison
                        --checks;
                        if (!bf16_proj(m.gemm, wu, m.lo16, m.gated, T, su, err)) return false;
                        gr_mix_r(m.R, m.grs, (const float*) wn->data, m.gated, m.mixed, m.mixed_bf, T, m.cs, m.mixed_h);
                        std::vector<float> ref((size_t) T * N), got((size_t) T * N);
                        strata::rt::memcpy_async(ref.data(), m.mixed, ref.size() * 4, strata::rt::CopyDeviceToHost, m.cs);
                        upmixed = gr_upmix(m.lo16, (const uint16_t*) wu->data, m.R, m.grs, (const float*) wn->data,
                                           m.mixed, m.mixed_bf, m.mixed_h, T, m.cs);
                        strata::rt::memcpy_async(got.data(), m.mixed, got.size() * 4, strata::rt::CopyDeviceToHost, m.cs);
                        strata::rt::stream_sync(m.cs);
                        double e2 = 0, r2 = 0, emax = 0;
                        for (size_t i = 0; i < ref.size(); ++i) {
                            const double dd = (double) got[i] - ref[i];
                            e2 += dd * dd; r2 += (double) ref[i] * ref[i]; emax = std::max(emax, std::fabs(dd));
                        }
                        std::fprintf(stderr, "strata: STRATA_HC_UPMIX_CHECK layer %lld half %d T %lld: mixed rel RMS %.3e, "
                                     "max |diff| %.3e (%s)\n", (long long) l, half, (long long) T,
                                     std::sqrt(e2 / std::max(r2, 1e-30)), emax, upmixed ? "upmix" : "upmix refused");
                    } else {
                        upmixed = gr_upmix(m.lo16, (const uint16_t*) wu->data, use_r16 ? reinterpret_cast<const float*>(m.Rb16) : m.R,
                                           m.grs, (const float*) wn->data, mixed_out, m.mixed_bf, mixed_h_out, T, m.cs, use_r16);
                    }
                }
                if (!upmixed && !bf16_proj(m.gemm, wu, m.lo16, m.gated, T, su, err, 0, m.lo16_lo, 0, m.cs)) return false;
                pt.mark(kPfHcInj, cs);
                if (!hcd && !inj_ready && !bf16_proj(m.gemm, wi, m.xn16, inj_cur, T, si, err, 0, m.xn16_lo, ldx != D ? ldx : 0, m.cs, xf16)) return false;
                inj_ready = false;
                pt.mark(kPfHcMix, cs);
                if (upmixed) {
                } else if (gr_unfused()) {
                    gr_mix(m.xn, m.gated, mixed_out, m.mixed_bf, T, m.cs, m.mixed_h, m.mixed_bf_lo);
                } else if (use_r16 && !m.mixed_bf_lo) {
                    gr_mix_r_rb16(m.Rb16, m.grs, (const float*) wn->data, m.gated, mixed_out, m.mixed_bf, T, m.cs, mixed_h_out);
                } else {
                    gr_mix_r(m.R, m.grs, (const float*) wn->data, m.gated, mixed_out, m.mixed_bf, T, m.cs, m.mixed_h,
                             m.mixed_bf_lo);
                }

                if (wd_q8.data) {   // the HC GEMMs that read the scratch are enqueued: the next user waits for them
                    core::NativeDense::hc_bf16_release(m.cs, 0, 0);
                    core::NativeDense::hc_bf16_release(m.cs, 1, 0);
                }
                if (half == 0 && tap_block_ && tap_rows > 0 && tap_slot[(size_t) l] >= 0 &&
                    strata::kernels::loop_tap_pass(stp, la_pf, loop_bypass_))
                {
                    if (tap_bf16)
                        df2_tap_rows_bf16(m.mixed_bf + (size_t) tap_t0 * N, tap_dev_ + (size_t) tap_slot[(size_t) l] * N,
                                          (int64_t) tap_local_.size() * N, N, (int) tap_rows, m.cs);
                    else
                        strata::kernels::df2_tap_rows(m.mixed + (size_t) tap_t0 * N, tap_dev_ + (size_t) tap_slot[(size_t) l] * N,
                                                      (int64_t) tap_local_.size() * N, N, 1, (int) tap_rows, m.cs);
                }
                if (half == 0 && tap_block_ && land_rows > 0 && tap_land_dev_ != nullptr && tap_slot[(size_t) l] >= 0) {
                    if (tap_bf16)
                        df2_tap_rows_strided_bf16(m.mixed_bf + (size_t) land_t0 * N, tap_land_dev_ + (size_t) tap_slot[(size_t) l] * N,
                                                  (int64_t) tap_local_.size() * N, N, (int) land_rows, tap_land_stride_, m.cs);
                    else
                        strata::kernels::df2_tap_rows_strided(m.mixed + (size_t) land_t0 * N, tap_land_dev_ + (size_t) tap_slot[(size_t) l] * N,
                                                              (int64_t) tap_local_.size() * N, N, 1, (int) land_rows, tap_land_stride_, m.cs);
                }
                if (half == 0 && !m.topology.is_qsa(l)) {
                    // ======================= GDN =======================
                    const core::WeightRef *wqkv = need(v, "attn_qkv.weight", err), *wg = need(v, "attn_gate.weight", err),
                                          *wo = need(v, "ssm_out.weight", err), *wa = need(v, "ssm_alpha.weight", err),
                                          *wb = need(v, "ssm_beta.weight", err), *wc = need(v, "ssm_conv1d.weight", err),
                                          *wnm = need(v, "ssm_norm.weight", err), *wdt = need(v, "ssm_dt.bias", err),
                                          *wsa = need(v, "ssm_a", err);
                    if (!wqkv || !wg || !wo || !wa || !wb || !wc || !wnm || !wdt || !wsa) return false;
                    pt.mark(kPfGdn, cs);
                    const int64_t gi = stp.gdn_slot;
                    ss.flush_gdn_deferred_layer(gi, cs);
                    float* state = ss.gdn_state + (size_t) (gi - ss.gdn_ord0) * gdn_floats;
                    float* conv = state + strata::model::state_schema_from_geometry(g).recurrent_floats;
                    static const bool kva_gdn_norm = [] {
                        const char* v = std::getenv("STRATA_KVA_GDN_NORM");
                        return v != nullptr && std::atoi(v) != 0;
                    }();
                    bool qkvz_cat_done = false;
                    bool qkv_is_bf16 = false, z_is_bf16 = false;
                    if (!qkvz_cat_done) {
                        if (!qkv_is_bf16 && !native_proj(m.gemm, wqkv, m.mixed_h, m.qkv, T, v.name("attn_qkv.weight"), err, 0, 0, m.mixed_bf)) return false;
                        if (loop_on) strata::kernels::loop_lora_add(m.mixed, (int) N, m.qkv, (int) g.ssm_conv_channels, pass, l, strata::kernels::LoopTarget::kGdnQkv, (int) T, m.cs);
                        if (!z_is_bf16 && (!kva_state_only || kva_gdn_norm) &&
                            !native_proj(m.gemm, wg, m.mixed_h, m.z, T, v.name("attn_gate.weight"), err, 0, 0, m.mixed_bf)) return false;
                    }
                    if (loop_on && (!kva_state_only || kva_gdn_norm))
                        strata::kernels::loop_lora_add(m.mixed, (int) N, m.z, (int) ZV, pass, l, strata::kernels::LoopTarget::kGdnZ, (int) T, m.cs);
                    bool ab_cat_done = false;
                    if (!ab_cat_done) {
                        if (!bf16_proj(m.gemm, wa, m.mixed_bf, m.ab, T, v.name("ssm_alpha.weight"), err, 2 * HV, m.mixed_bf_lo)) return false;
                        if (loop_on) strata::kernels::loop_lora_add(m.mixed, (int) N, m.ab, (int) (2 * HV), pass, l, strata::kernels::LoopTarget::kGdnA, (int) T, m.cs);
                        if (!bf16_proj(m.gemm, wb, m.mixed_bf, m.ab + HV, T, v.name("ssm_beta.weight"), err, 2 * HV, m.mixed_bf_lo)) return false;
                    }
                    if (loop_on) strata::kernels::loop_lora_add(m.mixed, (int) N, m.ab + HV, (int) (2 * HV), pass, l, strata::kernels::LoopTarget::kGdnB, (int) T, m.cs);
                    pt.mark(kPfGdnConv, cs);   // "gdn" is the projections in; the rest on their own lines
                    gdn_gates(m.ab, (const float*) wdt->data, (const float*) wsa->data, m.gate, m.beta, T, m.cs);
                    const int64_t ld_y = pf_pad() && T >= std::max<int64_t>(pf_switch_min_t(), 64) ? ZV + ZV_PAD : 0;
                    bool fused_gdn = false;
                    bool gdn_y_bf16 = false;
                    // gfx12 (STRATA_GDN_CHUNKED=1) or CUDA (STRATA_GDN_FUSE_QK=1): conv and recurrence together
                    bool* const gdn_y_bf16_ptr = (!loop_on && ld_y == 0) ? &gdn_y_bf16 : nullptr;
                    if (!kva_state_only)
                        fused_gdn = gdn_conv_recurrence_fused(conv, m.qkv, (const float*) wc->data, m.hbuf, state, m.gate, m.beta,
                                                              qkvz_cat_done ? (m.qkv + C) : m.z,
                                                              (const float*) wnm->data, EPS, EPS, m.y, m.y_h, T, m.cs, ld_y, gdn_y_bf16_ptr,
                                                              qkvz_cat_done ? (C + ZV) : 0, qkvz_cat_done ? (C + ZV) : 0, qkv_is_bf16, z_is_bf16);
                    if (!fused_gdn) gdn_conv(conv, m.qkv, (const float*) wc->data, m.hbuf, T, EPS, m.cs);
                    pt.mark(kPfGdnRec, cs);
                    if (fused_gdn) {
                    } else if (kva_state_only && !kva_gdn_norm)   // KVA: the recurrence without the output normalization
                        gdn_recurrence_state_only(state, m.hbuf, m.gate, m.beta, m.y, T, m.cs);
                    else
                        gdn_recurrence(state, m.hbuf, m.gate, m.beta, m.z, (const float*) wnm->data, EPS, m.y, m.y_h, T, m.cs,
                                       ld_y);
                    pt.mark(kPfGdnOut, cs);
                    if (!kva_state_only) {   // KVA: the out projection feeds only the residual write and the MoE half
                        if (!native_proj(m.gemm, wo, m.y_h, m.bo, T, v.name("ssm_out.weight"), err, 0, ld_y, gdn_y_bf16 ? m.y_h : nullptr)) return false;
                        if (loop_on) strata::kernels::loop_lora_add_f16(m.y_h, (int) (ld_y ? ld_y : ZV), m.bo, (int) N, pass, l, strata::kernels::LoopTarget::kGdnOut, (int) T, m.cs);
                    }
                    ++gdn_index;
                    if (kva_state_only) {
                        // the layer consumed no expert: its stream entries must still be released, or the issuer
                        // thread fills the ring and the next fully computed layer waits for a copy that never comes
                        if (!stream_all) break;   // only streamed chunks have expert transfer offsets
                        consumed = std::max(consumed, seq_start[sidx + 1]);
                        give_back(consumed);
                        break;   // state advanced: no gated residual write, no MoE half of this layer
                    }
                } else if (half == 0) {
                    // ======================= QSA =======================
                    const int64_t qi = stp.qsa_slot;
                    const core::QsaState& st = ss.qsa_states[qi];
                    const core::WeightRef *wq = need(v, "attn_q.weight", err), *wk = need(v, "attn_k.weight", err),
                                          *wv = need(v, "attn_v.weight", err), *wo = need(v, "attn_output.weight", err),
                                          *wik = need(v, "indexer.k_proj.weight", err),
                                          *wiq = need(v, "indexer.q_proj.weight", err),
                                          *wqn = need(v, "attn_q_norm.weight", err), *wkn = need(v, "attn_k_norm.weight", err),
                                          *wiqn = need(v, "indexer.q_norm.weight", err),
                                          *wikn = need(v, "indexer.k_norm.weight", err);
                    if (!wq || !wk || !wv || !wo || !wik || !wiq || !wqn || !wkn || !wiqn || !wikn) return false;
                    pt.mark(kPfQsa, cs);
                    bool kv_cat_done = false;
                    if (!kv_cat_done) {
                        if (!native_proj(m.gemm, wk, m.mixed_h, m.Kc, T, v.name("attn_k.weight"), err, 0, 0, m.mixed_bf)) return false;
                        if (loop_on) strata::kernels::loop_lora_add(m.mixed, (int) N, m.Kc, kKvW, pass, l, strata::kernels::LoopTarget::kQsaK, (int) T, m.cs);
                        if (!native_proj(m.gemm, wv, m.mixed_h, m.Vc, T, v.name("attn_v.weight"), err, 0, 0, m.mixed_bf)) return false;
                        if (loop_on) strata::kernels::loop_lora_add(m.mixed, (int) N, m.Vc, kKvW, pass, l, strata::kernels::LoopTarget::kQsaV, (int) T, m.cs);
                    }
                    // KVA: the query projections have no consumer when only the KV/indexer state advances
                    if (!kva_state_only && !(prune_all && l==39) && !native_proj(m.gemm, wq, m.mixed_h, m.Qf, T, v.name("attn_q.weight"), err, 0, 0, m.mixed_bf)) return false;
                    if (loop_on && !kva_state_only) strata::kernels::loop_lora_add(m.mixed, (int) N, m.Qf, kQFull, pass, l, strata::kernels::LoopTarget::kQsaQ, (int) T, m.cs);
                    pt.mark(kPfQsaIdxG, cs);   // STRATA_PREFILL_TIMING: "qsa proj" is the k, v and q projections
                    if (!bf16_proj(m.gemm, wik, m.mixed_bf, m.idx_raw, T, v.name("indexer.k_proj.weight"), err, 0, m.mixed_bf_lo)) return false;
                    if (!kva_state_only && !(prune_all && l==39) && !bf16_proj(m.gemm, wiq, m.mixed_bf, m.q_idx, T, v.name("indexer.q_proj.weight"), err, 0, m.mixed_bf_lo)) return false;
                    pt.mark(kPfQsaPrep, cs);
                    if (qsa_fuse_nr()) {
                        const int64_t kv_ld = kv_cat_done ? 2 * kKvW : kKvW;
                        rms_rope_rows(m.Kc, kv_ld, kHeadDim, m.Kc, kv_ld, (const float*) wkn->data, T, kNKv, kHeadDim, EPS, p0, strata::kernels::rope_scaling(), m.cs);
                    } else {
                        rms_rows(m.Kc, (const float*) wkn->data, T * 2, 256, 256, EPS, m.cs);
                        rope(m.Kc, T, kNKv, kHeadDim, kKvW, p0, strata::kernels::rope_scaling(), m.cs);
                    }
                    // KV streaming: this layer's cells [0, p0) come in from the host copy to the staging pool, and the
                    // chunk's cells go to the host copy, the staging pool, and the VRAM slots of resident blocks
                    const bool staged = st.kv_mode == 1;
                    if (staged) {
                        pt.mark(kPfKvStage, cs);
                        if (kv_pending == qsa_index) {
                            if (strata::rt::stream_wait_event(cs, m.kv_ready, 0) != strata::rt::Ok) {
                                err = "prefill: waiting for KV prefetch";
                                return false;
                            }
                            kv_pending = -1;
                        } else strata::kernels::kv_stage_from_host(pools_of(m.stage, m.ident_table, st.storage), st.host,
                                                            core::qsa_kv_format(st),
                                                            (p0 + s.page_size - 1) / s.page_size, s, m.cs);
                        pt.mark(kPfQsa, cs);
                        pf_step("reading the prompt (batched, step sync): the K/V staged from RAM at layer", l);
                    }
                    // #579 #613 (HIP, opt-in A/B, STRATA_KV_HOST_DMA=1): the append writes the staging pool and the
                    // resident slots only, and one DMA copies the chunk's blocks from the staging pool to the host copy
                    // - no kernel writes host memory over PCIe.  The bytes every reader sees are the same (the staged
                    // first block is complete; past the chunk's last cell nothing is read until a later append writes
                    // it).  CUDA: the default (core/kv_host_dma.hpp: the kernel's own stores to the host copy ran at
                    // about 0.24 GB/s, 50 us a prompt token); STRATA_KV_HOST_DMA=0 gives the kernel's stores back.
                    static const bool kv_host_dma = core::kv_host_dma_on(std::getenv("STRATA_KV_HOST_DMA"), true);
                    const bool host_by_dma = core::kv_host_dma_use(kv_host_dma, staged, m.stage.present());
                    const strata::kernels::KvHostPools* host_w = host_by_dma ? nullptr : &st.host;
                    if (st.kv_hybrid) {   // K8V4: K INT8 unrotated, V rotated Q4_0 (only V and the output rotate)
                        // streamed: each half writes its part of the host copy and of the staging pool
                        strata::kernels::fwht256_inplace_cuda(m.Vc, T * 2, m.cs);
                        const strata::kernels::KvHostPools hk = strata::kernels::kv_hybrid_k_half(st.host),
                                                           hv = strata::kernels::kv_hybrid_v_half(st.host),
                                                           sk = strata::kernels::kv_hybrid_k_half(m.stage),
                                                           sv = strata::kernels::kv_hybrid_v_half(m.stage);
                        const bool mirror = st.host.present() && !host_by_dma;
                        kv_append(m.Kc, m.Kc, T, p0, st.page_table, s.page_size, nullptr, nullptr,
                                  st.k_q, st.k_q, st.k_scale, st.k_scale, m.cs, mirror ? &hk : nullptr,
                                  staged ? &sk : nullptr);
                        strata::kernels::kv_append_q4(st.v_q4, st.v_q4, st.page_table, p0, T, m.Vc, m.Vc, s, m.cs,
                                                      mirror ? &hv : nullptr, staged ? &sv : nullptr);
                        if (host_by_dma)
                            strata::kernels::kv_unstage_to_host(pools_of(m.stage, m.ident_table, st.storage), st.host,
                                                                core::qsa_kv_format(st), p0 / s.page_size,
                                                                (p0 + T + s.page_size - 1) / s.page_size, s, m.cs);
                    } else {
                        if (st.kv_rot) {   // rotated K and V (kv_q4.hpp), the queries below too, the output back
                            strata::kernels::fwht256_inplace_cuda(m.Kc, T * 2, m.cs);
                            strata::kernels::fwht256_inplace_cuda(m.Vc, T * 2, m.cs);
                        }
                        if (st.kv_q4)
                            strata::kernels::kv_append_q4(st.k_q4, st.v_q4, st.page_table, p0, T, m.Kc, m.Vc, s, m.cs,
                                                          host_w, staged ? &m.stage : nullptr);
                        else
                            kv_append(m.Kc, kv_cat_done ? (m.Kc + kKvW) : m.Vc, T, p0, st.page_table, s.page_size,
                                      st.kv_int8 ? nullptr : st.k_pool, st.kv_int8 ? nullptr : st.v_pool,
                                      st.k_q, st.v_q, st.k_scale, st.v_scale, m.cs,
                                      host_w, staged ? &m.stage : nullptr, kv_cat_done ? 2 * kKvW : 0, st.storage);
                        if (host_by_dma)
                            strata::kernels::kv_unstage_to_host(pools_of(m.stage, m.ident_table, st.storage), st.host,
                                                                core::qsa_kv_format(st), p0 / s.page_size,
                                                                (p0 + T + s.page_size - 1) / s.page_size, s, m.cs);
                    }
                    if (staged) pf_step("reading the prompt (batched, step sync): the K/V append at layer", l);
                    if (!(prune_all && l==39)) {
                    if (qsa_fuse_nr()) {
                        rms_rope_rows(m.Qf, kNHead * 2 * kHeadDim, 2 * kHeadDim, m.q, kQW, (const float*) wqn->data, T, kNHead, kHeadDim, EPS, p0, strata::kernels::rope_scaling(), m.cs);
                    } else {
                        split_q(m.Qf, m.q, T, m.cs);
                        rms_rows(m.q, (const float*) wqn->data, T * kNHead, kHeadDim, kHeadDim, EPS, m.cs);
                        rope(m.q, T, kNHead, kHeadDim, kQW, p0, strata::kernels::rope_scaling(), m.cs);
                    }
                    if (st.kv_rot) strata::kernels::fwht256_inplace_cuda(m.q, T * kNHead, m.cs);
                    if (qsa_fuse_nr()) {
                        rms_rope_rows(m.q_idx, kIdxQW, kIdxK, m.q_idx, kIdxQW, (const float*) wiqn->data, T, kIdxQHeads, kIdxK, EPS, p0, strata::kernels::rope_scaling(), m.cs);
                    } else {
                        rms_rows(m.q_idx, (const float*) wiqn->data, T * 4, 128, 128, EPS, m.cs);
                        rope(m.q_idx, T, kIdxQHeads, kIdxK, kIdxQW, p0, strata::kernels::rope_scaling(), m.cs);
                    }
                    }
                    // the indexer appends, token by token; then scores + selection for many queries at once:
                    // a query reads completed blocks (final once completed) and `dead` for its own tail block
                    const strata::kernels::QsaIndexerBuffers ib{
                        st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_block_pos,
                        st.idx_pooled_shared ? st.page_table : nullptr,
                        (st.idx_pooled_shared && st.shared_kv && st.shared_kv->arena)
                            ? st.shared_kv->arena->total_pages : 0};
                    pt.mark(kPfQsaIdx, cs);
                    // C-2: the chunk's appends in three launches instead of one per token (the same end state:
                    // the queries below read it only after the whole chunk is appended). STRATA_INDEXER_PER_TOKEN=1: the old
                    try {
                        static const bool per_token = std::getenv("STRATA_INDEXER_PER_TOKEN") != nullptr;
                        if (!per_token) {
                            strata::kernels::native_qsa_indexer_append_batch(m.idx_raw, T, p0, 0, (const float*) wikn->data,
                                                                             EPS, ib, s, st.max_cells,
                                                                             strata::kernels::rope_scaling(), m.cs);
                        }
                        for (int64_t t = 0; per_token && t < T; ++t) {
                            const int32_t* step_t = m.steps_dev + t * strata::kernels::kStepCount;
                            strata::kernels::native_qsa_indexer_append(m.idx_raw + t * 128, step_t + strata::kernels::kStepPos, 0,
                                                                       (const float*) wikn->data, EPS, ib, s, st.max_cells,
                                                                       strata::kernels::rope_scaling(), m.cs);
                        }
                    } catch (const std::exception& e) { err = std::string("prefill indexer: ") + e.what(); return false; }
                    // KVA: the KV pages and the indexer's keys/pool are complete for this chunk.  Nothing that
                    // reads them (query side, selection, attention, output projection, the MoE half) has a
                    // consumer left, so the layer ends here.
                    // Both appends have completed. No subsequent trunk layer
                    // reads this residual. Keep the KVA policy and floor untouched.
                    if (prune_all && l==39) strata::dispatch::Stats::get().note("terminal_prune");
                    if (kva_state_only || (prune_all && l==39)) {
                        ++qsa_index;
                        if (!kv_prefetch_after(l + 1, qsa_index)) return false;
                        if (!stream_all) break;   // only streamed chunks have expert transfer offsets
                        // no expert is consumed here: release the stream entries so the issuer cannot stall
                        consumed = std::max(consumed, seq_start[sidx + 1]);
                        give_back(consumed);
                        break;
                    }
                    pt.mark(kPfQsaSel, cs);
                    const float* sel_pooled = st.idx_pooled;
                    bool sel_paged_direct = st.idx_pooled_shared;
                    // STRATA_SELECT_TWO_PASS=1 (qsa_two_pass.hpp): the tensor-core scorer's calls whose last query has
                    // STRATA_SELECT_TWO_PASS_MIN blocks or more score every block in single-pass TF32 and again in 3xTF32
                    // only where the error bound reaches the cut-off; qsa_block_topk below returns the same cells.  Its
                    // scratch is m.attn, which the attention below writes and nothing reads before; the key norms are
                    // this layer's and chunk's (the indexer appends above are complete)
                    static const bool tp_on = strata::kernels::qsa_two_pass_on();
                    static const bool tp_check = tp_on && strata::kernels::qsa_two_pass_check_on();
                    static const int64_t tp_min = strata::kernels::qsa_two_pass_min_blocks();
                    const uint64_t tp_bytes = (uint64_t) m.T * ZV * sizeof(float);
                    const int64_t tp_nbid = T > 0 ? (int64_t) m.steps_host[(size_t) ((T - 1) * strata::kernels::kStepCount +
                                                                                    strata::kernels::kStepNBid)] : 0;
                    int64_t tp_cap = m.sel_batch;
                    [[maybe_unused]] float* tp_scores = m.sel_scores;
                    uint64_t tp_workspace = tp_bytes;
                    const bool tp_ok = !sel_paged_direct && tp_on && tp_nbid + 1 >= tp_min &&
                                       strata::kernels::qsa_two_pass_keys(sel_pooled, tp_nbid, tp_cap, m.max_blocks,
                                                                          m.attn, tp_workspace, m.cs);
                    const int64_t layer_active_max = T > 0 ? ((int64_t) m.steps_host[(size_t) ((T - 1) * strata::kernels::kStepCount +
                                                                                               strata::kernels::kStepNBid)] + 1) : 0;
                    bool lsa_pooled_ready = false;
                    int64_t nb = 0;
                    for (int64_t t0 = 0; t0 < T; t0 += nb) {
                        nb = std::min(m.sel_batch, T - t0);
                        float* scores = m.sel_scores;
                        // Keep selector launch boundaries and at least 128 rows
                        // for the same INT8 staged attention dispatch on the suffix.
                        if (l==39 && ignored>0 && bound->prune && t0+nb<=ignored && T-t0-nb>=(wide_terminal ? 256 : 128)) {
                            pruned_rows=t0+nb;
                            continue;
                        }
                        const int32_t* steps0 = m.steps_dev + t0 * strata::kernels::kStepCount;
                        // C-1: the grid reaches the batch's last query's n_bid (they rise with the position)
                        const int64_t active = (int64_t) m.steps_host[(size_t) ((t0 + nb - 1) * strata::kernels::kStepCount +
                                                                                strata::kernels::kStepNBid)] + 1;
                        // the scores on tensor cores (3xTF32: FP32-level, not bitwise), below sm_80 the FP32 tiled kernel with STRATA_SELECT_SIMT=1;
                        // STRATA_SELECT_OLD=1: the warp kernel
                        static const bool old_sel = std::getenv("STRATA_SELECT_OLD") != nullptr;
                        bool tp_call = false;
                        bool lsa_done = false;
                        if (sel_paged_direct) {
                            strata::kernels::qsa_block_scores_paged(m.selector_op, st.idx_pooled, st.idx_dead, st.page_table,
                                                                    m.q_idx + t0 * kIdxQW, steps0, nb, m.max_blocks, s,
                                                                    scores, m.cs, active);
                        } else {
                            tp_call = tp_ok && !old_sel && active >= tp_min &&
                                      strata::kernels::qsa_block_scores_two_pass(sel_pooled, st.idx_dead, m.q_idx + t0 * kIdxQW,
                                                                                 steps0, nb, tp_cap, m.max_blocks, s,
                                                                                 scores, m.attn, tp_workspace, m.cs, active, m.selector_op);
                            if (!lsa_done && !tp_call && (old_sel || !strata::kernels::qsa_block_scores_tc(sel_pooled, st.idx_dead, m.q_idx + t0 * kIdxQW,
                                                                                 steps0, nb, m.max_blocks, s, scores,
                                                                                 m.cs, active)))
                                strata::kernels::qsa_block_scores(m.selector_op, sel_pooled, st.idx_dead, m.q_idx + t0 * kIdxQW, steps0, nb,
                                                                  m.max_blocks, s, scores, m.cs, active);
                        }
                        bool tp_topk = false;
                        if (tp_call)
                            tp_topk = strata::kernels::qsa_block_topk_two_pass(
                                scores, steps0, nb, tp_cap, m.max_blocks, m.cap, s, m.sel_ids + t0 * m.cap,
                                m.attn, tp_workspace, m.cs);
                        if (!lsa_done && !tp_topk)
                            strata::kernels::qsa_block_topk(m.selector_op, scores, steps0, nb, m.max_blocks, m.cap, s,
                                                            m.sel_ids + t0 * m.cap, m.cs, active);
                        // STRATA_SELECT_TWO_PASS_CHECK=1 (diagnostic, one GPU): today's scores and ids for the same
                        // queries, compared with the two-pass ones (counts at the prompt's end).  Their buffers are the
                        // rest of m.attn past the two-pass scratch when it is large enough (the attention below writes
                        // m.attn after the comparison), else the stage's own buffers on its own card (freed with m.owned)
                        if (tp_call && tp_check) {
                            const size_t want_sc = (size_t) m.sel_batch * (size_t) m.max_blocks, want_ids = (size_t) m.sel_batch * (size_t) m.cap;
                            const uint64_t at = (strata::kernels::qsa_two_pass_scratch_bytes(m.sel_batch, m.max_blocks) + 255u) & ~uint64_t(255u);
                            const uint64_t at_ids = at + (((uint64_t) want_sc * 4u + 255u) & ~uint64_t(255u));
                            float* ref_sc = nullptr;
                            int32_t* ref_ids = nullptr;
                            if (at_ids + (uint64_t) want_ids * 4u <= tp_bytes) {
                                ref_sc = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(m.attn) + at);
                                ref_ids = reinterpret_cast<int32_t*>(reinterpret_cast<uint8_t*>(m.attn) + at_ids);
                            } else {
                                // a larger need takes a new pair; the smaller one stays in m.owned until release
                                if (want_sc > m.tp_ref_sc_n || want_ids > m.tp_ref_ids_n) {
                                    float* own_sc = nullptr;
                                    int32_t* own_ids = nullptr;
                                    const bool ok = strata::rt::malloc((void**) &own_sc, want_sc * 4) == strata::rt::Ok &&
                                                    strata::rt::malloc((void**) &own_ids, want_ids * 4) == strata::rt::Ok;
                                    if (own_sc) m.owned.push_back(own_sc);
                                    if (own_ids) m.owned.push_back(own_ids);
                                    if (!ok) {
                                        err = "STRATA_SELECT_TWO_PASS_CHECK: no room for its buffers";
                                        return false;
                                    }
                                    m.tp_ref_sc = own_sc;
                                    m.tp_ref_ids = own_ids;
                                    m.tp_ref_sc_n = want_sc;
                                    m.tp_ref_ids_n = want_ids;
                                }
                                ref_sc = m.tp_ref_sc;
                                ref_ids = m.tp_ref_ids;
                            }
                            if (!strata::kernels::qsa_block_scores_tc(sel_pooled, st.idx_dead, m.q_idx + t0 * kIdxQW, steps0, nb,
                                                                      m.max_blocks, s, ref_sc, m.cs, active)) {
                                err = "STRATA_SELECT_TWO_PASS_CHECK: the tensor-core scorer did not run";
                                return false;
                            }
                            strata::kernels::qsa_block_topk(m.selector_op, ref_sc, steps0, nb, m.max_blocks, m.cap, s, ref_ids, m.cs, active);
                            strata::kernels::qsa_two_pass_check(m.sel_scores, m.sel_ids + t0 * m.cap, ref_sc, ref_ids, steps0, nb,
                                                                m.sel_batch, m.max_blocks, m.cap, m.attn, m.cs);
                        }
                    }
                    // STRATA_SEL_OVERLAP (debug, D-1's question): how much do neighbouring queries' selections share?
                    // Per tile of 16 queries: the union of their selected cells against the sum of their widths.
                    if (static const bool ovl = std::getenv("STRATA_SEL_OVERLAP") != nullptr; ovl && qsa_index == 0) {
                        std::vector<int32_t> ids((size_t) (T * m.cap));
                        strata::rt::memcpy_async(ids.data(), m.sel_ids, ids.size() * 4, strata::rt::CopyDeviceToHost, m.cs);
                        strata::rt::stream_sync(m.cs);
                        double sum_w = 0, sum_u = 0;
                        for (int64_t t0 = 0; t0 + 16 <= T; t0 += 16) {
                            std::vector<int32_t> u;
                            for (int64_t t = t0; t < t0 + 16; ++t) {
                                const int64_t w = m.steps_host[(size_t) (t * strata::kernels::kStepCount + strata::kernels::kStepWidth)];
                                sum_w += (double) w;
                                u.insert(u.end(), ids.begin() + t * m.cap, ids.begin() + t * m.cap + w);
                            }
                            std::sort(u.begin(), u.end());
                            sum_u += (double) (std::unique(u.begin(), u.end()) - u.begin());
                        }
                        std::fprintf(stderr, "strata prefill: selection overlap at %lld: 16-query tiles read %.1f%% of the "
                                             "cells one query at a time does\n", (long long) p0, sum_w > 0 ? 100.0 * sum_u / sum_w : 0.0);
                    }
                    // STRATA_IDX_FP16_CHECK: would FP16 pooled indexer keys select the same cells? (the KV-streaming
                    // design's last question). Every query is selected again from the pooled keys and `dead` rounded
                    // to fp16 (exactly what an fp16 store reads back); the agreement with the fp32 selection is
                    // printed cumulatively after each chunk's last QSA layer. Debug: syncs per layer.
                    if (static const bool f16chk = std::getenv("STRATA_IDX_FP16_CHECK") != nullptr; f16chk && !sel_paged_direct) {
                        static float *pooled16 = nullptr, *dead16 = nullptr;
                        static int32_t* ids16 = nullptr;
                        static double shared = 0, cells = 0;
                        static long long queries = 0, same = 0, sel_queries = 0;
                        const int64_t rows = st.idx_pooled_rows;
                        if (pooled16 == nullptr &&
                            (strata::rt::malloc((void**) &pooled16, (size_t) rows * s.idx_dim * 4) != strata::rt::Ok ||
                             strata::rt::malloc((void**) &dead16, (size_t) s.idx_dim * 4) != strata::rt::Ok ||
                             strata::rt::malloc((void**) &ids16, (size_t) (m.T * m.cap) * 4) != strata::rt::Ok)) {
                            err = "STRATA_IDX_FP16_CHECK: no room for its buffers";
                            return false;
                        }
                        round_f16(sel_pooled, pooled16, rows * s.idx_dim, m.cs);
                        round_f16(st.idx_dead, dead16, s.idx_dim, m.cs);
                        for (int64_t t0 = 0; t0 < T; t0 += m.sel_batch) {
                            const int64_t nb = std::min(m.sel_batch, T - t0);
                            const int32_t* steps0 = m.steps_dev + t0 * strata::kernels::kStepCount;
                            strata::kernels::qsa_block_scores(m.selector_op, pooled16, dead16, m.q_idx + t0 * kIdxQW, steps0, nb,
                                                              m.max_blocks, s, m.sel_scores, m.cs);
                            strata::kernels::qsa_block_topk(m.selector_op, m.sel_scores, steps0, nb, m.max_blocks, m.cap, s,
                                                            ids16 + t0 * m.cap, m.cs);
                        }
                        std::vector<int32_t> a((size_t) (T * m.cap)), b((size_t) (T * m.cap));
                        strata::rt::memcpy_async(a.data(), m.sel_ids, a.size() * 4, strata::rt::CopyDeviceToHost, m.cs);
                        strata::rt::memcpy_async(b.data(), ids16, b.size() * 4, strata::rt::CopyDeviceToHost, m.cs);
                        strata::rt::stream_sync(m.cs);
                        for (int64_t t = 0; t < T; ++t) {
                            const int64_t w = m.steps_host[(size_t) (t * strata::kernels::kStepCount + strata::kernels::kStepWidth)];
                            const int32_t *x = a.data() + t * m.cap, *y = b.data() + t * m.cap;
                            int64_t i = 0, j = 0, c = 0;
                            while (i < w && j < w) {
                                if (x[i] == y[j]) { ++c; ++i; ++j; } else if (x[i] < y[j]) ++i; else ++j;
                            }
                            ++queries;
                            same += c == w;
                            if (p0 + t + 1 > m.cap) { ++sel_queries; shared += (double) c; cells += (double) w; }
                        }
                        if (qsa_index + 1 == g.n_qsa_layers())
                            std::fprintf(stderr, "strata prefill: FP16 indexer keys: %lld of %lld selections identical; "
                                                 "where the selection is sparse, %.4f%% of cells shared (%lld queries)\n",
                                         same, queries, cells > 0 ? 100.0 * shared / cells : 100.0, sel_queries);
                    }
                    // STRATA_QSA_DUMP=<file>: append every QSA layer's selected cells for the prompt's last
                    // STRATA_QSA_DUMP_LAST (4096) positions - records of int32 {qsa layer, pos0, T, cap} + T*cap cells,
                    // for tools/qsa_locality.py (how local the sparse attention's reads are: the KV-streaming question).
                    // STRATA_QSA_DUMP_LAYER=i: QSA layer i only; STRATA_QSA_DUMP_STEPS=1: each record then ends with the
                    // T * kStepCount steps too (tests/cuda/pa_bench.cpp replays such a record)
                    if (static const char* dump = std::getenv("STRATA_QSA_DUMP"); dump != nullptr) {
                        static const long long last = std::getenv("STRATA_QSA_DUMP_LAST")
                                                          ? std::atoll(std::getenv("STRATA_QSA_DUMP_LAST")) : 4096;
                        static const int only = std::getenv("STRATA_QSA_DUMP_LAYER") ? std::atoi(std::getenv("STRATA_QSA_DUMP_LAYER")) : -1;
                        if (p0 + T > pos0 + n - last && (only < 0 || only == (int) qsa_index)) {
                            std::vector<int32_t> h((size_t) (T * m.cap));
                            strata::rt::memcpy_async(h.data(), m.sel_ids, h.size() * 4, strata::rt::CopyDeviceToHost, m.cs);
                            strata::rt::stream_sync(m.cs);
                            if (std::FILE* f = std::fopen(dump, "ab")) {
                                const int32_t hdr[4] = {(int32_t) qsa_index, (int32_t) p0, (int32_t) T, (int32_t) m.cap};
                                std::fwrite(hdr, 4, 4, f);
                                std::fwrite(h.data(), 4, h.size(), f);
                                if (std::getenv("STRATA_QSA_DUMP_STEPS")) {
                                    std::vector<int32_t> sv((size_t) (T * strata::kernels::kStepCount));
                                    strata::rt::memcpy(sv.data(), m.steps_dev, sv.size() * 4, strata::rt::CopyDeviceToHost);
                                    std::fwrite(sv.data(), 4, sv.size(), f);
                                }
                                std::fclose(f);
                            }
                        }
                    }
                    const strata::kernels::QsaAttnPools pools = staged ? pools_of(m.stage, m.ident_table, st.storage)
                                                                       : core::qsa_attn_pools(st);
                    pt.mark(kPfQsaAttn, cs);
                    // perf-review D-1: the whole chunk on tensor cores, one block per (query, KV head), FP32-level
                    // accuracy but not bitwise (qsa_prompt_attn.hpp). Q4_0 KV, or STRATA_PROMPT_ATTN_OLD=1: the
                    // decode kernel, 32 queries at a time (K8V4 runs the tensor kernel's mode 3: INT8 K,
                    // V dequantized from its q4_0 blocks to fp16 at gather)
                    static const bool old_attn = std::getenv("STRATA_PROMPT_ATTN_OLD") != nullptr;
                    const int64_t ld_a = pf_pad() && T >= std::max<int64_t>(pf_switch_min_t(), 64) ? ZV + ZV_PAD : 0;
                    bool qsa_o_bf16 = false;
                    bool* const qsa_o_bf16_ptr = (!loop_on && ld_a == 0) ? &qsa_o_bf16 : nullptr;
                    bool gated = false;
                    if (pruned_rows) {
                        const auto off=pruned_rows;
                        if (wide_terminal) {
                            const auto ld = ld_a > 0 ? ld_a : ZV;
                            if (strata::rt::memset_async(m.attn_h, 0, off*ld*sizeof(uint16_t), m.cs) != strata::rt::Ok ||
                                !strata::kernels::qsa_prompt_attn_batch_gated(
                                    m.q + off*kQW, pools, m.sel_ids + off*m.cap,
                                    m.steps_dev + off*strata::kernels::kStepCount, m.cap, s,
                                    m.Qf + off*kQFull, m.attn_h + off*ld, ld, T-off, m.cs, qsa_o_bf16_ptr)) {
                                err="16-bit terminal suffix launch failed";
                                return false;
                            }
                            gated = true;
                        } else if (strata::rt::memset_async(m.attn,0,off*kQW*sizeof(float),m.cs)!=strata::rt::Ok ||
                            !strata::kernels::qsa_prompt_attn_batch(m.q+off*kQW,pools,m.sel_ids+off*m.cap,
                                m.steps_dev+off*strata::kernels::kStepCount,m.cap,s,m.attn+off*kQW,T-off,m.cs)) {
                            err="terminal suffix launch failed";
                            return false;
                        }
                        strata::dispatch::Stats::get().note("terminal_prune_suffix");
                    }
                    if (!gated && !pruned_rows) {
                        gated = !old_attn && !st.kv_rot && !st.kv_hybrid && qsa_fuse_gate() &&
                                strata::kernels::qsa_prompt_attn_batch_gated(m.q, pools, m.sel_ids, m.steps_dev, m.cap, s, m.Qf,
                                                                             m.attn_h, ld_a > 0 ? ld_a : ZV, T, m.cs, qsa_o_bf16_ptr);
                    }
                    {
                        static bool told = false;   // once: which of the two fusions this run took
                        if (!told) {
                            told = true;
                            std::fprintf(stderr, "strata prefill: QSA layers: norm + rope in one pass %s, attention gate in the attention epilogue %s\n",
                                         qsa_fuse_nr() ? "on" : "off", gated ? "on" : "off");
                        }
                    }
                    // STRATA_PATTN_SM60=1 (qsa_pattn.hpp, sm_6x, int8 K/V): the decode kernels' output bit for bit from a
                    // score kernel and a value kernel that merges as it folds (no partials, no merge kernel), ~100
                    // queries a batch in the same scratch; any refusal or launch failure runs the loop below
                    if (!gated && !pruned_rows && (old_attn || !strata::kernels::qsa_prompt_attn_batch(m.q, pools, m.sel_ids, m.steps_dev, m.cap, s,
                                                                                        m.attn, T, m.cs)))
                        if (!(strata::kernels::pattn_mode() != 0 &&
                              strata::kernels::qsa_pattn_batch(m.q, pools, m.sel_ids, m.steps_dev, m.cap, s, m.attn_scratch,
                                                               (uint64_t) m.attn_batch *
                                                                   strata::kernels::qsa_decode_attn_scratch_floats(m.cap, s),
                                                               m.attn, T, m.cs)))
                        for (int64_t t0 = 0; t0 < T; t0 += m.attn_batch) {
                            const int64_t nb = std::min(m.attn_batch, T - t0);
                            strata::kernels::qsa_decode_attn_batch(m.q + t0 * kQW, pools, m.sel_ids + t0 * m.cap,
                                                                   m.steps_dev + t0 * strata::kernels::kStepCount, m.cap,
                                                                   s, m.attn_scratch, m.attn + t0 * kQW, nb, m.cs);
                        }
                    if (st.kv_rot || st.kv_hybrid) strata::kernels::fwht256_inplace_cuda(m.attn, T * kNHead, m.cs);
                    pt.mark(kPfQsa, cs);
                    if (!gated) gate_attn(m.attn, m.Qf, m.attn_h, T, m.cs, ld_a);
                    if (!native_proj(m.gemm, wo, m.attn_h, m.bo, T, v.name("attn_output.weight"), err, 0, ld_a, qsa_o_bf16 ? m.attn_h : nullptr)) return false;
                    if (loop_on) strata::kernels::loop_lora_add_f16(m.attn_h, (int) (ld_a ? ld_a : kQW), m.bo, (int) N, pass, l, strata::kernels::LoopTarget::kQsaO, (int) T, m.cs);
                    ++qsa_index;
                    if (!kv_prefetch_after(l + 1, qsa_index)) return false;
                } else {
                    // ======================= MoE =======================
                    const core::WeightRef *wr = need(v, "ffn_gate_inp.weight", err),
                                          *wgi = need(v, "ffn_gate_inp_shexp.weight", err),
                                          *wsg = need(v, "ffn_gate_shexp.weight", err),
                                          *wsu = need(v, "ffn_up_shexp.weight", err),
                                          *wsd = need(v, "ffn_down_shexp.weight", err);
                    if (!wr || !wgi || !wsg || !wsu || !wsd) return false;
                    pt.mark(kPfRouter, cs);
                    const bool defer_shared_early = !stream_all && stream_ahead_enabled();
                    bool rsh_cat_done = false;
                    int64_t rsh_sg_pad = 0, rsh_ld = 0;
                    if (rsh_cat_done) {
                        route(m.Dm, m.ids, m.w, T, m.g->n_expert, m.cs, rsh_ld);
                    } else {
                        if (!bf16_proj(m.gemm, wr, m.mixed_bf, m.logits, T, v.name("ffn_gate_inp.weight"), err, 0, m.mixed_bf_lo)) return false;
                        if (loop_on) strata::kernels::loop_lora_add(m.mixed, (int) N, m.logits, (int) m.g->n_expert, pass, l, strata::kernels::LoopTarget::kMoeGate, (int) T, m.cs);
                        route(m.logits, m.ids, m.w, T, m.g->n_expert, m.cs);
                    }
                    // RESEARCH HOOK (141-research, opt-in, never on by default): STRATA_DBG_FEAT=<file> dumps, per MoE layer and chunk,
                    // the routed ids + weights (and for the layers in STRATA_DBG_FEAT_LAYERS the router-input hidden state, bf16);
                    // STRATA_DBG_ROUTE_OVERRIDE=<file> replaces the routing of the layers listed in that file with the file's ids + weights.
                    {
                        static const char* feat_path = std::getenv("STRATA_DBG_FEAT");
                        static const char* ovr_path = std::getenv("STRATA_DBG_ROUTE_OVERRIDE");
                        if (feat_path != nullptr || ovr_path != nullptr) {
                            static std::FILE* ff = feat_path ? std::fopen(feat_path, "wb") : nullptr;
                            static std::vector<bool> featl = [] {
                                std::vector<bool> r(64, false);
                                const char* e = std::getenv("STRATA_DBG_FEAT_LAYERS");
                                std::string s = e ? e : "3,4,15,16,27,28,39,40";
                                size_t i = 0;
                                while (i < s.size()) { size_t j = s.find(',', i); if (j == std::string::npos) j = s.size(); int v = std::atoi(s.substr(i, j - i).c_str()); if (v >= 0 && v < 64) r[(size_t) v] = true; i = j + 1; }
                                return r;
                            }();
                            static int64_t posl[64] = {};
                            struct Ovr { std::vector<int32_t> ids; std::vector<float> w; };
                            static std::map<std::pair<int32_t, int32_t>, Ovr> ovr = [] {
                                std::map<std::pair<int32_t, int32_t>, Ovr> mp;
                                const char* p = std::getenv("STRATA_DBG_ROUTE_OVERRIDE");
                                std::FILE* f = p ? std::fopen(p, "rb") : nullptr;
                                if (f == nullptr) return mp;
                                int32_t h[3];
                                while (std::fread(h, 4, 3, f) == 3) {
                                    Ovr o; o.ids.resize((size_t) h[2] * K); o.w.resize((size_t) h[2] * K);
                                    if (std::fread(o.ids.data(), 4, o.ids.size(), f) != o.ids.size()) break;
                                    if (std::fread(o.w.data(), 4, o.w.size(), f) != o.w.size()) break;
                                    mp[{h[0], h[1]}] = std::move(o);
                                }
                                std::fclose(f);
                                std::fprintf(stderr, "route override: %zu records\n", mp.size());
                                return mp;
                            }();
                            const int32_t pos = (int32_t) posl[l & 63];
                            posl[l & 63] += T;
                            strata::rt::stream_sync((strata::rt::Stream) m.cs);
                            if (ff != nullptr) {
                                std::vector<int32_t> hid((size_t) T * K); std::vector<float> hw((size_t) T * K);
                                strata::rt::memcpy(hid.data(), m.ids, hid.size() * 4, strata::rt::CopyDeviceToHost);
                                strata::rt::memcpy(hw.data(), m.w, hw.size() * 4, strata::rt::CopyDeviceToHost);
                                std::vector<uint16_t> ids16(hid.size()), w16(hw.size());
                                for (size_t i = 0; i < hid.size(); ++i) { ids16[i] = (uint16_t) hid[i]; const uint32_t b = *(const uint32_t*) &hw[i]; w16[i] = (b & 0x7fffffffu) > 0x7f800000u ? (uint16_t) ((b >> 16) | 64u) : (uint16_t) ((b + 0x8000u) >> 16); }
                                const int32_t hd[4] = {(int32_t) l, pos, (int32_t) T, featl[(size_t) (l & 63)] ? 1 : 0};
                                std::fwrite(hd, 4, 4, ff);
                                std::fwrite(ids16.data(), 2, ids16.size(), ff);
                                std::fwrite(w16.data(), 2, w16.size(), ff);   // bf16 weights
                                if (hd[3]) {
                                    std::vector<uint16_t> hx((size_t) T * N);
                                    strata::rt::memcpy(hx.data(), m.mixed_bf, hx.size() * 2, strata::rt::CopyDeviceToHost);
                                    std::fwrite(hx.data(), 2, hx.size(), ff);
                                }
                            }
                            auto it = ovr.find({(int32_t) l, pos});
                            if (it != ovr.end() && (int64_t) it->second.ids.size() == T * K) {
                                strata::rt::memcpy(m.ids, it->second.ids.data(), (size_t) T * K * 4, strata::rt::CopyHostToDevice);
                                strata::rt::memcpy(m.w, it->second.w.data(), (size_t) T * K * 4, strata::rt::CopyHostToDevice);
                            }
                        }
                    }
                    // the shared expert and its scalar gate
                    // Run m.sg first while m.mixed_bf is still warm in L2 from gr_upmix + router (bit-exact reorder).
                    auto shared_expert = [&]() -> bool {
                        if (wgi->kind != core::WeightKind::Bf16InF32) { err = "prefill: shared gate is not BF16"; return false; }
                        bool sg_done = rsh_cat_done && rsh_sg_pad > 0;
                        if (!sg_done) {
                            m.gemm.bf16(m.mixed_bf, (const uint16_t*) wgi->data, m.sg, T, 1, N);
                            if (m.mixed_bf_lo) m.gemm.bf16(m.mixed_bf_lo, (const uint16_t*) wgi->data, m.sg, T, 1, N, 0, 1.0f);
                        }
                        bool sh_bf16 = false;
                        bool sh_cat_done = false;
                        if (rsh_cat_done) {
                            swiglu_pair_interleaved(m.Dm, m.sh_h, T, m.cs, &sh_bf16, rsh_ld, 256,
                                                    rsh_sg_pad > 0 ? m.sg : nullptr, 256 + 2 * kFF);
                            sh_cat_done = true;
                        }
                        if (sh_cat_done) {
                        } else {
                            if (!native_proj(m.gemm, wsg, m.mixed_h, m.sgate, T, v.name("ffn_gate_shexp.weight"), err, 0, 0, m.mixed_bf)) return false;
                            if (loop_on) strata::kernels::loop_lora_add(m.mixed, (int) N, m.sgate, kFF, pass, l, strata::kernels::LoopTarget::kShGate, (int) T, m.cs);
                            if (!native_proj(m.gemm, wsu, m.mixed_h, m.sup, T, v.name("ffn_up_shexp.weight"), err, 0, 0, m.mixed_bf)) return false;
                            if (loop_on) strata::kernels::loop_lora_add(m.mixed, (int) N, m.sup, kFF, pass, l, strata::kernels::LoopTarget::kShUp, (int) T, m.cs);
                            swiglu_pair(m.sgate, m.sup, m.sh_h, T, m.cs, loop_on ? nullptr : &sh_bf16);
                        }
                        if (!native_proj(m.gemm, wsd, m.sh_h, m.shared, T, v.name("ffn_down_shexp.weight"), err, 0, 0, sh_bf16 ? m.sh_h : nullptr)) return false;
                        if (loop_on) strata::kernels::loop_lora_add_f16(m.sh_h, kFF, m.shared, (int) N, pass, l, strata::kernels::LoopTarget::kShDown, (int) T, m.cs);
                        return true;
                    };
                    // Only the router needs to finish before readback. Queue the shared expert afterwards
                    // so it can overlap CPU grouping and the routed-only path's initial expert uploads.
                    const bool defer_shared = !stream_all && stream_ahead_enabled();
                    if (!defer_shared && !shared_expert()) return false;
                    // #136: STRATA_PF_FUSED=1 - the Q2_0 pack's experts on the fused int8 kernels (moe_fused.hpp),
                    // grouped on the GPU: no host sync.  Only where every expert's place is known before the routing -
                    // the streamed walk, in which every non-resident expert of the layer comes through the ring in id
                    // order - and where the MMQ buffers exist: they hold the fused path's own (the per-token int8
                    // activations in Xq, the int8 H in H, the grouping tables in GU).  Chunks below stream_all_min()
                    // keep MMQ; without the variable nothing here runs.  A native pack's layer takes the native kernels
                    // (moe_fused_iq.hpp) where they cover its two formats, else MMQ (or the FP16 path: IQ1_M).
                    const strata::kernels::cpu::ExpertLayout& lay = strata::kernels::cpu::expert_layout();
                    // APR (prism.hadamard): folded gate/up take H (s * x), folded down H (s * h), on the FP16 and MMQ
                    // paths and on the multi-GPU prompt paths (the peer, the layer split's helper: MMQ); the fused
                    // kernels do not rotate (and have no trellis types), so a folded layer takes MMQ instead
                    const bool had_gu = lay.native && lay.fmt[(size_t) l].had_gu;
                    const bool had_d = lay.native && lay.fmt[(size_t) l].had_d;
                    const bool use_mmq = mmq_plan().any && mmq_plan().layer[(size_t) l];
                    // STRATA_EXPERT_NIBBLE=1: a layer whose gate/up experts are 4-bit codes in their slots is gathered
                    // for MMQ as the GGUF blocks rebuilt from them (core::nibble::gather_gguf); every other expert path
                    // reads GGUF blocks in the slot, so it stops there instead (never a wrong answer)
                    const int had_block = lay.native ? lay.fmt[(size_t) l].had_block : 0;
                    const float* had_sx = had_gu ? m.had_sx[(size_t) l] : nullptr;   // resolved in init
                    const float* had_sh = had_d ? m.had_sh[(size_t) l] : nullptr;
                    const int mmq_gt = lay.native ? lay.fmt[(size_t) l].gu_type : 42;
                    const int mmq_dt = lay.native ? lay.fmt[(size_t) l].d_type : 42;
                    // --peer-device with MMQ: MMQ only, whether or not the peer took the prompt path (set_peer can decline), as
                    // fused_ring() chose MMQ's buffer layout.  Without MMQ the share is always declined: the
                    // kernels the walk picks without the flag, in MMQ's buffer layout (own_only_line.hpp peer_keeps_mmq)
                    const bool no_peer = !m.pp && !strata::prefill::peer_keeps_mmq(strata::mixture_of_experts::peer_portable(), kPfOwnOnlyBuild);
                    const bool fused_only = mmq_plan().any && mmq_plan().fo[(size_t) l];
                    // a Hadamard-folded layer (APR / Gyro) on the fused kernels: only the trellis pairs (CUDA, STRATA_PF_FUSED_TQ=1: native_supported
                    // answers for them only with it), block 128: the gate/up input rotated into m.Xr as the MMQ path does, the down input
                    // rotated inside experts_native (fused::set_down_rotation); every other folded layer keeps MMQ
                    const bool fold_ok = had_block == 128 && ((mmq_gt == 145 && mmq_dt == 146) || (mmq_gt == 144 && mmq_dt == 144)) &&
                                         (!had_gu || m.Xr != nullptr);
                    const bool fp8_supported = lay.native && !had_gu && !had_d && !lay.fmt[(size_t) l].tail_off && fp8_mxf_prefill_wanted(mmq_gt, mmq_dt);
                    const bool fused_nat = (use_mmq || fused_only) && stream_all && no_peer && lay.native &&
                                           ((((!had_gu && !had_d) || fold_ok) && fused::native_supported(mmq_gt, mmq_dt)) || fp8_supported);
                    const bool fused_l = ((use_mmq || fused_only) && stream_all && no_peer && !lay.native && fused::enabled()) || fused_nat;
                    bool dm16_used = false;   // STRATA_PF_DM16: this layer's down rows are FP16 (fused::dm_f16_used() after the experts)
                    bool fz_staged_l = false;   // P4-SMALL: this staged chunk's groups ran on the fused kernels (GU / H hold their tables and int8 rows)
                    if (m.group_cap > 0 && (fused_l || !use_mmq)) {   // GU / H / Hq are one group's size
                        err = "prefill: STRATA_PF_GROUP_SCRATCH needs MMQ on every layer (a layer took the fused or FP16 path)";
                        return false;
                    }
                    // #583 / #954: the fused layout's GU/H/Xq hold the grouping tables and the int8 rows, sized for
                    // stream_all_min() - 1 tokens of MMQ's rows, so a layer that takes MMQ or the FP16 path at the FULL
                    // chunk would write T*K rows into a (stream_all_min() - 1)*K-row buffer: an illegal access, or a kernel
                    // that never returns (the first ck() to see it is `prefill mmq: iota`, one prompt later).  fused_layout()
                    // and fused_ring() keep the shrink and this decision in step; this is the backstop for anything that
                    // drifts: a clear error, never a hang.
                    // STRATA_DBG_FORCE_SLOW_LAYER=1 (a test of the backstop): layer 0 counts as one the fused path does not take
                    static const bool force_slow = [] { const char* e = std::getenv("STRATA_DBG_FORCE_SLOW_LAYER"); return e && e[0] == '1'; }();
                    if ((!fused_l || (force_slow && l == 0)) && m.fused_bufs && T >= stream_all_min()) {
                        err = "prefill: the fused layout's MoE buffers are too small for layer " + std::to_string(l) +
                              "'s expert path at a chunk of " + std::to_string(T) + " tokens";
                        return false;
                    }
                    size_t n_order = 0;                   // the routed experts (the debug report; unknown when fused)
                    bool peer_now = false;                // multi-GPU: the peer computed rows of this layer (MMQ path only)
                    // set_cpu_pool: this layer's CPU experts (rows [T * K - rows_cpu, T * K) of Dm), computed on a thread
                    // that reads on_cpu: declared first, so the future (which waits for the thread) goes first
                    std::vector<char> on_cpu;
                    std::vector<const uint8_t*> cpu_blob;   // the CPU experts' blobs, taken on this thread (the source is not thread-safe)
                    double cpu_ms = 0;                    // the thread's time (the measured share)
                    std::future<bool> cpu_fut;
                    bool cpu_x_async = false;
                    int64_t rows_cpu = 0, n_cpu = 0, n_stream = 0, cpu_at = 0;   // cpu_at: the CPU's first row of Dm
                    bool cpu_arm = true;                  // auto: this layer may share (false: the arm without)
                    int cpu_set = -1;                     // auto: the wall events' set, -1 when not measured
                    bool cpu_cold = false;                // auto: one-time costs in the window (no reading)
                    if (fused_l) {
                        constexpr int kTypeNvfp4 = (int) strata::quant::Type::NVFP4;
                        const bool fp4_nat = fused_nat && !had_gu && !had_d && mmq_gt == kTypeNvfp4 &&
                                             mmq_dt == kTypeNvfp4 && fp4_tc::wanted();
                        const bool fp8_nat = !fp4_nat && fused_nat && fp8_supported;
                        if (fp4_nat) {
                            if (static bool said_fp4 = false; !said_fp4) {
                                said_fp4 = true;
                                std::fprintf(stderr, "strata: prompt NVFP4 experts on the Blackwell mxf4nvf4 tensor-core "
                                                     "kernels (STRATA_PREFILL_NVFP4=w4a4)\n");
                            }
                        } else if (fp8_nat) {
                            if (static bool said_fp8 = false; !said_fp8) {
                                said_fp8 = true;
                                std::fprintf(stderr, "strata: prompt experts on the Blackwell mxf8f6f4 tensor-core "
                                                     "kernels (STRATA_PF_MXFP8_MOE=0 disables)\n");
                            }
                        } else if (static bool said = false; !said) {
                            said = true;
                            std::fprintf(stderr, "strata: prompt experts on the fused int8 kernels (STRATA_PF_FUSED=1, "
                                                 "#136)\n");
                        }
                        pt.mark(kPfGather, cs);
                        // the layer's input to NVFP4 (Blackwell w4a4), MXFP8 (Blackwell mxf8f6f4), or int8 once per token
                        if (fp4_nat) fp4_tc::quantize_act(m.mixed, T, N, m.Xq, m.cs);
                        else if (fp8_nat) fp8_mxf_tc::quantize_act(m.mixed, T, N, m.Xq, m.cs);
                        else if (fused_nat && had_gu) {   // (a folded trellis gate/up: its input rotated, as the MMQ path's xsrc = m.Xr)
                            strata::kernels::hadamard_rows(m.mixed, m.Xr, T, N, had_block, had_sx, m.cs);
                            fused::quantize_act_native(m.Xr, T, N, m.Xq, m.cs);
                        } else if (fused_nat) {
                            // When native_h12p/h11p (FP16 WMMA on m.mixed_h) handles this layer, skip unused INT8 activation quant
                            if (!((strata::core::r9700_pf_active() || (strata::core::kqp_amd_pf() && m.mixed_h != nullptr)) && !had_gu && !had_d && fused::h11p_wanted() && fused::h11p_takes_pair(mmq_gt, mmq_dt)))
                                fused::quantize_act_native(m.mixed, T, N, m.Xq, m.cs);
                        }
                        else fused::quantize_act(m.mixed, T, N, m.Xq, m.cs);
                        // (a folded trellis down: H rotated inside experts_native; off again after the layer's launches)
                        if (fused_nat && had_d) fused::set_down_rotation(true, had_sh);
                        // STRATA_PF_P1A=1 (gfx1151): the layer input's FP16 rows for the P1A kernels (p1a_input keeps nullptr otherwise)
                        if (fused_nat && !fp4_nat && !fp8_nat) fused::p1a_input(had_gu ? nullptr : m.mixed_h, m.H_bytes);
                        bool p1a_layer = false;
                        fused::group(m.ids, T * K, (int) K, (int) m.g->n_expert, m.GU, m.slot_dev, m.src_dev, m.cs);
                        // launches over the experts in id order, each at most kMaxBatch experts (STRATA_PF_BATCH: below)
                        // of which at most a third of the ring streamed: the next batch's blobs arrive while one computes.
                        // An expert the routing did not pick has no tiles; its ring slot is given back with its batch.
                        const size_t per = (size_t) std::max(1, m.ring / 3);
                        size_t k = seq_start[sidx];
                        const size_t kend = seq_start[sidx + 1];
                        // STRATA_PF_BATCH=N (opt-in): experts per launch (the same rows, so the same bits; a launch is one
                        // persistent grid, so fewer launches leave fewer grid tails) - at most kMaxBatch, or up to
                        // kBatchRoom in a WideBatch on the native NT = 256 kernels (STRATA_PF_FUSED_NT=256 or _F16=1) or
                        // the warp-specialized kernel (STRATA_PF_FUSED_WS=1)
                        static const int pf_batch = [] {
                            const char* v = std::getenv("STRATA_PF_BATCH");
                            const int n = v ? std::atoi(v) : 0;
                            return n > 0 ? std::min(n, fused::kBatchRoom) : fused::kMaxBatch;
                        }();
                        const bool wide = fused_nat && !fp4_nat && !fp8_nat && pf_batch > fused::kMaxBatch && fused::native_wide();
                        const int per_launch = wide ? pf_batch : std::min(pf_batch, fused::kMaxBatch);
                        for (int32_t e = 0; e < m.g->n_expert;) {
                            fused::Batch b;
                            std::optional<fused::WideBatch> wb;   // wide: the launch's pointers (b keeps e0 / e1)
                            if (wide) wb.emplace();
                            const uint8_t** blob = wb ? wb->blob : b.blob;
                            b.e0 = e;
                            const size_t k0 = k;
                            for (; e < m.g->n_expert && e - b.e0 < per_launch; ++e) {
                                if (k < kend && seq[k].e == e) {
                                    if (k - k0 == per) break;
                                    blob[e - b.e0] = m.stage_dev[k % (size_t) m.ring];
                                    ++k;
                                } else {                  // not streamed: resident (the walk streams all others)
                                    blob[e - b.e0] = m.cache->device_slot(m.host_res[(size_t) l * m.g->n_expert + e]);
                                    // counted whether routed or not (the routing stays on the GPU): at a streamed
                                    // chunk's size (>= 1024 tokens x 10 of 512) nearly every expert is routed
                                    ++stats_.experts_resident;
                                }
                            }
                            b.e1 = e;
                            if (k > k0) {
                                // one copy stream, in order: the batch's last blob covers the others
                                pt.mark(kPfWaitCopy, cs);
                                wait_issued(k - 1);
                                wait_copied(k - 1, (k - 1) % (size_t) m.ring);
                            }
                            pt.mark(kPfGemmGU, cs);
                            if (fp4_nat) {
                                const auto& f = lay.fmt[(size_t) l];
                                const fused::NativeGeom ng{f.gu_type, f.d_type, f.gu_row, f.d_row, f.up_off, f.down_off};
                                fp4_tc::experts(b, ng, (int) m.g->n_expert, T * K, m.GU, m.Xq, m.src_dev, m.H, m.Dm, m.cs);
                            } else if (fp8_nat) {
                                fp8_mxf_tc::want_dm_f16(pf_dm16() && rows_cpu == 0 && !peer_now && ((reinterpret_cast<uintptr_t>(m.shared) | reinterpret_cast<uintptr_t>(m.bo)) & 15) == 0);
                                const auto& f = lay.fmt[(size_t) l];
                                const fused::NativeGeom ng{f.gu_type, f.d_type, f.gu_row, f.d_row, f.up_off, f.down_off};
                                fp8_mxf_tc::experts(b, ng, (int) m.g->n_expert, T * K, m.GU, m.Xq, m.src_dev, m.H, m.Dm, m.cs);
                                dm16_used = fp8_mxf_tc::dm_f16_used();
                            } else if (fused_nat) {
                                fused::want_dm_f16(pf_dm16() && rows_cpu == 0 && !peer_now && ((reinterpret_cast<uintptr_t>(m.shared) | reinterpret_cast<uintptr_t>(m.bo)) & 15) == 0);
                                const auto& f = lay.fmt[(size_t) l];
                                const fused::NativeGeom ng{f.gu_type, f.d_type, f.gu_row, f.d_row, f.up_off, f.down_off};
                                if (wb) {
                                    wb->e0 = b.e0;
                                    wb->e1 = b.e1;
                                    fused::experts_native(*wb, ng, (int) m.g->n_expert, T * K, m.GU, m.Xq, m.src_dev,
                                                          m.H, m.Dm, m.cs);
                                } else {
                                    fused::experts_native(b, ng, (int) m.g->n_expert, T * K, m.GU, m.Xq, m.src_dev, m.H,
                                                          m.Dm, m.cs);
                                }
                                dm16_used = fused::dm_f16_used();
                                p1a_layer = p1a_layer || fused::p1a_used();
                            } else {
                                fused::experts(b, (int) m.g->n_expert, T * K, m.GU, m.Xq, m.src_dev, m.H, m.Dm, m.cs);
                            }
                            // One event releases the batch's slots (the grouped flush idiom at the flush below):
                            // give_back hands them back together and the consumer waited on the batch's last copy
                            // only, so a record per slot was ~128 WDDM submissions a batch for the same release.
                            // The issuer's per-slot waits then share one event and collapse with
                            // STRATA_PREFILL_COPY_WAIT_DEDUPE=1. STRATA_PF_SLOT_EVENTS=1: the earlier per-slot records.
                            static const bool slot_events = [] {
                                const char* v = std::getenv("STRATA_PF_SLOT_EVENTS");
                                return v != nullptr && v[0] == '1';
                            }();
                            if (k > k0 && !slot_events) {
                                const int rel = (int) ((k - 1) % (size_t) m.ring);
                                strata::rt::event_record(m.used[rel], m.cs);
                                for (size_t kk = k0; kk < k; ++kk) m.used_of[kk % (size_t) m.ring] = rel;
                            } else {
                                for (size_t kk = k0; kk < k; ++kk) {
                                    strata::rt::event_record(m.used[kk % (size_t) m.ring], m.cs);
                                    m.used_of[kk % (size_t) m.ring] = (int) (kk % (size_t) m.ring);
                                }
                            }
                            if (k > k0) {
                                consumed = k;
                                give_back(consumed);
                            }
                        }
                        if (fused_nat && had_d) fused::set_down_rotation(false, nullptr);
                        if (fused_nat && fused::p1a_wanted()) {
                            fused::p1a_input(nullptr, 0);
                            p1a_report(lay.fmt, (size_t) l, p1a_layer);
                        }
                    } else {
                        // group the (token, k) pairs by expert on the host
                        pt.mark(kPfHostGroup, cs);
                        // (the sync below also orders this layer's writes of slot/src/bounds after the previous
                        // layer's kernels that read them)
                        const bool grp_mapped = m.grp_host != nullptr;
                        int32_t* ids_h = grp_mapped ? m.grp_host : m.ids_host.data();
                        int32_t* slot_h = grp_mapped ? m.grp_host + m.grp_tk : m.slot_host.data();
                        int32_t* src_h = grp_mapped ? m.grp_host + 2 * m.grp_tk : m.src_host.data();
                        if (grp_mapped) copy_i32(m.grp_dev, m.ids, T * K, m.cs);
                        else if (m.up_ring.d2h_sync(m.ids_host.data(), m.ids, (size_t) T * K * 4, m.cs) != strata::rt::Ok) {
                            err = "prefill: the routed ids' download failed";   // #1996
                            return false;
                        }
                        bool cpu_maybe = pool_hold.held && !stream_all && m.src != nullptr && !m.cpu_dead &&
                                         lay.native && (!m.pp || pf_peer_cpu()) && !lay.fmt.empty();
                        if (strata::core::rdna23_exact() && strata::core::rdna23_cpu_active()) {   // (EXACT alone, a refused card or a CUDA build: the default share)
                            bool exact_i8_pair = false;
#if defined(__x86_64__) || defined(_M_X64)
                            static const bool no_i8_cpu_exact = [] {
                                const char* e = std::getenv("STRATA_RDNA23_NO_I8_CPU");
                                return e != nullptr && e[0] == '1';
                            }();
                            const auto& fmt_l = lay.fmt[(size_t) l];
                            exact_i8_pair = T >= 1536 && !no_i8_cpu_exact &&
                                            !strata::kernels::cpu::q2_native_kernels(mmq_gt) &&
                                            mmq_dt != 12 && fmt_l.tail_off == 0 && !fmt_l.had_gu && !fmt_l.had_d &&
                                            strata::kernels::cpu::i8_cpu_avx512_supported(mmq_gt, mmq_dt) &&
                                            !fused::native_supported(mmq_gt, mmq_dt);
#endif
                            if (!exact_i8_pair) cpu_maybe = false;
                        }
                        // The share's two pinned buffers are small (~50 MB) but are had mid-request, when the host may have
                        // nothing left (0.1.41 report: tight RAM, chats failing).  A buffer that cannot be had ends the share
                        // for this engine - the GPU takes every expert, as with STRATA_PREFILL_CPU_SHARE=0 - instead of
                        // failing the request.
                        auto cpu_share_off = [&](const char* what) {
                            m.cpu_dead = true;
                            cpu_maybe = false;
                            std::fprintf(stderr, "prefill: the CPU share is off for this run: the host could not give %s "
                                                 "(RAM is short); the GPU streams every expert\n", what);
                        };
                        // auto shares only while the layers that share cost less per non-resident expert than their
                        // neighbours that do not.  #1282 (RX 7900 GRE + 5700X3D): every share lost, auto's 0.47 by
                        // 4.5%, the host's issue time per streamed expert rising 107 -> 200 us with the CPU busy -
                        // a cost g / (c + g) cannot see, as both sides are measured with the share on.  The first
                        // eligible layers alternate, without first, until CPU_MIN_RATIOS ratios are in; then the
                        // cheaper arm, and every CPU_PROBE-th layer the other one (a prime: the probes move across
                        // the layers from one chunk to the next), so both stay measured.
                        if (cpu_maybe && cpu_share_env() < 0.0 && !strata::core::rdna23_active()) {
                            constexpr int64_t CPU_PROBE = 29;
                            constexpr int CPU_MIN_RATIOS = 3;
                            const int64_t i = m.cpu_layers++;
                            cpu_arm = m.cpu_nratio < CPU_MIN_RATIOS ? (i & 1) != 0 : (i % CPU_PROBE == 0) != m.cpu_gate;
                            if (m.cpu_first_l < 0) m.cpu_first_l = l;
                            cpu_cold = l == m.cpu_first_l;
                            if (m.cpu_wall[0] == nullptr)
                                for (strata::rt::Event& e : m.cpu_wall) strata::rt::event_create(&e);
                            cpu_set = (int) (i & 1);
                            strata::rt::event_record(m.cpu_wall[2 * cpu_set], m.cs);
                        }
                        if (cpu_maybe && cpu_arm) {
                            const size_t want = (size_t) T * N;
                            if (m.cpu_x_n < want) {
                                cpu_cold = true;
                                if (m.cpu_x) strata::rt::free_host(m.cpu_x);
                                m.cpu_x = nullptr;
                                m.cpu_x_n = 0;
                                if (strata::rt::host_alloc((void**) &m.cpu_x, want * sizeof(float), strata::rt::HostAllocDefault) != strata::rt::Ok) {
                                    (void) strata::rt::last_error();
                                    m.cpu_x = nullptr;
                                    cpu_share_off("the activation buffer");
                                } else {
                                    m.cpu_x_n = want;
                                }
                            }
                            if (cpu_maybe) {
                                if (m.cpu_x_stream != nullptr && m.cpu_x_ready != nullptr && m.cpu_x_done != nullptr) {
                                    strata::rt::event_record(m.cpu_x_ready, m.cs);
                                    strata::rt::stream_wait_event(m.cpu_x_stream, m.cpu_x_ready, 0);
                                    strata::rt::memcpy_async(m.cpu_x, m.mixed, want * sizeof(float), strata::rt::CopyDeviceToHost, m.cpu_x_stream);
                                    strata::rt::event_record(m.cpu_x_done, m.cpu_x_stream);
                                    cpu_x_async = true;
                                } else {
                                    strata::rt::memcpy_async(m.cpu_x, m.mixed, want * sizeof(float), strata::rt::CopyDeviceToHost, m.cs);
                                }
                            }
                        }
                        // #579: a stall here is the GPU (this layer's attention and router, or the previous layer's
                        // work), not the host: the watchdog's report says so (only its text changes)
                        core::progress_at("reading the prompt (batched): waiting for the GPU (attention, router) at layer",
                                          l, p0);
                        strata::rt::stream_sync(m.cs);
                        core::progress_at("reading the prompt (batched): layer", l, p0);
                        if (on_routes) on_routes(l, ids_h, T * K);   // 149-prefetch: the RAM policy's prompt seed
                        if (cpu_maybe) {   // the rows buffer, once, at its largest (an expert takes at most MAXT tokens' rows)
                            const int64_t nt_cap = std::max<int64_t>(cpu_share_nt(), strata::kernels::cpu::MAXT);
                            const size_t cap = (strata::core::rdna23_active()
                                ? (size_t) std::min<int64_t>({T * K, nt_cap * m.g->n_expert, share_rows_max()})
                                : (size_t) std::min<int64_t>(T * K, (int64_t) strata::kernels::cpu::MAXT * m.g->n_expert)) * N;
                            if (m.cpu_rows_n < cap) {
                                if (m.cpu_rows) strata::rt::free_host(m.cpu_rows);
                                m.cpu_rows = nullptr;
                                m.cpu_rows_n = 0;
                                if (strata::rt::host_alloc((void**) &m.cpu_rows, cap * sizeof(float), strata::rt::HostAllocDefault) != strata::rt::Ok) {
                                    (void) strata::rt::last_error();
                                    m.cpu_rows = nullptr;
                                    cpu_share_off("the rows buffer");
                                } else {
                                    m.cpu_rows_n = cap;
                                }
                            }
                        }
                        if (m.cpu_pend) {   // the measured share: the last CPU-sharing layer's GPU time is final now
                            m.cpu_pend = false;
                            float g_ms = 0;
                            if (strata::rt::event_elapsed_time(&g_ms, m.cpu_ev[0], m.cpu_ev[1]) == strata::rt::Ok) {
                                constexpr double a = 0.25;
                                const double c = m.pend_cpu_ms / (double) m.pend_n_cpu, g = g_ms / (double) m.pend_n_gpu;
                                m.cpu_c_ms = m.cpu_c_ms > 0 ? m.cpu_c_ms + a * (c - m.cpu_c_ms) : c;
                                m.cpu_g_ms = m.cpu_g_ms > 0 ? m.cpu_g_ms + a * (g - m.cpu_g_ms) : g;
                                if (strata::core::rdna23_active() && m.pend_cpu_ms > 0.05 && g_ms > 0.05f) {
                                    const double cur = m.cpu_share_now > 0.0 ? m.cpu_share_now : 0.50;
                                    const double target = std::clamp(cur * std::sqrt((0.95 * (double) g_ms) / m.pend_cpu_ms), 0.10, 0.78);
                                    m.cpu_share_now = cur + 0.50 * (target - cur);
                                } else {
                                    m.cpu_share_now = std::clamp(m.cpu_g_ms / (m.cpu_c_ms + m.cpu_g_ms), 0.05, 0.9);
                                }
                                stats_.cpu_share_balanced = m.cpu_share_now;
                                ++stats_.cpu_share_readings;
                            }
                        }
                        if (m.pend_wall) {   // the last eligible layer's wall, and its ratio to the one before it
                            float w_ms = 0;
                            if (strata::rt::event_elapsed_time(&w_ms, m.cpu_wall[2 * m.pend_set], m.cpu_wall[2 * m.pend_set + 1]) == strata::rt::Ok) {
                                const double w = w_ms / (double) m.pend_wall_n;
                                if (m.last_arm != 0 && m.last_arm != m.pend_wall && m.pend_l > m.last_l) {   // same chunk
                                    std::rotate(m.cpu_ratio, m.cpu_ratio + 1, m.cpu_ratio + Impl::CPU_RATIOS);
                                    m.cpu_ratio[Impl::CPU_RATIOS - 1] = m.pend_wall == 2 ? w / m.last_w : m.last_w / w;
                                    m.cpu_nratio = std::min(m.cpu_nratio + 1, Impl::CPU_RATIOS);
                                    double v[Impl::CPU_RATIOS];
                                    std::copy(m.cpu_ratio + Impl::CPU_RATIOS - m.cpu_nratio, m.cpu_ratio + Impl::CPU_RATIOS, v);
                                    std::nth_element(v, v + m.cpu_nratio / 2, v + m.cpu_nratio);   // even: the upper one
                                    m.cpu_gate = v[m.cpu_nratio / 2] < 1.0;
                                }
                                // debug: STRATA_DBG_CPU_GATE=1 prints each reading and what the next layers do
                                if (static const bool dbg = std::getenv("STRATA_DBG_CPU_GATE") != nullptr; dbg)
                                    std::fprintf(stderr, "cpu gate: layer %d %s, %lld non-resident, %.2f ms (%.4f a expert) -> %s\n",
                                                 m.pend_l, m.pend_wall == 2 ? "shared" : "not shared", (long long) m.pend_wall_n,
                                                 w_ms, w, m.cpu_gate ? "share" : "do not share");
                                m.last_arm = m.pend_wall;
                                m.last_l = m.pend_l;
                                m.last_w = w;
                            }
                            m.pend_wall = 0;
                        }
                        pt.fold();
                        if (pe.on) {   // the peer's marks so far are done: the primary waited for its last rows
                            int pd = 0; strata::rt::get_device(&pd); strata::rt::set_device(pe.dev); strata::rt::stream_sync(m.pp->s); pe.fold(); strata::rt::set_device(pd);
                        }
                        if (defer_shared) {
                            pt.mark(kPfRouter, cs);   // keep the existing router+shared timing attribution
                            if (!shared_expert()) return false;
                            pt.mark(kPfHostGroup, cs);
                        }
                        std::fill(m.cnt.begin(), m.cnt.end(), 0);
                        for (int64_t i = 0; i < T * K; ++i) {
                            const int32_t e = ids_h[(size_t) i];
                            if (e < 0 || e >= m.g->n_expert) { err = "prefill: routed id out of range"; return false; }
                            ++m.cnt[(size_t) e];
                        }
                        // STRATA_PREFILL_ROUTED_STREAM: this layer's routing to the issuer (it drops the unrouted entries
                        // it has not issued yet; the walk below gives every unrouted entry back without reading it)
                        if (rs_on) rs_gate.publish(l, m.cnt.data());
                        const bool pre_mmq = mmq_plan().any && mmq_plan().layer[(size_t) l];
                        const bool pre_peer_i8 = m.pp && m.pp->compact && m.pp->fr_xq != nullptr && m.pp->i8_rec != nullptr &&
                                                 !fused_l && peer_layer_i8_ok(l);
                        const bool pre_peer = pre_mmq || pre_peer_i8;
                        // STRATA_PF_PEER_CPU: an expert the peer computes below (streamed to it, or held by it) is not
                        // the CPU's to take, nor one the primary would stream
                        auto peer_takes = [&](int32_t e) -> bool {
                            if (!m.pp || !pre_peer) return false;
                            const size_t i = (size_t) l * m.g->n_expert + e;
                            if (!m.pp->ps_flag.empty() && m.pp->ps_flag[i]) return true;
                            return m.pp->peer != nullptr && m.pp->peer->has(l, e);
                        };
                        if (cpu_maybe) {
                            std::vector<std::pair<int32_t, int32_t>> cand;   // (tokens, expert)
                            int64_t nstream = 0;
                            for (int32_t e = 0; e < m.g->n_expert; ++e) {
                                const int32_t c = m.cnt[(size_t) e];
                                if (c == 0 || (m.host_res && m.cache && m.host_res[(size_t) l * m.g->n_expert + e] >= 0))
                                    continue;
                                if (peer_takes(e)) continue;
                                ++nstream;
                                // a blob the CPU reads from RAM: page-locked, or any other that is not assembled into a
                                // short-lived buffer (the arena's unpinned part, the mapped experts.bin's pages)
                                if (c <= cpu_share_nt() && (m.src->pinned(l, e) || !m.src->transient(l, e)))
                                    cand.emplace_back(c, e);
                            }
                            std::sort(cand.begin(), cand.end());
                            const double share = cpu_share_env() >= 0.0 ? cpu_share_env() : cpu_arm ? m.cpu_share_now : 0.0;
                            const size_t take = std::min(cand.size(), (size_t) std::llround(share * (double) nstream));
                            n_stream = nstream;
                            // The CPU thread touches no ExpertSource (its blob() counts reads without a lock, and its
                            // calls race with this thread's own blob_stable()/pinned() ones): the pointers are taken
                            // here, and an expert without a stable blob stays on the GPU.
                            for (size_t i = 0; i < cand.size() && n_cpu < (int64_t) take; ++i) {
                                const int32_t e = cand[i].second;
                                if (rows_cpu + cand[i].first > share_rows_max()) break;   // (only a wide group, STRATA_PREFILL_CPU_SHARE_NT, gets near it)
                                const uint8_t* b = m.src->blob_stable(l, e);
                                if (b == nullptr) continue;
                                if (on_cpu.empty()) {
                                    on_cpu.assign((size_t) m.g->n_expert, 0);
                                    cpu_blob.assign((size_t) m.g->n_expert, nullptr);
                                }
                                on_cpu[(size_t) e] = 1;
                                cpu_blob[(size_t) e] = b;
                                rows_cpu += cand[i].first;
                                ++n_cpu;
                            }
                        }
                        // multi-GPU: the rows of the experts the peer computes go last, as one block [peer_at, T*K)
                        std::vector<char> on_peer;
                        int64_t rows_local = T * K, rows_peer = 0;
                        if (m.pp && pre_peer) {
                            on_peer.assign((size_t) m.g->n_expert, 0);
                            for (int32_t e = 0; e < m.g->n_expert; ++e) {
                                const int32_t c = m.cnt[(size_t) e];
                                if (c > 0 && !m.pp->ps_flag.empty() && m.pp->ps_flag[(size_t) l * m.g->n_expert + e]) {   // peer-streamed
                                    on_peer[(size_t) e] = 2;
                                    rows_peer += c;
                                    continue;
                                }
                                if (c == 0 || (m.host_res && m.cache && m.host_res[(size_t) l * m.g->n_expert + e] >= 0) ||
                                    !m.pp->peer || !m.pp->peer->has(l, e))
                                    continue;
                                if (rows_peer + c > m.pp->cap_rows) { ++m.pp->over_cap; continue; }
                                on_peer[(size_t) e] = 1;
                                rows_peer += c;
                            }
                            rows_local = T * K - rows_peer;
                        }
                        // STRATA_PF_PEER_CPU: beside the peer the CPU's block goes before the peer's, which stays the tail
                        // (its combine takes every row from back_at on); alone, last as before
                        const bool tier_sort = detail::mmq_tier_sort_requested();
                        const bool cpu_mid = !on_peer.empty() && !on_cpu.empty();
                        std::vector<int32_t> order_peer_res;
                        if (tier_sort && pre_peer && !on_peer.empty()) {
                            for (int32_t e = 0; e < m.g->n_expert; ++e)
                                if (m.cnt[(size_t) e] > 0 && on_peer[(size_t) e] == 1) order_peer_res.push_back(e);
                            std::sort(order_peer_res.begin(), order_peer_res.end(), [&](int32_t a, int32_t b) {
                                if (m.cnt[(size_t) a] != m.cnt[(size_t) b]) return m.cnt[(size_t) a] < m.cnt[(size_t) b];
                                return a < b;
                            });
                        }
                        {
                            int32_t r = 0;
                            for (int32_t e = 0; e < m.g->n_expert; ++e)
                                if ((on_peer.empty() || !on_peer[(size_t) e]) && (on_cpu.empty() || !on_cpu[(size_t) e])) {
                                    m.off[(size_t) e] = r;
                                    r += m.cnt[(size_t) e];
                                }
                            for (int32_t e = 0; e < m.g->n_expert && cpu_mid; ++e)   // the CPU's block, before the peer's
                                if (on_cpu[(size_t) e]) { m.off[(size_t) e] = r; r += m.cnt[(size_t) e]; }
                            // the peer's rows in order_peer's order (peer-held, then peer-streamed): its groups need them contiguous
                            if (!order_peer_res.empty()) {
                                for (int32_t e = 0; e < m.g->n_expert; ++e)
                                    if (on_peer[(size_t) e] == 1 && m.cnt[(size_t) e] == 0) m.off[(size_t) e] = r;
                                for (int32_t e : order_peer_res) { m.off[(size_t) e] = r; r += m.cnt[(size_t) e]; }
                                for (int32_t e = 0; e < m.g->n_expert; ++e)
                                    if (on_peer[(size_t) e] == 2) { m.off[(size_t) e] = r; r += m.cnt[(size_t) e]; }
                            } else {
                                for (int kind = 1; kind <= 2 && !on_peer.empty(); ++kind)
                                    for (int32_t e = 0; e < m.g->n_expert; ++e)
                                        if (on_peer[(size_t) e] == kind) { m.off[(size_t) e] = r; r += m.cnt[(size_t) e]; }
                            }
                            for (int32_t e = 0; e < m.g->n_expert && !on_cpu.empty() && !cpu_mid; ++e)   // the CPU's block, last
                                if (on_cpu[(size_t) e]) { m.off[(size_t) e] = r; r += m.cnt[(size_t) e]; }
                            m.off[(size_t) m.g->n_expert] = r;
                            rows_local -= rows_cpu;
                        }
                        cpu_at = cpu_mid ? rows_local : T * K - rows_cpu;              // the CPU's first row
                        const int64_t peer_at = cpu_mid ? rows_local + rows_cpu : rows_local;       // the peer's first row
                        std::vector<int32_t> fill(m.off.begin(), m.off.end() - 1);
                        for (int64_t i = 0; i < T * K; ++i) {
                            const int32_t e = ids_h[(size_t) i];
                            const int32_t p = fill[(size_t) e]++;
                            slot_h[(size_t) i] = p;
                            src_h[(size_t) p] = (int32_t) (i / K);
                        }
                        // the experts, in id order: resident ones from VRAM, the others through the staging ring
                        std::vector<int32_t> order, order_peer;
                        if (!order_peer_res.empty()) order_peer = order_peer_res;
                        for (int32_t e = 0; e < m.g->n_expert; ++e)
                            if (m.cnt[(size_t) e] > 0 && (on_peer.empty() || on_peer[(size_t) e] != 2) &&
                                (on_cpu.empty() || !on_cpu[(size_t) e])) {
                                if (!on_peer.empty() && on_peer[(size_t) e]) {
                                    if (order_peer_res.empty()) order_peer.push_back(e);
                                } else {
                                    order.push_back(e);
                                }
                            }
                        for (int32_t e = 0; e < m.g->n_expert && !on_peer.empty(); ++e)   // the peer-streamed ones last:
                            if (on_peer[(size_t) e] == 2) order_peer.push_back(e);        // their copies get the most time
                        // Aurora (STRATA_MMQ_RESIDENT_SORT_NE=1, opt-in) and GPUOS tiered sort (STRATA_MMQ_TIER_SORT=1,
                        // opt-in): MMQ groups take experts partitioned by readiness tier (VRAM resident -> pinned RAM ->
                        // unpinned/file stager) and sorted by row count within each tier, so each 16-expert group's
                        // max_rows (its padded tile rows) is close to its experts' own while ready tiers launch before
                        // host-staged ones; slot/src/off are rebuilt coherently before the upload, and the routed ids,
                        // weights and within-expert row order stay as they are.
                        // STRATA_MMQ_GROUP_SORT=1 (opt-in, exact): the same order for the full groups only, where each
                        // tile is one block's whole K (MmqPlan::group_sort); the partial group keeps its ID order and bits.
                        // STRATA_MMQ_RESIDENT_SORT_NE=1 / STRATA_MMQ_TIER_SORT=1 take precedence (sorting the partial group too).
                        const bool sort_all = detail::mmq_resident_sort_requested() || tier_sort;
                        const bool sort_full = !sort_all && use_mmq && mmq_plan().group_sort[(size_t) l] &&
                                               order.size() >= (size_t) MMQ_GROUP;
                        const int32_t* layer_res = m.host_res && m.cache ? m.host_res + (size_t) l * m.g->n_expert : nullptr;
                        if (detail::mmq_resident_sort_eligible(tier_sort || ((sort_all || sort_full) && on_peer.empty()), use_mmq, lay.native,
                                m.cache != nullptr, layer_res, m.g->n_expert, stream_all,
                                !stream_all || seq_start[sidx] == seq_start[sidx + 1], tier_sort)) {
                            std::vector<char> layer_pin;
                            if (tier_sort && !stream_all && m.src != nullptr) {
                                layer_pin.assign((size_t) m.g->n_expert, 0);
                                for (int32_t e : order)
                                    if (!layer_res || layer_res[(size_t) e] < 0)
                                        layer_pin[(size_t) e] = m.src->pinned(l, e) ? 1 : 0;
                            }
                            detail::mmq_resident_sort_rows(ids_h, T * K, (int32_t) K, m.cnt, m.off, order, slot_h, src_h,
                                                           detail::mmq_resident_sort_span(order.size(), MMQ_GROUP, sort_full),
                                                           tier_sort ? layer_res : nullptr,
                                                           layer_pin.empty() ? nullptr : layer_pin.data());
                        } else if (!stream_all && on_peer.empty() && m.cache != nullptr && layer_res != nullptr &&
                                   m.src != nullptr && !order.empty()) {
                            // Wave 3C (0-ULP bit-exact): on spilled staged chunks (< stream_all_min), partition `order`
                            // by readiness tier (Tier 0 VRAM resident -> Tier 1 pinned host RAM -> Tier 2 unpinned/file),
                            // preserving ascending expert ID order within each tier. All VRAM-resident experts execute
                            // immediately while `m.copy` double-buffers Tier 1/2 experts in parallel (zero copy stall).
                            bool has_res = false, has_miss = false;
                            for (int32_t e : order) {
                                if (layer_res[(size_t) e] >= 0) has_res = true;
                                else has_miss = true;
                                if (has_res && has_miss) break;
                            }
                            if (has_res && has_miss) {
                                std::vector<char> layer_pin((size_t) m.g->n_expert, 0);
                                for (int32_t e : order)
                                    if (layer_res[(size_t) e] < 0)
                                        layer_pin[(size_t) e] = m.src->pinned(l, e) ? 1 : 0;
                                std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
                                    const int ta = detail::mmq_expert_tier(a, layer_res, layer_pin.data());
                                    const int tb = detail::mmq_expert_tier(b, layer_res, layer_pin.data());
                                    return ta != tb ? ta < tb : a < b;
                                });
                                for (size_t e = 0; e + 1 < m.off.size(); ++e)
                                    if (m.cnt[e] == 0) m.off[e] = 0;
                                int32_t cursor = 0;
                                for (int32_t e : order) {
                                    m.off[(size_t) e] = cursor;
                                    cursor += m.cnt[(size_t) e];
                                }
                                if (!m.off.empty() && (int64_t) cursor == T * K) m.off.back() = cursor;
                                std::vector<int32_t> fill(m.off.begin(), m.off.end() - 1);
                                for (int64_t i = 0; i < T * K; ++i) {
                                    const int32_t e = ids_h[(size_t) i];
                                    const int32_t p = fill[(size_t) e]++;
                                    slot_h[(size_t) i] = p;
                                    src_h[(size_t) p] = (int32_t) (i / K);
                                }
                            }
                        }
                        if (grp_mapped) {
                            copy_i32(m.slot_dev, m.grp_dev + m.grp_tk, T * K, m.cs);
                            copy_i32(m.src_dev, m.grp_dev + 2 * m.grp_tk, T * K, m.cs);
                        } else {
                            if (m.up_ring.h2d(m.slot_dev, m.slot_host.data(), (size_t) T * K * 4, m.cs) != strata::rt::Ok ||   // #1996
                                m.up_ring.h2d(m.src_dev, m.src_host.data(), (size_t) T * K * 4, m.cs) != strata::rt::Ok) {
                                err = "prefill: the routing tables' upload failed";
                                return false;
                            }
                        }
                        // Diagnostics: STRATA_DUMP_MOE_INPUT=path, STRATA_DUMP_MOE_LAYER=l - the first chunk's MoE input
                        // of layer l ({T, N, K} int64, T x N floats, T x K expert ids) for testing products on real rows
                        static const char* dump_moe = std::getenv("STRATA_DUMP_MOE_INPUT");
                        static bool dumped_moe = false;
                        // STRATA_DUMP_MOE_LAYER=all (research): every layer of the process's first chunk, layer l into <path>.L<l> (the layers come in order; the second chunk and later
                        // requests are not dumped)
                        static const bool dump_all = [] { const char* e = std::getenv("STRATA_DUMP_MOE_LAYER"); return e != nullptr && std::strcmp(e, "all") == 0; }();
                        static int dump_next = 0;
                        const bool dump_this = dump_moe != nullptr && (dump_all ? l == dump_next
                                                                               : (!dumped_moe && l == std::atoi(std::getenv("STRATA_DUMP_MOE_LAYER") ? std::getenv("STRATA_DUMP_MOE_LAYER") : "0")));
                        if (dump_this) {
                            dumped_moe = true;
                            if (dump_all) ++dump_next;
                            std::vector<float> x((size_t) (T * N));
                            strata::rt::memcpy_async(x.data(), m.mixed, x.size() * sizeof(float), strata::rt::CopyDeviceToHost, m.cs);
                            strata::rt::stream_sync(m.cs);
                            const std::string dump_path = dump_all ? std::string(dump_moe) + ".L" + std::to_string(l) : std::string(dump_moe);
                            if (std::FILE* f = std::fopen(dump_path.c_str(), "wb")) {
                                const int64_t hdr[3] = {(int64_t) T, (int64_t) N, (int64_t) K};
                                std::fwrite(hdr, sizeof hdr, 1, f);
                                std::fwrite(x.data(), sizeof(float), x.size(), f);
                                std::fwrite(ids_h, sizeof(int32_t), (size_t) (T * K), f);
                                std::fclose(f);
                            }
                        }
                        n_order = order.size();
                        // set_cpu_pool: the CPU's experts on a thread while this one streams and runs the GPU's; their
                        // unweighted rows land in Dm's row order, so the combine weights them as any other row
                        if (rows_cpu > 0) {
                            const size_t want = (size_t) rows_cpu * N;
                            if (m.cpu_rows_n < want) {
                                cpu_cold = true;
                                if (m.cpu_rows) strata::rt::free_host(m.cpu_rows);
                                m.cpu_rows = nullptr;
                                m.cpu_rows_n = 0;
                                const size_t cap_rows = (size_t) rows_cpu * 2;   // headroom: few reallocations
                                if (strata::rt::host_alloc((void**) &m.cpu_rows, cap_rows * N * sizeof(float), strata::rt::HostAllocDefault) != strata::rt::Ok) {
                                    err = "prefill: cannot allocate the CPU experts' rows";
                                    return false;
                                }
                                m.cpu_rows_n = cap_rows * N;
                            }
                            // this fork (NVFP4): row_sd 1 for the CPU's rows, which carry s_down already - sized on its
                            // own, as the rows buffer is now taken once at its largest above (0.1.42)
                            if (m.cpu_ones_n < (size_t) rows_cpu) {
                                if (m.cpu_ones) strata::rt::free_host(m.cpu_ones);
                                m.cpu_ones = nullptr;
                                m.cpu_ones_n = 0;
                                const size_t n1 = std::max<size_t>((size_t) rows_cpu * 2, m.cpu_rows_n / N);
                                if (strata::rt::host_alloc((void**) &m.cpu_ones, n1 * sizeof(float), strata::rt::HostAllocDefault) != strata::rt::Ok) {
                                    err = "prefill: cannot allocate the CPU experts' row scales";
                                    return false;
                                }
                                std::fill(m.cpu_ones, m.cpu_ones + n1, 1.0f);
                                m.cpu_ones_n = n1;
                            }
                            const int64_t r0c = cpu_at;
                            const strata::kernels::cpu::NativeFmt& cf = lay.fmt[(size_t) l];
                            if (cpu_share_env() < 0.0) {
                                if (m.cpu_ev[0] == nullptr) { strata::rt::event_create(&m.cpu_ev[0]); strata::rt::event_create(&m.cpu_ev[1]); }
                                strata::rt::event_record(m.cpu_ev[0], m.cs);
                            }
                            cpu_fut = std::async(std::launch::async, [&m, &on_cpu, &cpu_blob, &cf, &cpu_ms, src_h, l, T, r0c, rows_cpu, cpu_x_async, this]() -> bool {
                                const auto t0 = std::chrono::steady_clock::now();
                                constexpr size_t AB = strata::kernels::cpu::kNativeActBytes;
                                // a Q2_0 layer (gate/up on the pool's Q2_0 kernels): ActQ activations, as decode's
                                const bool q2 = strata::kernels::cpu::q2_native_kernels(cf.gu_type);
                                static const bool no_i8_cpu = [] {
                                    const char* e = std::getenv("STRATA_RDNA23_NO_I8_CPU");
                                    return e != nullptr && e[0] == '1';
                                }();
                                bool use_i8_cpu = false;
#if defined(__x86_64__) || defined(_M_X64)
                                use_i8_cpu = strata::core::rdna23_cpu_active() && !no_i8_cpu && !q2 &&
                                             cf.tail_off == 0 && !cf.had_gu && !cf.had_d &&
                                             strata::kernels::cpu::i8_cpu_avx512_supported(cf.gu_type, cf.d_type);
#endif
                                const size_t act_stride = use_i8_cpu ? std::max(AB, (size_t) (N / 32) * 36) : AB;
                                if (q2 && m.cpu_actq.size() < (size_t) T) m.cpu_actq.resize((size_t) T);
                                if (!q2 && m.cpu_nact.size() < (size_t) T * act_stride) m.cpu_nact.resize((size_t) T * act_stride);
                                std::vector<char> need((size_t) T, 0);
                                std::vector<int32_t> need_toks;
                                need_toks.reserve((size_t) T);
                                for (int32_t e = 0; e < m.g->n_expert; ++e)   // the tokens the CPU's experts read
                                    if (on_cpu[(size_t) e])
                                        for (int32_t r = 0; r < m.cnt[(size_t) e]; ++r) {
                                            const int32_t tok = src_h[(size_t) m.off[(size_t) e] + (size_t) r];
                                            if (!need[(size_t) tok]) { need[(size_t) tok] = 1; need_toks.push_back(tok); }
                                        }
                                if (cpu_x_async) {
                                    if (m.device >= 0) strata::rt::set_device(m.device);
                                    strata::rt::event_sync(m.cpu_x_done);
                                }
                                const int n_need = (int) need_toks.size();
                                if (n_need >= 64 && cpu_pool_->workers() > 1) {
                                    constexpr int kTokChunk = 32;
                                    const int n_tasks = (n_need + kTokChunk - 1) / kTokChunk;
                                    struct QuantCtx {
                                        const int32_t* toks;
                                        int n_need;
                                        bool q2;
                                        bool use_i8_cpu;
                                        size_t act_stride;
                                        const strata::kernels::cpu::NativeFmt* cf;
                                        const float* cpu_x;
                                        strata::kernels::cpu::ActQ* actq;
                                        uint8_t* nact;
                                    } qctx{need_toks.data(), n_need, q2, use_i8_cpu, act_stride, &cf, m.cpu_x,
                                           q2 ? m.cpu_actq.data() : nullptr,
                                           q2 ? nullptr : m.cpu_nact.data()};
                                    cpu_pool_->run_range(n_tasks, [](void* vp, int tidx) {
                                        const auto* c = static_cast<const QuantCtx*>(vp);
                                        const int i0 = tidx * kTokChunk;
                                        const int i1 = std::min(c->n_need, i0 + kTokChunk);
                                        for (int i = i0; i < i1; ++i) {
                                            const int64_t t = c->toks[i];
                                            if (c->q2)
                                                strata::kernels::cpu::act_quant_any(c->cpu_x + (size_t) t * N, (int) N, c->actq[(size_t) t]);
                                            else if (c->use_i8_cpu) {
#if defined(__x86_64__) || defined(_M_X64)
                                                strata::kernels::cpu::i8_cpu_avx512_quantize(
                                                    c->cpu_x + (size_t) t * N, c->nact + (size_t) t * c->act_stride, (int) N);
#endif
                                            } else
                                                strata::kernels::cpu::native_quant_act(*c->cf, c->cpu_x + (size_t) t * N,
                                                                                       c->nact + (size_t) t * c->act_stride);
                                        }
                                    }, &qctx);
                                } else {
                                    for (int i = 0; i < n_need; ++i) {
                                        const int64_t t = need_toks[i];
                                        if (q2)
                                            strata::kernels::cpu::act_quant_any(m.cpu_x + (size_t) t * N, (int) N, m.cpu_actq[(size_t) t]);
                                        else if (use_i8_cpu) {
#if defined(__x86_64__) || defined(_M_X64)
                                            strata::kernels::cpu::i8_cpu_avx512_quantize(
                                                m.cpu_x + (size_t) t * N, m.cpu_nact.data() + (size_t) t * act_stride, (int) N);
#endif
                                        } else
                                            strata::kernels::cpu::native_quant_act(cf, m.cpu_x + (size_t) t * N,
                                                                                   m.cpu_nact.data() + (size_t) t * act_stride);
                                    }
                                }
                                m.cpu_jobs.clear();
                                if (use_i8_cpu && strata::core::rdna23_active()) {
#if defined(__x86_64__) || defined(_M_X64)
                                    constexpr int kWideChunk = 96;
                                    struct WideJob {
                                        const uint8_t* blob;
                                        int offset;
                                        int nt;
                                    };
                                    std::vector<WideJob> wide_jobs;
                                    std::vector<const uint8_t*> wide_act_ptrs;
                                    std::vector<float*> wide_out_ptrs;
                                    wide_act_ptrs.reserve((size_t) rows_cpu);
                                    wide_out_ptrs.reserve((size_t) rows_cpu);
                                    for (int32_t e = 0; e < m.g->n_expert; ++e) {
                                        if (!on_cpu[(size_t) e]) continue;
                                        const int cnt_e = m.cnt[(size_t) e];
                                        for (int r0j = 0; r0j < cnt_e; r0j += kWideChunk) {
                                            WideJob wj;
                                            wj.blob = cpu_blob[(size_t) e];
                                            wj.offset = (int) wide_act_ptrs.size();
                                            wj.nt = std::min<int>(kWideChunk, cnt_e - r0j);
                                            for (int r = 0; r < wj.nt; ++r) {
                                                const int64_t p = (int64_t) m.off[(size_t) e] + r0j + r;
                                                wide_act_ptrs.push_back(m.cpu_nact.data() + (size_t) src_h[(size_t) p] * act_stride);
                                                wide_out_ptrs.push_back(m.cpu_rows + (size_t) (p - r0c) * N);
                                            }
                                            wide_jobs.push_back(wj);
                                        }
                                    }
                                    struct I8WideCtx {
                                        const WideJob* jobs;
                                        const uint8_t* const* act_base;
                                        float* const* out_base;
                                        const strata::kernels::cpu::NativeFmt* cf;
                                    } wctx{wide_jobs.data(), wide_act_ptrs.data(), wide_out_ptrs.data(), &cf};
                                    cpu_pool_->run_range((int) wide_jobs.size(), [](void* vp, int idx) {
                                        const auto* c = static_cast<const I8WideCtx*>(vp);
                                        const auto& wj = c->jobs[idx];
                                        strata::kernels::cpu::i8_cpu_avx512_expert_wide(
                                            c->cf->gu_type, c->cf->d_type, (int) c->cf->n_embd, (int) c->cf->n_ff,
                                            wj.blob, c->cf->gu_row, c->cf->up_off, c->cf->down_off, c->cf->d_row,
                                            c->act_base + wj.offset, wj.nt, c->out_base + wj.offset);
                                    }, &wctx);
#endif
                                } else {
                                    for (int32_t e = 0; e < m.g->n_expert; ++e) {
                                        if (!on_cpu[(size_t) e]) continue;
                                        // an expert of more than MAXT tokens (STRATA_PREFILL_CPU_SHARE_NT): jobs of MAXT tokens that share its blob; each token's row is the same bits whatever its job
                                        for (int r0j = 0; r0j < m.cnt[(size_t) e]; r0j += strata::kernels::cpu::MAXT) {
                                            strata::kernels::cpu::ExpertJobMulti j;
                                            j.blob = cpu_blob[(size_t) e];
                                            j.nt = std::min<int>(strata::kernels::cpu::MAXT, m.cnt[(size_t) e] - r0j);
                                            for (int r = 0; r < j.nt; ++r) {
                                                const int64_t p = (int64_t) m.off[(size_t) e] + r0j + r;
                                                if (q2) j.act[r] = &m.cpu_actq[(size_t) src_h[(size_t) p]];
                                                else j.nact[r] = m.cpu_nact.data() + (size_t) src_h[(size_t) p] * act_stride;
                                                j.out[r] = m.cpu_rows + (size_t) (p - r0c) * N;
                                            }
                                            m.cpu_jobs.push_back(j);
                                        }
                                    }
                                    if (use_i8_cpu) {
#if defined(__x86_64__) || defined(_M_X64)
                                        struct I8CpuCtx {
                                            const strata::kernels::cpu::ExpertJobMulti* jobs;
                                            const strata::kernels::cpu::NativeFmt* cf;
                                        } ictx{m.cpu_jobs.data(), &cf};
                                        cpu_pool_->run_range((int) m.cpu_jobs.size(), [](void* vp, int idx) {
                                            const auto* c = static_cast<const I8CpuCtx*>(vp);
                                            const auto& j = c->jobs[idx];
                                            strata::kernels::cpu::i8_cpu_avx512_expert(
                                                c->cf->gu_type, c->cf->d_type, (int) c->cf->n_embd, (int) c->cf->n_ff,
                                                j.blob, c->cf->gu_row, c->cf->up_off, c->cf->down_off, c->cf->d_row,
                                                j.nact, j.nt, j.out);
                                        }, &ictx);
#endif
                                    } else {
                                        cpu_pool_->run_split_multi_native(cf, m.cpu_jobs.data(), (int) m.cpu_jobs.size());
                                    }
                                }
                                cpu_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                                return true;
                            });
                        }
                        // pf_wmma: this layer's groups on the FP16 tensor-core tiles (single GPU or P2P peer with compact buffers, native pack, supported down format)
                        const bool wmma_l = use_mmq && pf_wmma() && !fused_l &&
                                            (on_peer.empty() || (m.pp && m.pp->p2p && m.pp->compact && !had_gu && !had_d)) &&
                                            lay.native && wmma_down_type(mmq_dt, kFF) && !lay.fmt[(size_t) l].tail_off &&
                                            strata::kernels::iq_row_bytes(mmq_gt, N) > 0;
                        if (use_mmq && mmq_plan().wmma_only[(size_t) l] && !wmma_l) {
                            err = "prefill: an IQ1_M layer in the MMQ grouping needs the WMMA tiles, which this chunk cannot take";
                            return false;
                        }
                        const size_t mmq_gub = use_mmq ? mmq::matrix_bytes(mmq_gt, kFF2, N) : 0;
                        const size_t mmq_db = use_mmq ? mmq::matrix_bytes(mmq_dt, N, kFF) : 0;
                        bool ws_layer = false;   // STRATA_MMQ_WS: this layer's products weight-stationary (below)
                        ws::Layer wl;
                        pt.mark(kPfGather, cs);
                        // P4-SMALL: a staged chunk's (below stream_all_min()) MMQ groups of a native layer the fused kernels cover on this device
                        // run as the gathered-group entry (fused::group_bounds + experts_native on each expert where it is: its cache slot or its
                        // staging slot), in place of MMQ's per-row quantize, gather, gate/up, SwiGLU, quantize and down.  The activations go to int8
                        // ONCE PER TOKEN (quantize_act_native into Xq, where MMQ wrote a q8_1 copy for each of a token's K rows); the rows' tokens are
                        // src_dev, the groups' relative bounds MMQ's own, H into H, the down rows into Dm at the group's rows (the combine is MMQ's).
                        // The staging is the resident groups' (STAGE_GRP slots held until the group's launch).  Not (in a build with MMQ) with a layer the CPU share took experts of (share_own_rule.hpp), nor with a peer,
                        // STRATA_MMQ_DIRECT / _WS, the WMMA tiles, STRATA_PF_GROUP_SCRATCH, NVFP4 tails, Hadamard-folded or nibble layers.
                        const bool fz_staged = !stream_all && strata::prefill::staged_entry_layer(use_mmq, fused_only, staged_fo_on()) && lay.native && !fused_l && !wmma_l && !had_gu && !had_d && share_keeps_own_kernels(rows_cpu) &&
                                               on_peer.empty() && !m.pp && m.group_cap == 0 && (!lay.fmt[(size_t) l].tail_off || fused::native_supported(mmq_gt, mmq_dt)) && ws::mode() == 0 &&   // (an NVFP4 tail: only where the fused kernels take the pair - they apply s_gate / s_up / s_down inside, so the entry needs no row_sd)
                                               !(m.cache && mmq_plan().direct[(size_t) l]) && staged_group_gather() && staged_group_entry_on() &&
                                               MMQ_GROUP <= mmq::kGatherGroupMax && MMQ_GROUP <= fused::kMaxBatch &&
                                               (fused::native_supported(mmq_gt, mmq_dt) || fp8_supported);
                        // OWN-I8 (STRATA_EXPERT_I8=1 on any card; unset: the default of the HIP cards gfx1030 / 1031 / 1032, i8_expert_rule.hpp; =0 off): the MMQ groups of a native layer on our own
                        // int8 dot-product kernels (native_expert_i8, src/kernels/cuda/i8_expert.cuh), where MMQ's gather, per-row quantize,
                        // gate/up, SwiGLU, quantize and down run.  The group's experts are read where they are (the cache slot or the ring slot:
                        // the gather's wait and slot release are kept, the copy is not made); the layer's tokens go to q8_1 ONCE per token (fr_xq,
                        // the few-row path's rows) in place of MMQ's per-row copy; SwiGLU and the q8_1 of H are inside the gate/up launch, down
                        // writes the rows of Dm the combine reads.  Not with a layer the fused kernels take (they are the faster path on the
                        // cards that have them), (in a build with MMQ) a layer the CPU share took experts of, a peer, STRATA_MMQ_DIRECT / _WS, the WMMA tiles, STRATA_PF_GROUP_SCRATCH, NVFP4
                        // tails, Hadamard-folded or nibble layers; and only for groups of 256 entries or more (native_expert_i8_prompt).
                        static const bool i8_group_env = [] {   // the group walk's own switch: the I8 launches ride on it
                            const char* v = std::getenv("STRATA_PREFILL_GROUP_GATHER");
                            return v == nullptr || std::atoi(v) != 0;
                        }();
                        strata::kernels::NativeExpertLayout i8_L{};
                        bool i8_l = false;
                        bool i8_few = false;   // the few-rows route: the layer's groups run on native_expert_grouped, the activations as quantize_q8_1_rows makes them
                        // (a build without MMQ has no use_mmq layer: the layers the fused kernels do not take come here too, as long as the buffers below exist)
                        const bool i8_peer_ok = on_peer.empty()
                                                    ? (!m.pp || (m.pp->compact && m.pp->fr_xq != nullptr && m.pp->i8_rec != nullptr))
                                                    : (m.pp && m.pp->compact && m.pp->fr_xq != nullptr && m.pp->i8_rec != nullptr);
                        if (lay.native && strata::kernels::i8_order_allows(fused_l, fz_staged) && !wmma_l && !had_gu && !had_d && share_keeps_own_kernels(rows_cpu) && i8_peer_ok &&
                            m.group_cap == 0 && (!m.fused_bufs || !stream_all) && !lay.fmt[(size_t) l].tail_off && ws::mode() == 0 &&
                            !(m.cache && mmq_plan().direct[(size_t) l]) && i8_group_env && (!order.empty() || !order_peer.empty()) &&
                            (!order_peer.empty() || !strata::kernels::native_expert_i8_floor_gated() || strata::kernels::i8_chunk_default_allows(-1, true, true, (int64_t) T, stream_all_min())) &&   // the P100 class rule: from the stream floor up the unset default is the FP16 path (i8_expert_rule.hpp); keep peer rows runnable (#9453)
                            m.GU != nullptr && m.Dm != nullptr && m.src_dev != nullptr && m.ids_identity != nullptr &&
                            true) {
                            const auto& f = lay.fmt[(size_t) l];
                            i8_L = strata::kernels::native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff);
                            const int64_t i8_experts = (int64_t) order.size() + (int64_t) order_peer.size();
                            const int64_t i8_rows = rows_local + rows_peer;
                            const int64_t i8_groups = (i8_experts + MMQ_GROUP - 1) / MMQ_GROUP;
                            const bool i8_same = i8_L.up_off == f.up_off && i8_L.down_off == f.down_off && i8_L.bytes == f.bytes && f.n_embd == N && f.n_ff == kFF;
                            // The few-rows route (i8_expert_rule.hpp): with it, the size floor of the int8 kernel (256 entries a group) gives way to the crossing; a layer
                            // under it (average rows per expert, over the experts that have rows) runs on the grouped kernels in the same groups, from it up on the int8
                            // kernel.  A pair the grouped kernels do not have, or a group whose scratch would not fit the layer's GU rows, keeps the floor.
                            const int i8_fr = i8_same ? strata::kernels::native_expert_i8_few_rows_limit() : 0;
                            i8_l = i8_same && strata::kernels::native_expert_i8_prompt(i8_L, i8_fr > 0 ? strata::kernels::kI8MinGroupEntries : i8_rows / i8_groups);
                            if (i8_l && i8_fr > 0 && strata::kernels::i8_fewrows_takes(i8_fr, i8_rows, i8_experts)) {
                                int64_t max_rows = 0;   // the most rows one group of the walk launches with
                                for (size_t j = 0; j < order.size(); j += (size_t) MMQ_GROUP) {
                                    const size_t je = std::min(order.size(), j + (size_t) MMQ_GROUP) - 1;
                                    max_rows = std::max<int64_t>(max_rows, (int64_t) m.off[(size_t) order[je]] + m.cnt[(size_t) order[je]] - m.off[(size_t) order[j]]);
                                }
                                int64_t peer_max_rows = 0;
                                for (size_t j = 0; j < order_peer.size(); j += (size_t) MMQ_GROUP) {
                                    const size_t je = std::min(order_peer.size(), j + (size_t) MMQ_GROUP) - 1;
                                    peer_max_rows = std::max<int64_t>(peer_max_rows, (int64_t) m.off[(size_t) order_peer[je]] + m.cnt[(size_t) order_peer[je]] - m.off[(size_t) order_peer[j]]);
                                }
                                const bool peer_fit = order_peer.empty() ||
                                                      (m.pp && strata::kernels::native_expert_scratch_bytes(peer_max_rows, kFF) <= (size_t) m.pp->G * (size_t) kFF2 * sizeof(float));
                                if (strata::kernels::native_expert_supported(f.gu_type, f.d_type, f.n_embd, f.n_ff) &&
                                    (order.empty() || strata::kernels::native_expert_scratch_bytes(max_rows, kFF) <= (size_t) rows_local * (size_t) kFF2 * sizeof(float)) &&
                                    peer_fit)
                                    i8_few = true;
                                else
                                    i8_l = strata::kernels::native_expert_i8_prompt(i8_L, i8_rows / i8_groups);
                            }
                            // The peer's rows: the expert split gave the peer card its share because peer_layer_i8_ok said this layer runs on the int8
                            // kernels, a check that leaves out the size floor.  On a short chunk (a small picture's 32-token read, a long prompt's last
                            // few tokens) whose experts the few-rows route cannot take, the floor turns the int8 route off here while the peer still holds
                            // rows that no other route computes, and the combine would add rows of Dm that nobody wrote.  The floor is a speed rule, not a
                            // limit of the kernel, so with peer rows and no MMQ it gives way.
                            if (!i8_l && !i8_few && i8_same && !order_peer.empty() && !use_mmq)
                                i8_l = strata::kernels::native_expert_i8_prompt(i8_L, strata::kernels::kI8MinGroupEntries);
                            if (i8_count_on() && i8_groups > 0) {
                                I8Count& c = i8_count();
                                c.min_avg = std::min<int64_t>(c.min_avg, i8_rows / i8_groups);
                                if (i8_l) c.groups_i8 += i8_groups;
                            }
                        }
                        if (i8_count_on()) {   // every layer that reaches here: its routed entries and where they ran
                            I8Count& c = i8_count();
                            ++c.layers;
                            c.ent += rows_local;
                            if (i8_l) { ++c.layers_i8; c.ent_i8 += rows_local; }
                            if (i8_few) { ++c.layers_few; c.ent_few += rows_local; }   // (the few-rows route's layers are counted in the int8 ones too)
                        }
                        // the routed experts' input: `mixed`, or (APR) its rotated copy, which the peer / the layer
                        // split's helper also take (one rotation for both cards; `mixed` itself feeds the shared expert)
                        const float* xsrc = m.mixed;
                        constexpr int kTypeNvfp4Staged = (int) strata::quant::Type::NVFP4;
                        const bool fz_fp4 = fz_staged && mmq_gt == kTypeNvfp4Staged && mmq_dt == kTypeNvfp4Staged && fp4_tc::wanted();
                        const bool fz_fp8 = !fz_fp4 && fz_staged && fp8_supported;
                        if (fz_staged) {
                            fz_staged_l = true;
                            if (!use_mmq) {   // a fused-only layer (the class default, or STRATA_PF_STAGED_FO=1): said once
                            }
                            if (fz_fp4) fp4_tc::quantize_act(m.mixed, T, N, m.Xq, m.cs);
                            else if (fz_fp8) fp8_mxf_tc::quantize_act(m.mixed, T, N, m.Xq, m.cs);
                            else fused::quantize_act_native(m.mixed, T, N, m.Xq, m.cs);
                        }
                        if (i8_l) {   // the layer's T tokens as q8_1 rows, once (the grouped kernels' activations)
                            if (static bool said = false; !said) {
                                said = true;
                                if (strata::kernels::native_expert_i8_by_default()) {
                                } else
                                    std::fprintf(stderr, "strata: prompt experts on our own int8 dot-product kernels (STRATA_EXPERT_I8=1)\n");
                            }
                            if (m.fr_xq == nullptr || m.fr_xq_rows < T) {
                                if (m.fr_xq) strata::rt::free(m.fr_xq);
                                m.fr_xq = nullptr;
                                m.fr_xq_rows = 0;
                                if (strata::rt::malloc(&m.fr_xq, (size_t) T * (size_t) (N / 32) * 36) != strata::rt::Ok) {
                                    m.fr_xq = nullptr;
                                    err = "prefill: int8 experts: no memory for the activations";
                                    return false;
                                }
                                m.fr_xq_rows = T;
                            }
                            if (m.i8_rec == nullptr && strata::rt::malloc((void**) &m.i8_rec, strata::prefill::i8grp::kRecBytes) != strata::rt::Ok) {
                                m.i8_rec = nullptr;
                                err = "prefill: int8 experts: no memory for the group record";
                                return false;
                            }
                            if (i8_few)   // the few-rows route: the grouped kernels read q8_1 with FP16 scales (the same 36 bytes a block)
                                strata::kernels::quantize_q8_1_rows(m.mixed, T, N, m.fr_xq, m.cs);
                            else
                                strata::kernels::native_expert_i8_quantize(m.mixed, T, N, m.fr_xq, m.cs);   // the kernels' own image (FP32 scales), 36 bytes per block as q8_1
                        }
                        if (use_mmq || fz_staged) {   // (fz_staged without use_mmq: a fused-only layer with the entry on (staged_fo_on(), staged_fo_rule.hpp); the block builds the group bounds)
                            // step 2b: the layer's activations as q8_1 rows in expert order, straight from `mixed` (APR:
                            // from its rotated copy `Xr`): each token quantized once and written to its K rows
                            // (slot_dev, the inverse of src_dev).
                            // NVFP4 w4a4 activations carry a per-row scale (Xscale): that mode keeps the gather.
                            if (wmma_l) {   // FP16 rows (pf_wmma); APR: Hadamard-folded gate/up take H, rotated in fp16 storage as the FP16 path does
                                gather_rows16(m.mixed_h, m.src_dev, m.Xs, T * K, N, m.cs);
                                if (had_gu) strata::kernels::hadamard_rows_f16(m.Xs, T * K, N, had_block, had_sx, m.cs);
                            } else {
                                if (had_gu) {
                                    strata::kernels::hadamard_rows(m.mixed, m.Xr, T, N, had_block, had_sx, m.cs);
                                    xsrc = m.Xr;
                                }
                                if (fz_staged) {
                                    // (P4-SMALL: Xq already holds the per-token int8 rows, above)
                                } else if (i8_l) {
                                    // (OWN-I8: the tokens' q8_1 rows are in fr_xq, above; MMQ's per-row copy is not made)
                                } else if (mmq::fp4_activations(mmq_gt))
                                    mmq::quantize(xsrc, m.src_dev, m.Xq, mmq_gt, N, N, T * K, m.cs, m.Xscale);
                                else
                                    mmq::quantize_scatter(xsrc, m.slot_dev, m.src_dev, m.Xq, mmq_gt, N, N, T, (int) K, m.cs);
                            }
                            // each group's rows: absolute bounds (gate/up reads the layer's rows), relative ones (down
                            // reads the group's own quantized H)
                            const size_t n = order.size(), ng = (n + MMQ_GROUP - 1) / MMQ_GROUP;
                            m.bounds_host.resize(n + 1 + ng * (MMQ_GROUP + 1));
                            for (size_t j = 0; j < n; ++j) m.bounds_host[j] = m.off[(size_t) order[j]];
                            m.bounds_host[n] = (int32_t) rows_local;
                            for (size_t g = 0; g < ng; ++g)
                                for (size_t i = 0; i <= MMQ_GROUP; ++i)
                                    m.bounds_host[n + 1 + g * (MMQ_GROUP + 1) + i] =
                                        m.bounds_host[std::min(n, g * MMQ_GROUP + i)] - m.bounds_host[g * MMQ_GROUP];
                            // STRATA_PF_GROUP_SCRATCH: a group whose rows pass the scratch's cap runs as sub-ranges of
                            // its experts, each with its own relative bounds (appended); every expert fits alone
                            m.sub_first.assign(ng, -1);
                            m.sub.clear();
                            if (m.group_cap > 0) {
                                for (size_t g = 0; g < ng; ++g) {
                                    const size_t j0 = g * MMQ_GROUP, j1 = std::min(n, j0 + MMQ_GROUP);
                                    if (m.bounds_host[j1] - m.bounds_host[j0] <= m.group_cap) continue;
                                    m.sub_first[g] = (int32_t) m.sub.size();
                                    for (size_t a = j0; a < j1;) {
                                        size_t b = a + 1;
                                        while (b < j1 && m.bounds_host[b + 1] - m.bounds_host[a] <= m.group_cap) ++b;
                                        const int32_t rel = (int32_t) m.bounds_host.size();
                                        for (size_t i = a; i <= b; ++i) m.bounds_host.push_back(m.bounds_host[i] - m.bounds_host[a]);
                                        m.sub.push_back({(int32_t) a, (int32_t) b, rel});
                                        a = b;
                                    }
                                }
                                if (m.bounds_host.size() > bounds_ints(m.g->n_expert)) {
                                    err = "prefill: STRATA_PF_GROUP_SCRATCH's bounds table overflowed";
                                    return false;
                                }
                            }
                            if (grp_mapped) {
                                int32_t* bh = m.grp_host + 3 * m.grp_tk;
                                std::memcpy(bh, m.bounds_host.data(), m.bounds_host.size() * 4);
                                copy_i32(m.bounds_dev, m.grp_dev + 3 * m.grp_tk, (int64_t) m.bounds_host.size(), m.cs);
                            } else {
                                if (m.up_ring.h2d(m.bounds_dev, m.bounds_host.data(), m.bounds_host.size() * 4, m.cs) != strata::rt::Ok) {   // #1996
                                    err = "prefill: the group bounds' upload failed";
                                    return false;
                                }
                            }
                            // STRATA_MMQ_WS=1 (moe_ws.hpp, GP100): a layer whose routed experts are ALL resident, on this
                            // GPU alone (no peer, CPU or streamed share), runs gate/up and down as one weight-stationary
                            // launch each, with ONE swiglu_quant over all its rows in between, instead of a gate/up,
                            // swiglu and down MMQ launch per 16-expert group - the same GU, H and Dm bits.  The experts
                            // are read where they lie in the expert cache (offsets from its base).  Only where both
                            // products beat the per-group MMQ at this layer's rows per expert, H can be q8_1 in one pass
                            // (no Hadamard, NVFP4 or FP4 rows; not STRATA_DBG_NAN, which reads H in floats), and not the
                            // fused layout (its Hq holds stream_all_min() - 1 tokens' rows).
                            static const bool ws_dbg = std::getenv("STRATA_DBG_NAN") != nullptr;
                            const double ws_u = n > 0 ? (double) rows_local / (double) n : 0.0;
                            if (ws::mode() != 0 && m.xoff_dev != nullptr && m.ws_chunks != nullptr && n > 0 && !ws_dbg &&
                                lay.native && m.cache != nullptr && m.host_res != nullptr && !wmma_l &&
                                !mmq_plan().direct[(size_t) l] && lay.fmt[(size_t) l].up_off == mmq_gub / 2 &&
                                order_peer.empty() && rows_cpu == 0 && rows_local == T * K && !m.fused_bufs && m.group_cap == 0 &&
                                (!stream_all || seq_start[sidx] == seq_start[sidx + 1]) && !had_gu && !had_d &&
                                !lay.fmt[(size_t) l].tail_off && !mmq::fp4_activations(mmq_gt) &&
                                !mmq::fp4_activations(mmq_dt) && mmq::swiglu_quant_ok(mmq_dt) &&
                                ws::supported(mmq_gt, mmq_dt) && ws::faster(mmq_gt, ws_u) && ws::faster(mmq_dt, ws_u)) {
                                const uint8_t* ip_base = m.cache->device_slot(0);
                                m.xoff_host.assign(n, -1);
                                bool all = true;   // every expert resident
                                uint64_t at = 0;   // their offsets' low bits
                                for (size_t j = 0; j < n && all; ++j) {
                                    const int32_t s = m.host_res[(size_t) l * m.g->n_expert + order[j]];
                                    if (s < 0) { all = false; break; }
                                    m.xoff_host[j] = (int64_t) (m.cache->device_slot(s) - ip_base);
                                    at |= (uint64_t) m.xoff_host[j];
                                }
                                ws_layer = all && ((uint64_t) (uintptr_t) ip_base | at | lay.fmt[(size_t) l].down_off) % ws::kAlign == 0;
                                if (ws_layer) {
                                    if (static bool said_ws = false; !said_ws) {
                                        said_ws = true;
                                        std::fprintf(stderr, "strata prefill: a resident layer's experts weight-stationary, one "
                                                             "launch per product (STRATA_MMQ_WS=1)\n");
                                    }
                                    // the offsets after the bounds in the mapped table, the chunks after them (16-byte
                                    // aligned); or the host copies through pinned slots
                                    const size_t xo = 3 * m.grp_tk + bounds_ints(m.g->n_expert);
                                    ws::Chunk* ch = nullptr;
                                    if (grp_mapped) {
                                        int32_t* xh = m.grp_host + xo;
                                        std::memcpy(xh, m.xoff_host.data(), n * sizeof(int64_t));
                                        copy_i32((int32_t*) m.xoff_dev, m.grp_dev + xo, (int64_t) (2 * n), m.cs);
                                        ch = (ws::Chunk*) (m.grp_host + (xo + 2 * m.g->n_expert + 3) / 4 * 4);
                                    } else {
                                        m.ws_chunks_host.resize(ws::max_chunks(T * K, m.g->n_expert));
                                        ch = m.ws_chunks_host.data();
                                    }
                                    wl.nchunks = (int64_t) ws::chunks(order.data(), n, m.cnt.data(), m.bounds_host.data(), ch);
                                    if (grp_mapped) {
                                        copy_i32((int32_t*) m.ws_chunks, m.grp_dev + ((int32_t*) ch - m.grp_host), 4 * wl.nchunks, m.cs);
                                    } else if (m.up_ring.h2d(m.xoff_dev, m.xoff_host.data(), n * sizeof(int64_t), m.cs) != strata::rt::Ok ||
                                               m.up_ring.h2d(m.ws_chunks, ch, (size_t) wl.nchunks * sizeof(ws::Chunk), m.cs) != strata::rt::Ok) {
                                        err = "prefill: the weight-stationary tables' upload failed";
                                        return false;
                                    }
                                    wl.gu_type = mmq_gt; wl.d_type = mmq_dt; wl.w = ip_base; wl.xoff = m.xoff_dev;
                                    wl.down_off = (int64_t) lay.fmt[(size_t) l].down_off; wl.chunks = m.ws_chunks;
                                    wl.rows = T * K; wl.n = (int) n; wl.xq = m.Xq; wl.gu = m.GU; wl.hq = m.Hq; wl.dm = m.Dm;
                                }
                            }
                        } else if (i8_l) {
                            // (the int8 kernels read the tokens' q8_1 rows through src_dev: no per-row copy at all)
                        } else {
                            gather_rows16(m.mixed_h, m.src_dev, m.Xs, T * K, N, m.cs);
                            // APR: Hadamard-folded gate/up take H (s * x); Xs is this layer's private gathered copy
                            // (rotated in fp16 storage, fp32 arithmetic: see the down projection's note below)
                            if (had_gu) strata::kernels::hadamard_rows_f16(m.Xs, T * K, N, had_block, had_sx, m.cs);
                        }
                        // multi-GPU: the peer's share, enqueued before the primary's own experts so both cards work at once
                        const bool peer_i8 = i8_l && !wmma_l && m.pp && m.pp->compact && m.pp->fr_xq != nullptr && m.pp->i8_rec != nullptr;
                        peer_now = (use_mmq || peer_i8) && !order_peer.empty();
                        if (!peer_now && !order_peer.empty()) {   // nothing computes the peer's rows: refuse the read rather than combine unwritten rows
                            err = "prefill: layer " + std::to_string((long long) l) + ": the peer holds " + std::to_string((long long) rows_peer) +
                                  " rows of " + std::to_string((long long) order_peer.size()) + " experts but neither MMQ nor the int8 kernels take this layer (T " +
                                  std::to_string((long long) T) + ")";
                            std::fprintf(stderr, "strata prefill: %s\n", err.c_str());
                            return false;
                        }
                        if (peer_now) {
                            PeerPrefill& P = *m.pp;
                            // #9993: when using mapped host staging (!P.p2p or P.sums), wait on host for the
                            // previous layer's peer work to finish reading P.host_{src,pair,bounds,adds} before
                            // overwriting them on the CPU, preventing cross-layer host/GPU races (Xid 31 in copy_i32).
                            if (P.out_pending && (!P.p2p || P.sums)) {
                                int pcur = 0;
                                strata::rt::get_device(&pcur);
                                strata::rt::set_device(P.dev);
                                strata::rt::event_sync(P.ev_done);
                                strata::rt::set_device(pcur);
                                P.out_pending = false;
                            }
                            // the host route's copies beside the compute stream: the primary's own experts start at once
                            // (mixed_h and w are rewritten only after this layer's combine, which waits for the peer)
                            strata::rt::Stream xs = m.cs;
                            if (P.x_stream != nullptr) {
                                strata::rt::event_record(P.ev_x, m.cs);
                                strata::rt::stream_wait_event(P.x_stream, P.ev_x, 0);
                                xs = P.x_stream;
                            }
                            void* xdst = P.cross_backend ? (P.f16 ? (void*) P.host_x16_p : (void*) P.host_x_p)
                                                         : (P.f16 ? (void*) P.host_x16 : (void*) P.host_x);
                            if (!P.p2p && P.f16) strata::rt::memcpy_async(xdst, m.mixed_h, (size_t) T * N * 2, strata::rt::CopyDeviceToHost, xs);
                            else if (!P.p2p) strata::rt::memcpy_async(xdst, m.mixed, (size_t) T * N * 4, strata::rt::CopyDeviceToHost, xs);
                            if (P.sums) {   // the routing weights, and each peer row's routed pair (t * K + k)
                                strata::rt::memcpy_async(P.cross_backend ? (void*) P.host_w_p : (void*) P.host_w, m.w,
                                                         (size_t) T * K * 4, strata::rt::CopyDeviceToHost, xs);
                                for (int64_t i = 0; i < T * K; ++i)
                                    if (const int32_t r = slot_h[(size_t) i]; r >= peer_at) P.host_pair[r - peer_at] = (int32_t) i;
                            }
                            strata::rt::event_record(P.ev_in, xs);
                            // 跨后端 event 不能互等：主设备先等拷贝落盘，再通过宿主把输入搬到 peer 可读的映射区。
                            if (P.cross_backend) {
                                strata::rt::stream_sync(xs);
                                if (!P.p2p) {
                                    if (P.f16) std::memcpy(P.host_x16, P.host_x16_p, (size_t) T * N * 2);
                                    else std::memcpy(P.host_x, P.host_x_p, (size_t) T * N * 4);
                                }
                                if (P.sums) std::memcpy(P.host_w, P.host_w_p, (size_t) T * K * 4);
                            }
                            int prevd = 0;
                            strata::rt::get_device(&prevd);
                            strata::rt::set_device(P.dev);
                            const strata::rt::Stream ps = P.s;
                            if (!P.cross_backend) strata::rt::stream_wait_event(ps, P.ev_in, 0);
                            if (P.out_pending) { strata::rt::stream_wait_event(ps, P.ev_done, 0); P.out_pending = false; }
                            pe.mark(kPeMoeIn, ps);
                            if (peer_i8) {
                                if (P.p2p) {
                                    strata::rt::memcpy_peer_async(P.fr_xq, P.dev, m.fr_xq, prevd, (size_t) T * (size_t) (N / 32) * 36, ps);
                                } else {
                                    if (P.f16) f16_to_f32_wide(P.mixed, P.host_x16, T * N, ps);
                                    else copy_f32_wide(P.mixed, P.host_x, T * N, ps);
                                    if (i8_few) strata::kernels::quantize_q8_1_rows(P.mixed, T, N, P.fr_xq, ps);
                                    else strata::kernels::native_expert_i8_quantize(P.mixed, T, N, P.fr_xq, ps);
                                }
                            } else if (P.p2p) strata::rt::memcpy_peer_async(P.mixed, P.dev, wmma_l ? (const void*) m.mixed_h : (const void*) m.mixed, prevd, (size_t) T * N * (wmma_l ? 2 : 4), ps);
                            else if (P.f16) f16_to_f32_wide(P.mixed, P.host_x16, T * N, ps);
                            else copy_f32_wide(P.mixed, P.host_x, T * N, ps);
                            P.back_at = peer_at;
                            P.back_rows = rows_peer;
                            if (P.p2p) {
                                // multi-GPU: the mapped table when on; src_host (a pageable vector) goes up from a pinned slot (#1996)
                                if ((grp_mapped ? strata::rt::memcpy_async(P.src, src_h + peer_at, (size_t) rows_peer * 4,
                                                                  strata::rt::CopyHostToDevice, ps)
                                                : P.up_ring.h2d(P.src, src_h + peer_at, (size_t) rows_peer * 4, ps)) !=
                                    strata::rt::Ok) {
                                    strata::rt::set_device(prevd);
                                    err = "prefill: the peer's routing table upload failed";
                                    return false;
                                }
                            } else {
                                std::memcpy(P.host_src, src_h + peer_at, (size_t) rows_peer * 4);
                                copy_i32(P.src, P.host_src, rows_peer, ps);
                            }
                            const size_t n = order_peer.size();
                            if (P.sums) {
                                copy_f32_wide(P.wk, P.host_w, T * K, ps);
                                copy_i32(P.pair, P.host_pair, rows_peer, ps);
                                strata::rt::memset_async(P.sum, 0, (size_t) T * N * 4, ps);
                            }
                            if (P.compact) {
                                // groups of up to MMQ_GROUP experts and at most G rows, each computed from its own rows
                                P.groups.clear();
                                {
                                    size_t g0 = 0;
                                    int64_t gr = 0;
                                    for (size_t j = 0; j < n; ++j) {
                                        const int64_t c = m.cnt[(size_t) order_peer[j]];
                                        if (j > g0 && (j - g0 == (size_t) MMQ_GROUP || gr + c > P.G)) { P.groups.push_back({g0, j}); g0 = j; gr = 0; }
                                        gr += c;
                                    }
                                    if (n > g0) P.groups.push_back({g0, n});
                                }
                                const size_t ng = P.groups.size();
                                P.bounds_host.resize(n + 1 + ng * (MMQ_GROUP + 1));
                                for (size_t j = 0; j < n; ++j) P.bounds_host[j] = m.off[(size_t) order_peer[j]] - (int32_t) peer_at;
                                P.bounds_host[n] = (int32_t) rows_peer;
                                for (size_t g2 = 0; g2 < ng; ++g2)
                                    for (size_t i = 0; i <= MMQ_GROUP; ++i)
                                        P.bounds_host[n + 1 + g2 * (MMQ_GROUP + 1) + i] =
                                            P.bounds_host[std::min(P.groups[g2].second, P.groups[g2].first + i)] -
                                            P.bounds_host[P.groups[g2].first];
                                if (!peer_i8) {
                                    if (P.p2p || P.bounds_host.size() > PeerPrefill::kHostBounds) {
                                        if (P.up_ring.h2d(P.bounds, P.bounds_host.data(), P.bounds_host.size() * 4, ps) != strata::rt::Ok) {   // #1996
                                            strata::rt::set_device(prevd);
                                            err = "prefill: the peer's group bounds upload failed";
                                            return false;
                                        }
                                    } else {
                                        std::memcpy(P.host_bounds, P.bounds_host.data(), P.bounds_host.size() * 4);
                                        copy_i32(P.bounds, P.host_bounds, (int64_t) P.bounds_host.size(), ps);
                                    }
                                }
                                if (P.sums && P.gather) {   // each group's tokens, their row lists in the experts' order
                                    P.adds_at.resize(ng);
                                    P.ntok.resize(ng);
                                    size_t at = 0;
                                    for (size_t g2 = 0; g2 < ng; ++g2) {
                                        const int32_t r0 = P.bounds_host[P.groups[g2].first], r1 = P.bounds_host[P.groups[g2].second];
                                        P.touched.clear();
                                        for (int32_t r = r0; r < r1; ++r) {
                                            const int32_t t = P.host_pair[r] / (int32_t) K;
                                            if (P.tcur[(size_t) t]++ == 0) P.touched.push_back(t);
                                        }
                                        const size_t nt = P.touched.size();
                                        int32_t* a = P.host_adds + at;   // [tokens nt | starts nt + 1 | rows]
                                        a[nt] = 0;
                                        for (size_t i = 0; i < nt; ++i) {
                                            const int32_t t = P.touched[i];
                                            a[i] = t;
                                            a[nt + 1 + i] = a[nt + i] + P.tcur[(size_t) t];
                                            P.tcur[(size_t) t] = a[nt + i];   // the fill cursor
                                        }
                                        int32_t* list = a + 2 * nt + 1;
                                        for (int32_t r = r0; r < r1; ++r)
                                            list[P.tcur[(size_t) (P.host_pair[r] / (int32_t) K)]++] = r;
                                        for (int32_t t : P.touched) P.tcur[(size_t) t] = 0;
                                        P.adds_at[g2] = at;
                                        P.ntok[g2] = (int32_t) nt;
                                        at += 2 * nt + 1 + (size_t) (r1 - r0);
                                    }
                                    if (at > P.adds_cap) {
                                        err = "prefill: the peer's group tables overflow";
                                        strata::rt::set_device(prevd);
                                        return false;
                                    }
                                    copy_i32(P.adds, P.host_adds, (int64_t) at, ps);
                                }
                                pe.mark(kPeMoeGemm, ps);
                                const auto& f = lay.fmt[(size_t) l];
                                for (size_t g2 = 0; g2 < ng; ++g2) {
                                    const size_t j0 = P.groups[g2].first, j1 = P.groups[g2].second;
                                    const int ngx = (int) (j1 - j0);
                                    int64_t maxr = 0;
                                    mmq::GatherGroup pgg{};
                                    const uint8_t* pblob[MMQ_GROUP] = {};
                                    int pgg_slots[mmq::kGatherGroupMax] = {};
                                    int pgg_nslots = 0;
                                    const bool pgg_now = !peer_i8 && tier_sort && lay.native && ngx <= mmq::kGatherGroupMax;
                                    for (size_t j = j0; j < j1; ++j) {
                                        const int32_t e = order_peer[j];
                                        maxr = std::max<int64_t>(maxr, m.cnt[(size_t) e]);
                                        const uint8_t* bd = nullptr;
                                        int psl = -1;
                                        if (on_peer[(size_t) e] == 2) {   // from the peer's ring
                                            p_release_to(sidx, e, ps);
                                            if (P.pk >= P.pseq_start[sidx + 1] || P.pseq[P.pk].e != e) {
                                                err = "prefill: a peer-streamed expert is not next in the peer's ring";
                                                strata::rt::set_device(prevd);
                                                return false;
                                            }
                                            psl = (int) (P.pk % (size_t) P.RP);
                                            strata::rt::stream_wait_event(ps, P.pcopied[(size_t) psl], 0);
                                            bd = P.pstage[(size_t) psl];
                                            ++P.pk;
                                            ++P.ps_experts;
                                        } else {
                                            bd = P.peer->slot_ptr(l, e);
                                        }
                                        const size_t q = j - j0;
                                        if (peer_i8) {
                                            pblob[q] = bd;
                                            if (psl >= 0) pgg_slots[pgg_nslots++] = psl;
                                        } else if (pgg_now) {
                                            pgg.blob[q] = bd;
                                            pgg.n = (int) q + 1;
                                            if (psl >= 0) pgg_slots[pgg_nslots++] = psl;
                                        } else if (lay.native) {
                                            mmq::gather_native(bd, bd + f.up_off, mmq_gub / 2, bd + f.down_off, mmq_db,
                                                               P.grp_gu + q * mmq_gub, P.grp_d + q * mmq_db, ps);
                                        } else {
                                            mmq::gather_strata_q2(bd, P.grp_gu + q * mmq_gub, P.grp_d + q * mmq_db, ps);
                                        }
                                        if (psl >= 0 && !pgg_now && !peer_i8) {   // the slot is free once gathered
                                            strata::rt::event_record(P.pused[(size_t) psl], ps);
                                            p_issue_until(P.pk + (size_t) P.RP);
                                        }
                                    }
                                    if (pgg_now && pgg.n > 0) {
                                        if (!mmq::gather_native_group(pgg, f.up_off, mmq_gub / 2, f.down_off, mmq_db, P.grp_gu,
                                                                      mmq_gub, P.grp_d, mmq_db, ps, f.tail_off, nullptr, MMQ_TAIL)) {
                                            for (int i = 0; i < pgg.n; ++i) {
                                                const uint8_t* b = pgg.blob[i];
                                                mmq::gather_native(b, b + f.up_off, mmq_gub / 2, b + f.down_off, mmq_db,
                                                                   P.grp_gu + (size_t) i * mmq_gub, P.grp_d + (size_t) i * mmq_db,
                                                                   ps, nullptr, nullptr, i + 1 == pgg.n ? MMQ_TAIL : 0);
                                            }
                                        }
                                        for (int i = 0; i < pgg_nslots; ++i)
                                            strata::rt::event_record(P.pused[(size_t) pgg_slots[i]], ps);
                                        if (pgg_nslots > 0) p_issue_until(P.pk + (size_t) P.RP);
                                    }
                                    const int64_t r0 = P.bounds_host[j0], nr = P.bounds_host[j1] - r0;
                                    if (nr <= 0) {
                                        if (peer_i8) {
                                            for (int i = 0; i < pgg_nslots; ++i)
                                                strata::rt::event_record(P.pused[(size_t) pgg_slots[i]], ps);
                                            if (pgg_nslots > 0) p_issue_until(P.pk + (size_t) P.RP);
                                        }
                                        continue;
                                    }
                                    const int32_t* rel = P.bounds + n + 1 + g2 * (MMQ_GROUP + 1);
                                    if (!pgg_now && !peer_i8) {
                                        strata::rt::memset_async(P.grp_gu + (size_t) ngx * mmq_gub, 0, MMQ_TAIL, ps);
                                        strata::rt::memset_async(P.grp_d + (size_t) ngx * mmq_db, 0, MMQ_TAIL, ps);
                                    }
                                    const int b = (int) (g2 & 1);
                                    if (P.dm_live[b]) strata::rt::stream_wait_event(ps, P.ev_dm[b], 0);   // its last rows have left
                                    if (peer_i8) {
                                        uint8_t rec_h[strata::prefill::i8grp::kRecBytes] = {};
                                        for (int i = 0; i < ngx; ++i) {
                                            const unsigned long long ptr = (unsigned long long) (uintptr_t) pblob[i];
                                            std::memcpy(rec_h + 8 * (size_t) i, &ptr, 8);
                                            const int32_t s_off = (int32_t) (P.bounds_host[j0 + (size_t) i] - r0);
                                            std::memcpy(rec_h + strata::prefill::i8grp::kRecStart + 4 * (size_t) i, &s_off, 4);
                                        }
                                        const int32_t s_end = (int32_t) nr;
                                        std::memcpy(rec_h + strata::prefill::i8grp::kRecStart + 4 * (size_t) ngx, &s_end, 4);
                                        std::memcpy(rec_h + strata::prefill::i8grp::kRecN, &ngx, 4);
                                        if (!strata::kernels::native_expert_i8_put_record(P.i8_rec, rec_h, strata::prefill::i8grp::kRecBytes, ps)) {
                                            err = "prefill: the peer int8 expert record upload failed";
                                            strata::rt::set_device(prevd);
                                            return false;
                                        }
                                        if (i8_few) {
                                            strata::kernels::native_expert_grouped(
                                                i8_L, (const unsigned long long*) P.i8_rec,
                                                (const int32_t*) (P.i8_rec + strata::prefill::i8grp::kRecStart),
                                                (const int32_t*) (P.i8_rec + strata::prefill::i8grp::kRecN),
                                                P.ident, P.src + r0, ngx, nr, P.fr_xq, (void*) P.GU_g, P.Dm_b[b], ps);
                                        } else {
                                            strata::kernels::native_expert_i8(
                                                i8_L, (const unsigned long long*) P.i8_rec,
                                                (const int32_t*) (P.i8_rec + strata::prefill::i8grp::kRecStart),
                                                (const int32_t*) (P.i8_rec + strata::prefill::i8grp::kRecN),
                                                P.ident, P.src + r0, ngx, nr, P.fr_xq, (void*) P.GU_g, P.Dm_b[b], ps);
                                        }
                                        for (int i = 0; i < pgg_nslots; ++i)
                                            strata::rt::event_record(P.pused[(size_t) pgg_slots[i]], ps);
                                        if (pgg_nslots > 0) p_issue_until(P.pk + (size_t) P.RP);
                                    } else if (wmma_l) {
                                        gather_rows16((const uint16_t*) P.mixed, P.src + r0, (uint16_t*) P.Xq_g, nr, N, ps);
                                        const bool ok1 = strata::kernels::gemm_iq_f16_grouped(
                                            mmq_gt, P.grp_gu, mmq_gub, kFF2, (int) N, (const uint16_t*) P.Xq_g, (int) N, rel,
                                            ngx, (int) maxr, P.GU_g, kFF2, ps);
                                        swiglu_split_f16(P.GU_g, (uint16_t*) P.H_g, nr, kFF, !lay.native, ps);
                                        const bool ok2 = strata::kernels::gemm_iq_f16_grouped(
                                            mmq_dt, P.grp_d, mmq_db, (int) N, kFF, (const uint16_t*) P.H_g, kFF, rel, ngx,
                                            (int) maxr, P.Dm_b[b], (int) N, ps);
                                        if (!ok1 || !ok2) {
                                            err = "prefill: the peer WMMA expert tiles could not launch";
                                            strata::rt::set_device(prevd);
                                            return false;
                                        }
                                    } else {
                                        mmq::quantize(P.mixed, P.src + r0, P.Xq_g, mmq_gt, N, N, nr, ps);
                                        mmq::Product gu;
                                        gu.w = P.grp_gu; gu.type = mmq_gt; gu.w_rows = kFF2; gu.w_cols = N; gu.expert_bytes = mmq_gub;
                                        gu.n = ngx; gu.xq = P.Xq_g; gu.bounds = rel; gu.ids = P.ident;
                                        gu.total_rows = nr; gu.max_rows = maxr; gu.dst = P.GU_g; gu.ld_dst = kFF2;
                                        P.run_ctx->run(gu, ps);
                                        mmq::swiglu(P.GU_g, P.H_g, nr, kFF, !lay.native, ps);
                                        if (had_d)   // APR: folded down weights take H (s * h), on this card as on the primary
                                            strata::kernels::hadamard_rows(P.H_g, P.H_g, nr, kFF, had_block, P.had_sh[(size_t) l], ps);
                                        mmq::quantize(P.H_g, nullptr, P.Hq_g, mmq_dt, kFF, kFF, nr, ps);
                                        mmq::Product dn;
                                        dn.w = P.grp_d; dn.type = mmq_dt; dn.w_rows = N; dn.w_cols = kFF; dn.expert_bytes = mmq_db;
                                        dn.n = ngx; dn.xq = P.Hq_g; dn.bounds = rel;
                                        dn.ids = P.ident; dn.total_rows = nr; dn.max_rows = maxr; dn.dst = P.Dm_b[b];
                                        dn.ld_dst = N;
                                        P.run_ctx->run(dn, ps);
                                    }
                                    if (P.sums && P.gather) {   // into the per-token sums, one launch for the group
                                        const int32_t* a = P.adds + P.adds_at[g2];
                                        const int64_t nt = P.ntok[g2];
                                        peer_gather_add(P.sum, P.Dm_b[b], r0, P.wk, P.pair, a, a + nt, a + 2 * nt + 1, nt, ps);
                                        continue;
                                    }
                                    if (P.sums) {   // into the per-token sums on this stream: Dm_b[b] is free after it
                                        for (size_t j = j0; j < j1; ++j)
                                            peer_scatter_add(P.sum, P.Dm_b[b] + (size_t) (P.bounds_host[j] - r0) * N, P.wk,
                                                             P.pair + P.bounds_host[j], P.bounds_host[j + 1] - P.bounds_host[j], ps);
                                        continue;
                                    }
                                    strata::rt::event_record(P.ev_grp[g2 % PeerPrefill::kGrpEv], ps);
                                    strata::rt::stream_wait_event(P.s_out, P.ev_grp[g2 % PeerPrefill::kGrpEv], 0);
                                    if (P.p2p)
                                        strata::rt::memcpy_peer_async(m.Dm + (size_t) (peer_at + r0) * N, prevd, P.Dm_b[b], P.dev,
                                                            (size_t) nr * N * 4, P.s_out);
                                    else   // the primary reads them when it combines (below)
                                        strata::rt::memcpy_async(P.host_rows + (size_t) r0 * N, P.Dm_b[b], (size_t) nr * N * 4,
                                                        strata::rt::CopyDeviceToHost, P.s_out);
                                    strata::rt::event_record(P.ev_dm[b], P.s_out);
                                    P.dm_live[b] = true;
                                }
                            } else {
                                const size_t ng = (n + MMQ_GROUP - 1) / MMQ_GROUP;
                                P.bounds_host.resize(n + 1 + ng * (MMQ_GROUP + 1));
                                for (size_t j = 0; j < n; ++j) P.bounds_host[j] = m.off[(size_t) order_peer[j]] - (int32_t) peer_at;
                                P.bounds_host[n] = (int32_t) rows_peer;
                                for (size_t g2 = 0; g2 < ng; ++g2)
                                    for (size_t i = 0; i <= MMQ_GROUP; ++i)
                                        P.bounds_host[n + 1 + g2 * (MMQ_GROUP + 1) + i] =
                                            P.bounds_host[std::min(n, g2 * MMQ_GROUP + i)] - P.bounds_host[g2 * MMQ_GROUP];
                                if (!peer_i8) {
                                    if (P.p2p || P.bounds_host.size() > PeerPrefill::kHostBounds) {
                                        if (P.up_ring.h2d(P.bounds, P.bounds_host.data(), P.bounds_host.size() * 4, ps) != strata::rt::Ok) {   // #1996
                                            strata::rt::set_device(prevd);
                                            err = "prefill: the peer's group bounds upload failed";
                                            return false;
                                        }
                                    } else {
                                        std::memcpy(P.host_bounds, P.bounds_host.data(), P.bounds_host.size() * 4);
                                        copy_i32(P.bounds, P.host_bounds, (int64_t) P.bounds_host.size(), ps);
                                    }
                                }
                                mmq::quantize(P.mixed, P.src, P.Xq, mmq_gt, N, N, rows_peer, ps);
                                pe.mark(kPeMoeGemm, ps);
                                const auto& f = lay.fmt[(size_t) l];
                                for (size_t j = 0; j < n; ++j) {
                                    const int32_t e = order_peer[j];
                                    const uint8_t* bd = P.peer->slot_ptr(l, e);
                                    const size_t q = j % MMQ_GROUP;
                                    if (lay.native)
                                        mmq::gather_native(bd, bd + f.up_off, mmq_gub / 2, bd + f.down_off, mmq_db,
                                                           P.grp_gu + q * mmq_gub, P.grp_d + q * mmq_db, ps);
                                    else
                                        mmq::gather_strata_q2(bd, P.grp_gu + q * mmq_gub, P.grp_d + q * mmq_db, ps);
                                    if (q + 1 < MMQ_GROUP && j + 1 < n) continue;
                                    const size_t j0 = j - q, g2 = j0 / MMQ_GROUP;
                                    const int ngx = (int) (q + 1);
                                    const int64_t r0 = P.bounds_host[j0], nr = P.bounds_host[j + 1] - r0;
                                    int64_t maxr = 0;
                                    for (size_t i = j0; i <= j; ++i) maxr = std::max<int64_t>(maxr, m.cnt[(size_t) order_peer[i]]);
                                    strata::rt::memset_async(P.grp_gu + (size_t) ngx * mmq_gub, 0, MMQ_TAIL, ps);
                                    strata::rt::memset_async(P.grp_d + (size_t) ngx * mmq_db, 0, MMQ_TAIL, ps);
                                    mmq::Product gu;
                                    gu.w = P.grp_gu; gu.type = mmq_gt; gu.w_rows = kFF2; gu.w_cols = N; gu.expert_bytes = mmq_gub;
                                    gu.n = ngx; gu.xq = P.Xq; gu.bounds = P.bounds + j0; gu.ids = P.ident;
                                    gu.total_rows = rows_peer; gu.max_rows = maxr; gu.dst = P.GU; gu.ld_dst = kFF2;
                                    P.run_ctx->run(gu, ps);
                                    mmq::swiglu(P.GU + r0 * kFF2, P.H + r0 * kFF, nr, kFF, !lay.native, ps);
                                    if (had_d)   // APR: as above
                                        strata::kernels::hadamard_rows(P.H + r0 * kFF, P.H + r0 * kFF, nr, kFF, had_block,
                                                                       P.had_sh[(size_t) l], ps);
                                    mmq::quantize(P.H + r0 * kFF, nullptr, P.Hq, mmq_dt, kFF, kFF, nr, ps);
                                    mmq::Product dn;
                                    dn.w = P.grp_d; dn.type = mmq_dt; dn.w_rows = N; dn.w_cols = kFF; dn.expert_bytes = mmq_db;
                                    dn.n = ngx; dn.xq = P.Hq; dn.bounds = P.bounds + n + 1 + g2 * (MMQ_GROUP + 1);
                                    dn.ids = P.ident; dn.total_rows = nr; dn.max_rows = maxr; dn.dst = P.Dm + r0 * N;
                                    dn.ld_dst = N;
                                    P.run_ctx->run(dn, ps);
                                    if (P.out_pipe && nr > 0) {   // this group's rows go back while the next group computes
                                        strata::rt::event_record(P.ev_grp[g2], ps);
                                        strata::rt::stream_wait_event(P.s_out, P.ev_grp[g2], 0);
                                        strata::rt::memcpy_peer_async(m.Dm + (size_t) (peer_at + r0) * N, prevd, P.Dm + (size_t) r0 * N,
                                                            P.dev, (size_t) nr * N * 4, P.s_out);
                                    }
                                }
                            }
                            pe.mark(kPeMoeOut, ps);
                            if (P.sums) {   // the sums go back: T x N
                                if (P.f16) {
                                    sums_to_f16(P.sum, P.sum16, T * N, ps);
                                    strata::rt::memcpy_async(P.host_sum16, P.sum16, (size_t) T * N * 2, strata::rt::CopyDeviceToHost, ps);
                                } else {
                                    strata::rt::memcpy_async(P.host_sum, P.sum, (size_t) T * N * 4, strata::rt::CopyDeviceToHost, ps);
                                }
                                strata::rt::event_record(P.ev_done, ps);
                                P.out_pending = true;
                            } else if (P.out_pipe) {
                                strata::rt::event_record(P.ev_done, P.s_out);
                                P.out_pending = true;
                            } else {
                                strata::rt::memcpy_peer_async(m.Dm + (size_t) peer_at * N, prevd, P.Dm, P.dev, (size_t) rows_peer * N * 4, ps);
                                strata::rt::event_record(P.ev_done, ps);
                            }
                            pe.mark(kPeIdle, ps);
                            strata::rt::set_device(prevd);
                            ++P.layers;
                            P.experts += (int64_t) n;
                            P.rows += rows_peer;
                        }
                        if (ps_on) {   // multi-GPU: this layer's peer-ring entries the routing did not pick give their slots back
                            int pd = 0;
                            strata::rt::get_device(&pd);
                            strata::rt::set_device(m.pp->dev);
                            p_release_to(sidx, (int32_t) m.g->n_expert, m.pp->s);
                            strata::rt::set_device(pd);
                        }
                        // STRATA_PREFILL_GROUP_GATHER=0: one gather, one wait and one record per expert.
                        static const bool group_env = [] {
                            const char* v = std::getenv("STRATA_PREFILL_GROUP_GATHER");
                            return v == nullptr || std::atoi(v) != 0;
                        }();
                        const bool group_gather = group_env && stream_all && lay.native && ((use_mmq && MMQ_GROUP <= mmq::kGatherGroupMax) || i8_l);
                        // The staged walk (a short prompt) groups too, resident and staged experts alike: its ring is
                        // then STAGE_GRP slots, two groups, and it stages no further ahead than the open group allows,
                        // so a group's staged slots stay unread-over until its flush (one wait on the last copy, one
                        // event releasing them all, as in the streamed walk).
                        const bool group_resident = group_env && !stream_all && lay.native && (((use_mmq || fz_staged) && MMQ_GROUP <= mmq::kGatherGroupMax) || i8_l);
                        const bool gg_now = group_gather || group_resident;
                        const int stage_n = group_resident ? stage_grp() : STAGE;
                        // Stage ahead: the copy stream moves blobs host -> device while the compute stream works.
                        int stage_next = 0;
                        std::vector<int> stage_of(order.size(), -1);
                        // STRATA_PREFILL_STAGED_SPARSE_EV=1 (opt-in): a staged layer on the fused group entry (fz_staged) records
                        // a copy's `copied` event only where a wait reads it.  A batch of compute() waits once, on the event of
                        // its LAST staged expert (the copy stream is in order, so that event covers the batch's earlier copies),
                        // and nothing else reads a staged slot's `copied` on this path.  Under WDDM each record on the copy
                        // stream is a submission of its own, ~84 us on an RX 9070 XT under Windows 11: 1.75 MB copies ran at
                        // ~52 GB/s back to back and ~15 GB/s with a record after each.  The batches are compute()'s: one closes
                        // at fused::kMaxBatch experts, at MMQ_GROUP staged experts, or at the layer's last expert.  The same
                        // copies into the same slots: the same bytes.  Unset, or a layer on another entry: a record per copy.
                        // The rule is strata::prefill::staged_batch_events (copy_events.hpp; checked by src/prefill/copy_events_test.cpp).
                        static const bool sparse_staged_ev = [] {
                            const char* v = std::getenv("STRATA_PREFILL_STAGED_SPARSE_EV");
                            return v != nullptr && std::atoi(v) != 0;
                        }();
                        std::vector<char> need_ev;   // empty: a record per staged copy
                        if (sparse_staged_ev && group_resident && fz_staged)
                            strata::prefill::staged_batch_events(order.size(), (size_t) fused::kMaxBatch, MMQ_GROUP, [&](size_t j) {
                                return !(m.host_res && m.cache && m.host_res[(size_t) l * m.g->n_expert + order[j]] >= 0);
                            }, need_ev);
                        // the unpinned ones are copied to pinned buffers by the stager's threads, in this order
                        std::vector<int> job_of(order.size(), -1);
                        if (!stream_all) {
                            std::vector<Stager::Job> js;
                            for (size_t j = 0; j < order.size(); ++j) {
                                const int32_t e = order[j];
                                if (m.host_res && m.cache && m.host_res[(size_t) l * m.g->n_expert + e] >= 0) continue;
                                if (m.src->pinned(l, e)) continue;
                                job_of[j] = (int) js.size();
                                if (m.src->transient(l, e)) {   // CS-T: copied by the source
                                    js.push_back({nullptr, (size_t) lay.blob_bytes(l), m.src, (int32_t) l, e});
                                    continue;
                                }
                                const uint8_t* b = m.src->blob_stable(l, e);
                                if (!b) { err = "prefill: expert source has no blob"; return false; }
                                js.push_back({b, (size_t) lay.blob_bytes(l)});
                            }
                            if (m.warmer) {
                                std::vector<int64_t> cur;
                                for (size_t j = 0; j < order.size(); ++j)
                                    if (job_of[j] >= 0) cur.push_back(order[j]);
                                m.warm_prev[(size_t) l] = cur;
                                m.warmer->submit(l, std::move(cur));
                                if (l + 1 < m.g->n_layers) {
                                    std::vector<int64_t> nxt;
                                    for (int64_t e : m.warm_prev[(size_t) (l + 1)]) {
                                        if (m.host_res && m.cache && m.host_res[(size_t) (l + 1) * m.g->n_expert + e] >= 0)
                                            continue;
                                        if (m.src->pinned(l + 1, (int32_t) e)) continue;
                                        nxt.push_back(e);
                                    }
                                    m.warmer->submit(l + 1, std::move(nxt));
                                }
                            }
                            m.stager->start(std::move(js));
                        }
                        StagerDone stager_done{stream_all ? nullptr : m.stager.get()};
                        auto stage_one = [&](size_t j) -> bool {
                            const int32_t e = order[j];
                            const bool resident = m.host_res && m.cache && m.host_res[(size_t) l * m.g->n_expert + e] >= 0;
                            if (resident) return true;
                            const int sl = stage_next;
                            stage_next = (stage_next + 1) % stage_n;
                            const auto th = Clock::now();
                            const bool pinned = m.src->pinned(l, e);   // pinned: never transient
                            const uint8_t* b = pinned ? m.src->blob_stable(l, e) : nullptr;
                            if (pinned && !b) { err = "prefill: expert source has no blob"; return false; }
                            m.pp_tracker.note_stg_slot(sl);
                            if (pinned) {
                                // DMA straight from the page-locked arena: the copy stream only waits for the slot
                                if (m.stage_live[sl]) strata::rt::stream_wait_event(m.copy, m.used[m.used_of[sl]], 0);
                                strata::rt::memcpy_async(m.stage_dev[sl], b, (size_t) lay.blob_bytes(l), strata::rt::CopyHostToDevice, m.copy);
                                ++stats_.experts_dma;
                            } else {
                                // copied to a pinned buffer by the stager (waits only if it is behind), then DMA
                                const uint8_t* hb = m.stager->wait(job_of[j]);
                                if (m.stage_live[sl]) strata::rt::stream_wait_event(m.copy, m.used[m.used_of[sl]], 0);
                                strata::rt::memcpy_async(m.stage_dev[sl], hb, (size_t) lay.blob_bytes(l), strata::rt::CopyHostToDevice, m.copy);
                                m.stager->issued_one(job_of[j], m.copy);
                            }
                            if (need_ev.empty() || need_ev[j]) strata::rt::event_record(m.copied[sl], m.copy);
                            m.stage_live[sl] = true;
                            stage_of[j] = sl;
                            stats_.ms_experts_host += ms_since(th);
                            ++stats_.experts_streamed;
                            return true;
                        };
                        // In the streamed walk an MMQ group is gathered in ONE launch, after ONE wait on its last
                        // streamed copy (the copy stream is in order), and its ring slots are released by ONE event.  A
                        // wait and a record per expert put ~10 us of GPU bubble each on the compute stream under WDDM
                        // (226 ms of a 32K prompt on an NVFP4 pack).  The same bytes into the same group slots.  A ring
                        // entry the routing skipped inside an open group first gathers what the group holds so far
                        // (`flush`), so no more than a group's entries are ever held back from the issuer.
                        // STRATA_PREFILL_GROUP_GATHER=0: one gather, one wait and one record per expert.
                        mmq::GatherGroup gg;
                        int gg_slots[MMQ_GROUP];
                        size_t gg_ents[MMQ_GROUP];   // the streamed walk: their entries (wait_copied)
                        int gg_nslots = 0;   // ring slots gathered by the next flush
                        size_t cur_entry = 0;   // the streamed walk: the entry compute() is given
                        strata::prefill::i8grp::Group g8;   // OWN-I8: the open group of the int8 kernels (i8_group.hpp), for a layer with i8_l
                        // P4-SMALL (fz_staged): the open group's expert pointers and the layer's native geometry
                        // The layer's tables are built once (fused::group_bounds over every routed expert's rows, below); the experts then
                        // launch in batches: the open batch (fz_b, local experts [fz_j0, ..)) closes at kMaxBatch experts, at MMQ_GROUP experts
                        // from the staging ring (their slots stay held until the launch; the ring has STAGE_GRP), or at the layer's last expert.
                        // Resident experts take no slot, so a layer whose experts all sit in the cache launches ceil(n / kMaxBatch) pairs.
                        fused::Batch fz_b;
                        size_t fz_j0 = 0;
                        fused::NativeGeom fz_geom{};
                        if (fz_staged) {
                            const auto& f = lay.fmt[(size_t) l];
                            fz_geom = fused::NativeGeom{f.gu_type, f.d_type, f.gu_row, f.d_row, f.up_off, f.down_off};
                        }
                        // STRATA_MMQ_DIRECT=1: a resident expert with guard room in its slot is not gathered - the
                        // group's pointer tables give MMQ each expert's own address (group position q), the others are
                        // gathered at compact positions c = 0..ns-1 of the group buffers, as before (same bytes)
                        const bool direct = use_mmq && lay.native && m.cache && mmq_plan().direct[(size_t) l] && !wmma_l;
                        mmq::WeightTab tgu, td;
                        mmq::GuardTab gd;
                        int ns = 0;
                        // `zero`: the MMQ tail zeroed after the gathered experts (the group's last flush); a direct
                        // group's tail is zeroed by prep_group
                        size_t pending = 0;   // !stream_all: staged slots not yet released via m.used
                        auto flush = [&](size_t zero) {
                            if (i8_l ? !g8.open() : gg.n <= gg.first) return;
                            const auto& f = lay.fmt[(size_t) l];
                            if (gg_nslots > 0) {   // the copies land in order: the last one covers the others
                                pt.mark(kPfWaitCopy, cs);
                                wait_copied(gg_ents[gg_nslots - 1], (size_t) gg_slots[gg_nslots - 1]);
                                pt.mark(kPfDequant, cs);
                            }
                            if (i8_l) {
                                // OWN-I8 (i8_group.hpp): the open group's experts [g8.first, g8.n) run here as one launch pair on native_expert_i8, each read
                                // where it is (a flush in the middle of a group, for a skipped ring entry, runs the experts it holds so far as a group of
                                // their own).  Their rows are contiguous: bounds relative to the first row go up with the blob pointers; the rows' tokens are
                                // src_dev from there, the rows' places in Dm are the identity from there; H as q8_1 lives in the group's own rows of GU
                                // (the rows of an MMQ gate/up output, unused here: 5,120 bytes a row against the 720 + a few bytes of H that this needs)
                                int64_t i8_nr = 0;
                                int i8_ne = 0;
                                pt.mark(kPfGemmGU, cs);
                                if (!strata::prefill::i8grp::run(i8_L, g8, order.data(), m.off.data(), m.cnt.data(),
                                                                 // TUNE-0216: the record is written by a one-block kernel that takes it as its argument (native_expert_i8_put_record),
                                                                 // not copied up: a host-to-device copy on the compute stream queued behind the streamed experts' copies in the
                                                                 // copy engine, so every group's launch waited for the experts in flight and copies and products ran one after the
                                                                 // other (Tesla V100, experts streamed: 2,048 / 8,192-token prompts 1.6 / 1.4 times 0.1.58's time, STRATA_PREFILL_TIMING
                                                                 // "gemm gate/up" 2,753 ms at 2,047 tokens against MMQ's 1,201 ms; MMQ uploads nothing per group).  Same bytes.
                                                                 [&](const void* h, size_t bytes) { return strata::kernels::native_expert_i8_put_record(m.i8_rec, h, bytes, m.cs); },
                                                                 m.i8_rec, m.ids_identity, m.src_dev, m.fr_xq, m.GU, kFF2, m.Dm, N, m.cs, &i8_nr, &i8_ne,
                                                                 i8_few, (size_t) rows_local * (size_t) kFF2 * sizeof(float))) {
                                    std::fprintf(stderr, "prefill: int8 experts: the group's record could not be made (%lld rows, %d experts)\n", (long long) i8_nr, i8_ne);
                                    std::exit(1);   // (flush cannot return an error: as the gather's own failure path, the engine stops)
                                }
                                if (gg_nslots > 0) {   // the group's staged blobs are read: one event releases their slots
                                    const int rel = gg_slots[gg_nslots - 1];
                                    strata::rt::event_record(m.used[rel], m.cs);
                                    for (int i = 0; i < gg_nslots; ++i) m.used_of[gg_slots[i]] = rel;
                                    if (!stream_all && pending >= (size_t) gg_nslots) pending -= (size_t) gg_nslots;
                                }
                                gg_nslots = 0;
                                g8.launched();
                                return;
                            }
                            // NVFP4: each expert's scales go next to its group slot in the same launch
                            if (!mmq::gather_native_group(gg, f.up_off, mmq_gub / 2, f.down_off, mmq_db, m.grp_gu, mmq_gub,
                                                          m.grp_d, mmq_db, m.cs, f.tail_off,
                                                          f.tail_off ? m.grp_tail : nullptr, zero)) {
                                for (int i = gg.first; i < gg.n; ++i) {   // not 16-byte aligned: one at a time
                                    const uint8_t* b = gg.blob[i];
                                    mmq::gather_native(b, b + f.up_off, mmq_gub / 2, b + f.down_off, mmq_db,
                                                       m.grp_gu + i * mmq_gub, m.grp_d + i * mmq_db, m.cs,
                                                       f.tail_off ? b + f.tail_off : nullptr,
                                                       f.tail_off ? m.grp_tail + i * 4 : nullptr, i + 1 == gg.n ? zero : 0);
                                }
                            }
                            if (gg_nslots > 0) {
                                const int rel = gg_slots[gg_nslots - 1];
                                strata::rt::event_record(m.used[rel], m.cs);
                                for (int i = 0; i < gg_nslots; ++i) m.used_of[gg_slots[i]] = rel;
                                if (!stream_all && pending >= (size_t) gg_nslots) pending -= (size_t) gg_nslots;
                            }
                            gg_nslots = 0;
                            gg.first = gg.n;
                        };
                        // one expert's products from its blob on the device; `slot` (a ring slot, or -1 for a resident
                        // expert) is released once the blob is read; `cslot`: the expert-cache slot the blob is in (-1:
                        // a ring slot or the peer's), which STRATA_MMQ_DIRECT reads in place
                        // Few-row experts (fewrows.hpp): research switch STRATA_PF_FEWROWS, off unless set
                        static const bool fr_env = fewrows_switch(std::getenv("STRATA_PF_FEWROWS"), gp100_fp16_default(std::getenv("STRATA_PREFILL_MMQ")));
                        bool fr_q_done = false;   // the layer's rows quantized to q8_1 (once per layer)
                        auto compute = [&](size_t j, const uint8_t* blob_dev, int slot, int32_t cslot) -> bool {
                            const int32_t e = order[j];
                            pt.mark(kPfDequant, cs);
                            if (fz_staged) {   // P4-SMALL: the batch's experts where they are; its two products and SwiGLU at its last expert
                                fz_b.blob[j - fz_j0] = blob_dev;
                                if (slot >= 0) { gg_ents[gg_nslots] = cur_entry; gg_slots[gg_nslots++] = slot; }
                                if (j + 1 - fz_j0 < (size_t) fused::kMaxBatch && gg_nslots < MMQ_GROUP && j + 1 < order.size()) return true;
                                if (gg_nslots > 0) {   // the copies land in order: the last one covers the others
                                    pt.mark(kPfWaitCopy, cs);
                                    wait_copied(gg_ents[gg_nslots - 1], (size_t) gg_slots[gg_nslots - 1]);
                                }
                                fz_b.e0 = (int) fz_j0;
                                fz_b.e1 = (int) (j + 1);
                                pt.mark(kPfGemmGU, cs);
                                fused::want_dm_f16(false);
                                fp8_mxf_tc::want_dm_f16(false);
                                // Expose FP16 layer inputs (m.mixed_h) to native_h11p_kernel (STRATA_PF_F16=2) on staged partial-cache discrete gfx11
                                fused::p1a_input(had_gu ? nullptr : m.mixed_h, m.H_bytes);
                                // the layer's tables (group_bounds, before the walk) and rows: the batch's experts are local indices of them
                                if (fz_fp4) fp4_tc::experts(fz_b, fz_geom, (int) order.size(), T * K, m.GU, m.Xq, m.src_dev, m.H, m.Dm, m.cs);
                                else if (fz_fp8) fp8_mxf_tc::experts(fz_b, fz_geom, (int) order.size(), T * K, m.GU, m.Xq, m.src_dev, m.H, m.Dm, m.cs);
                                else fused::experts_native(fz_b, fz_geom, (int) order.size(), T * K, m.GU, m.Xq, m.src_dev, m.H, m.Dm, m.cs);
                                fused::p1a_input(nullptr, 0);
                                if (gg_nslots > 0) {   // the batch's staged blobs are read: one event releases their slots
                                    const int rel = gg_slots[gg_nslots - 1];
                                    strata::rt::event_record(m.used[rel], m.cs);
                                    for (int i = 0; i < gg_nslots; ++i) m.used_of[gg_slots[i]] = rel;
                                    if (!stream_all && pending >= (size_t) gg_nslots) pending -= (size_t) gg_nslots;
                                }
                                gg_nslots = 0;
                                fz_j0 = j + 1;
                                return true;
                            }
                            if (i8_l) {   // OWN-I8: the expert joins the int8 kernels' open group; the group's products run in the flush
                                g8.add(j, blob_dev);
                                if (slot >= 0) { gg_ents[gg_nslots] = cur_entry; gg_slots[gg_nslots++] = slot; }
                                if (!strata::prefill::i8grp::Group::last(j, order.size())) return true;
                                flush(0);
                                g8.reset();
                                return true;
                            }
                            if (use_mmq) {
                                // gather the expert into its group slot (GGUF blocks, unchanged or converted)
                                const size_t q = j % MMQ_GROUP;
                                // the group's last expert also zeroes the MMQ tail after its slot (see MMQ_TAIL)
                                const bool last_of_group = q + 1 == MMQ_GROUP || j + 1 == order.size();
                                if (direct) {
                                    const auto& f = lay.fmt[(size_t) l];
                                    uint8_t* gp = cslot >= 0 && ((uintptr_t) blob_dev | (uintptr_t) f.down_off) % 16 == 0
                                                      ? m.cache->slot_tail(cslot, f.bytes, mmq_plan().d_over[(size_t) l])
                                                      : nullptr;
                                    if (gp) {   // read in its slot: the guard after the blob is zeroed at the group end
                                        tgu.p[q] = blob_dev;
                                        td.p[q] = blob_dev + f.down_off;
                                        gd.p[gd.n++] = gp;
                                        ++stats_.experts_direct;
                                    } else {
                                        const int c = ns++;
                                        tgu.p[q] = m.grp_gu + (size_t) c * mmq_gub;
                                        td.p[q] = m.grp_d + (size_t) c * mmq_db;
                                        if (gg_now) {
                                            gg.blob[c] = blob_dev;
                                            gg.n = c + 1;
                                            if (slot >= 0) { gg_ents[gg_nslots] = cur_entry; gg_slots[gg_nslots++] = slot; }
                                        } else {
                                            mmq::gather_native(blob_dev, blob_dev + f.up_off, mmq_gub / 2, blob_dev + f.down_off,
                                                               mmq_db, m.grp_gu + (size_t) c * mmq_gub,
                                                               m.grp_d + (size_t) c * mmq_db, m.cs);
                                        }
                                    }
                                    if (slot >= 0 && !gg_now) {
                                        strata::rt::event_record(m.used[slot], m.cs);
                                        m.used_of[slot] = slot;
                                        if (!stream_all && pending > 0) --pending;
                                    }
                                    if (q + 1 < MMQ_GROUP && j + 1 < order.size()) return true;
                                    if (gg_now) {   // also when the last entry was direct (a no-op without gathers)
                                        flush(0);
                                        gg = mmq::GatherGroup{};
                                    }
                                } else {
                                if (gg_now) {
                                    gg.blob[q] = blob_dev;
                                    gg.n = (int) q + 1;
                                    if (slot >= 0) { gg_ents[gg_nslots] = cur_entry; gg_slots[gg_nslots++] = slot; }
                                    if (!last_of_group) return true;
                                    flush(MMQ_TAIL);
                                    gg = mmq::GatherGroup{};
                                } else if (lay.native) {
                                    const auto& f = lay.fmt[(size_t) l];
                                    // NVFP4: this expert's scales go next to its group slot in the same launch
                                    mmq::gather_native(blob_dev, blob_dev + f.up_off, mmq_gub / 2, blob_dev + f.down_off,
                                                       mmq_db, m.grp_gu + q * mmq_gub, m.grp_d + q * mmq_db, m.cs,
                                                       f.tail_off ? blob_dev + f.tail_off : nullptr,
                                                       f.tail_off ? m.grp_tail + q * 4 : nullptr, last_of_group ? MMQ_TAIL : 0);
                                } else {
                                    mmq::gather_strata_q2(blob_dev, m.grp_gu + q * mmq_gub, m.grp_d + q * mmq_db, m.cs);
                                    if (last_of_group) {
                                        strata::rt::memset_async(m.grp_gu + (size_t) (q + 1) * mmq_gub, 0, MMQ_TAIL, m.cs);
                                        strata::rt::memset_async(m.grp_d + (size_t) (q + 1) * mmq_db, 0, MMQ_TAIL, m.cs);
                                    }
                                }
                                if (slot >= 0 && !gg_now) {
                                    strata::rt::event_record(m.used[slot], m.cs);
                                    m.used_of[slot] = slot;
                                    if (!stream_all && pending > 0) --pending;
                                }
                                if (q + 1 < MMQ_GROUP && j + 1 < order.size()) return true;
                                }
                                // the group's products: gate/up, swiglu, the group's H to q8_1, down
                                const size_t j0 = j - q, g = j0 / MMQ_GROUP, n = order.size();
                                const int ngx = (int) (q + 1);
                                if (m.group_cap > 0) {
                                    // STRATA_PF_GROUP_SCRATCH: GU / H / Hq hold this range's rows only (the same
                                    // products: gate/up writes its absolute rows at GU - ra; SwiGLU, the q8_1 copy and
                                    // down read them from 0)
                                    const MoeRange whole{(int32_t) j0, (int32_t) (j + 1), (int32_t) (n + 1 + g * (MMQ_GROUP + 1))};
                                    const int32_t s0 = m.sub_first[g];
                                    const size_t ns = s0 < 0 ? 1 : (size_t) [&] { size_t c = 0; while (s0 + c < m.sub.size() && (size_t) m.sub[s0 + c].a < j + 1) ++c; return c; }();
                                    for (size_t si = 0; si < ns; ++si) {
                                        const MoeRange rg = s0 < 0 ? whole : MoeRange{m.sub[s0 + si].a, m.sub[s0 + si].b, m.sub[s0 + si].rel};
                                        const int64_t ra = m.bounds_host[rg.a], nra = m.bounds_host[rg.b] - ra;
                                        if (nra <= 0) continue;
                                        if (nra > m.group_cap) {
                                            err = "prefill: STRATA_PF_GROUP_SCRATCH: a range of " + std::to_string(nra) +
                                                  " rows passes the scratch's " + std::to_string(m.group_cap);
                                            return false;
                                        }
                                        const int nx = rg.b - rg.a;
                                        const size_t eo = (size_t) (rg.a - (int32_t) j0);   // the range's first slot in the group
                                        int64_t maxr = 0;
                                        for (int32_t i = rg.a; i < rg.b; ++i) maxr = std::max<int64_t>(maxr, m.cnt[(size_t) order[(size_t) i]]);
                                        pt.mark(kPfGemmGU, cs);
                                        mmq::Product gu;
                                        gu.w = m.grp_gu + eo * mmq_gub; gu.type = mmq_gt; gu.w_rows = kFF2; gu.w_cols = N; gu.expert_bytes = mmq_gub;
                                        gu.n = nx; gu.xq = m.Xq; gu.bounds = m.bounds_dev + rg.a; gu.ids = m.ids_identity;
                                        gu.total_rows = T * K; gu.max_rows = maxr; gu.dst = m.GU - ra * kFF2; gu.ld_dst = kFF2;
                                        gu.y_scale = mmq::fp4_activations(mmq_gt) ? m.Xscale : nullptr;
                                        m.mmq_ctx->run(gu, m.cs);
                                        if (lay.native && lay.fmt[(size_t) l].tail_off)
                                            mmq::swiglu_scaled(m.GU, m.H, nra, kFF, m.bounds_dev + rg.a, nx, m.grp_tail + eo * 4, ra, m.cs);
                                        else
                                            mmq::swiglu(m.GU, m.H, nra, kFF, !lay.native, m.cs);
                                        if (had_d)   // per row, as the whole group's path
                                            strata::kernels::hadamard_rows(m.H, m.H, nra, kFF, had_block, had_sh, m.cs);
                                        pt.mark(kPfGemmD, cs);
                                        mmq::quantize(m.H, nullptr, m.Hq, mmq_dt, kFF, kFF, nra, m.cs, m.Hscale);
                                        mmq::Product dn;
                                        dn.w = m.grp_d + eo * mmq_db; dn.type = mmq_dt; dn.w_rows = N; dn.w_cols = kFF; dn.expert_bytes = mmq_db;
                                        dn.n = nx; dn.xq = m.Hq; dn.bounds = m.bounds_dev + rg.rel;
                                        dn.ids = m.ids_identity; dn.total_rows = nra; dn.max_rows = maxr; dn.dst = m.Dm + ra * N;
                                        dn.ld_dst = N;
                                        dn.y_scale = mmq::fp4_activations(mmq_dt) ? m.Hscale : nullptr;
                                        m.mmq_ctx->run(dn, m.cs);
                                        if (lay.native && lay.fmt[(size_t) l].tail_off)
                                            mmq::down_row_scales(m.row_sd + ra, dn.bounds, nx, m.grp_tail + eo * 4, nra, m.cs);
                                    }
                                    return true;
                                }
                                const int64_t r0 = m.bounds_host[j0], nr = m.bounds_host[j + 1] - r0;
                                int64_t maxr = 0;
                                for (size_t i = j0; i <= j; ++i) maxr = std::max<int64_t>(maxr, m.cnt[(size_t) order[i]]);
                                pt.mark(kPfGemmGU, cs);
                                if (wmma_l) {   // pf_wmma: gate/up, SwiGLU to FP16, down - the group in 2 tile launches
                                    const int32_t* dnb = m.bounds_dev + n + 1 + g * (MMQ_GROUP + 1);
                                    const bool ok1 = strata::kernels::gemm_iq_f16_grouped(
                                        mmq_gt, m.grp_gu, mmq_gub, kFF2, (int) N, m.Xs, (int) N, m.bounds_dev + j0, ngx,
                                        (int) maxr, m.GU, kFF2, m.cs);
                                    swiglu_split_f16(m.GU + r0 * kFF2, m.Hh + r0 * kFF, nr, kFF, !lay.native, m.cs);
                                    if (had_d)   // APR: folded down weights take H (s * h), rotated in fp16 storage as the FP16 path does
                                        strata::kernels::hadamard_rows_f16(m.Hh + r0 * kFF, nr, kFF, had_block, had_sh, m.cs);
                                    pt.mark(kPfGemmD, cs);
                                    const bool ok2 = strata::kernels::gemm_iq_f16_grouped(
                                        mmq_dt, m.grp_d, mmq_db, (int) N, kFF, m.Hh + r0 * kFF, kFF, dnb, ngx, (int) maxr,
                                        m.Dm + r0 * N, (int) N, m.cs);
                                    if (!ok1 || !ok2) { err = "prefill: the WMMA expert tiles could not launch"; return false; }
                                    return true;
                                }
                                if (direct) {
                                    // one launch: the direct experts' guards (their down over-read) and the zeroed tail
                                    // after the last gathered expert (see MMQ_TAIL)
                                    mmq::prep_group(gd, mmq_plan().d_over[(size_t) l],
                                                    ns ? m.grp_gu + (size_t) ns * mmq_gub : nullptr,
                                                    ns ? m.grp_d + (size_t) ns * mmq_db : nullptr, MMQ_TAIL, m.cs);
                                }
                                mmq::Product gu;
                                gu.w = m.grp_gu; gu.type = mmq_gt; gu.w_rows = kFF2; gu.w_cols = N; gu.expert_bytes = mmq_gub;
                                gu.n = ngx; gu.xq = m.Xq; gu.bounds = m.bounds_dev + j0; gu.ids = m.ids_identity;
                                gu.total_rows = T * K; gu.max_rows = maxr; gu.dst = m.GU; gu.ld_dst = kFF2;
                                gu.y_scale = mmq::fp4_activations(mmq_gt) ? m.Xscale : nullptr;
                                if (direct) gu.tab = &tgu;
                                m.mmq_ctx->run(gu, m.cs);
                                if (lay.native && lay.fmt[(size_t) l].tail_off)   // gate/up scales applied as read
                                    mmq::swiglu_scaled(m.GU + r0 * kFF2, m.H + r0 * kFF, nr, kFF, m.bounds_dev + j0, ngx,
                                                       m.grp_tail, r0, m.cs);
                                else
                                    mmq::swiglu(m.GU + r0 * kFF2, m.H + r0 * kFF, nr, kFF, !lay.native, m.cs);
                                if (had_d)
                                    strata::kernels::hadamard_rows(m.H + r0 * kFF, m.H + r0 * kFF, nr, kFF, had_block, had_sh, m.cs);
                                pt.mark(kPfGemmD, cs);
                                mmq::quantize(m.H + r0 * kFF, nullptr, m.Hq, mmq_dt, kFF, kFF, nr, m.cs, m.Hscale);
                                mmq::Product dn;
                                dn.w = m.grp_d; dn.type = mmq_dt; dn.w_rows = N; dn.w_cols = kFF; dn.expert_bytes = mmq_db;
                                dn.n = ngx; dn.xq = m.Hq; dn.bounds = m.bounds_dev + n + 1 + g * (MMQ_GROUP + 1);
                                dn.ids = m.ids_identity; dn.total_rows = nr; dn.max_rows = maxr; dn.dst = m.Dm + r0 * N;
                                dn.ld_dst = N;
                                dn.y_scale = mmq::fp4_activations(mmq_dt) ? m.Hscale : nullptr;
                                if (direct) dn.tab = &td;
                                m.mmq_ctx->run(dn, m.cs);
                                if (lay.native && lay.fmt[(size_t) l].tail_off)   // s_down: applied by the combine
                                    mmq::down_row_scales(m.row_sd + r0, dn.bounds, ngx, m.grp_tail, nr, m.cs);
                                if (direct) {
                                    tgu = mmq::WeightTab{};
                                    td = mmq::WeightTab{};
                                    gd = mmq::GuardTab{};
                                    ns = 0;
                                }
                                return true;
                            }
                            // few rows: the quantized grouped kernels on the GGUF blob, no dequantize (fewrows.hpp)
                            if (fr_env) {
                                const int64_t fo0 = m.off[(size_t) e], fne = m.cnt[(size_t) e];
                                if (fewrows_takes(fr_env, !use_mmq, lay.native, had_gu || had_d, fne)) {
                                    const auto& f = lay.fmt[(size_t) l];
                                    if (m.fr_rec == nullptr || m.fr_xq_rows < T) {
                                        if (m.fr_xq) strata::rt::free(m.fr_xq);
                                        m.fr_xq = nullptr;
                                        const size_t xb = (size_t) T * (size_t) (N / 32) * 36;
                                        if (strata::rt::malloc(&m.fr_xq, xb) != strata::rt::Ok ||
                                            (m.fr_rec == nullptr && strata::rt::malloc((void**) &m.fr_rec, (size_t) m.g->n_expert * kFewRowsRecBytes) != strata::rt::Ok) ||
                                            (m.fr_scr == nullptr && strata::rt::malloc(&m.fr_scr, strata::kernels::native_expert_scratch_bytes(kFewRows, f.n_ff)) != strata::rt::Ok)) {
                                            err = "prefill: few-row experts: no memory";
                                            return false;
                                        }
                                        m.fr_xq_rows = T;
                                        fr_q_done = false;
                                    }
                                    if (!fr_q_done) {   // the layer's T rows as q8_1, once
                                        strata::kernels::quantize_q8_1_rows(m.mixed, T, N, m.fr_xq, m.cs);
                                        fr_q_done = true;
                                    }
                                    uint8_t* rec = m.fr_rec + j * kFewRowsRecBytes;
                                    fewrows_record(rec, blob_dev, (int) fne, (int) fo0, m.cs);
                                    const strata::kernels::NativeExpertLayout FL =
                                        strata::kernels::native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff);
                                    pt.mark(kPfGemmGU, cs);
                                    strata::kernels::native_expert_grouped(FL, (const unsigned long long*) rec, (const int32_t*) (rec + 8),
                                                                           (const int32_t*) (rec + 16), (const int32_t*) (rec + 24),
                                                                           m.src_dev + fo0, 1, fne, m.fr_xq, m.fr_scr, m.Dm, m.cs, 1);
                                    if (slot >= 0) {
                                        strata::rt::event_record(m.used[slot], m.cs);
                                        m.used_of[slot] = slot;
                                        if (!stream_all && pending > 0) --pending;
                                    }
                                    return true;
                                }
                            }
                            const int q = (int) (j % DQ);
                            if (lay.native) {
                                // plan v0.3 P6: a native pack's layer, dequantized by llama.cpp's own formulas
                                const auto& f = lay.fmt[(size_t) l];
                                constexpr int kNvfp4 = (int) strata::quant::Type::NVFP4;
                                strata::kernels::iq_dequant_gu_f16(f.gu_type, blob_dev, blob_dev + f.up_off, f.n_ff, f.n_embd,
                                                                   m.dq_gu[q], m.cs,
                                                                   (f.gu_type == kNvfp4 && f.tail_off) ? (const float*) (blob_dev + f.tail_off) : nullptr);
                                strata::kernels::iq_dequant_f16(f.d_type, blob_dev + f.down_off, f.n_embd * f.n_ff, m.dq_d[q], m.cs,
                                                                (f.d_type == kNvfp4 && f.tail_off) ? (const float*) (blob_dev + f.tail_off) + 2 : nullptr);
                            } else {
                                blob_dequant_f16(blob_dev, m.dq_gu[q], m.dq_d[q], m.cs);
                            }
                            if (slot >= 0) {
                                strata::rt::event_record(m.used[slot], m.cs);
                                m.used_of[slot] = slot;
                                if (!stream_all && pending > 0) --pending;
                            }
                            const int64_t o0 = m.off[(size_t) e], ne = m.cnt[(size_t) e];
                            pt.mark(kPfGemmGU, cs);
                            m.gemm.f16(m.Xs + o0 * N, m.dq_gu[q], m.GU + o0 * kFF2, ne, kFF2, N);
                            swiglu_interleaved(m.GU + o0 * kFF2, m.Hh + o0 * kFF, ne, m.cs);
                            // APR, deliberately in place on the fp16 H: hadamard_rows_f16 reads fp16, runs the
                            // butterflies in fp32 and rounds once on the store, so against an fp32 rotation the only
                            // extra error is the one fp16 rounding of the SwiGLU output before it (~2^-11 relative per
                            // value; the GEMM reads fp16 either way).  An fp32 rotation would need a T*K*640 float
                            // buffer (~200 MiB at an 8k chunk) or a fused SwiGLU + rotation kernel, for the fallback
                            // of types and builds without MMQ (the MMQ path rotates fp32 H).  native_expert_parity
                            // bounds the fp16 rotation against the float one at relative L1 error < 2e-3.  The
                            // gate/up input (Xs above) is handled the same way.
                            if (had_d) strata::kernels::hadamard_rows_f16(m.Hh + o0 * kFF, ne, kFF, had_block, had_sh, m.cs);
                            pt.mark(kPfGemmD, cs);
                            m.gemm.f16(m.Hh + o0 * kFF, m.dq_d[q], m.Dm + o0 * N, ne, N, kFF);
                            return true;
                        };
                        if (ws_layer) {
                            // STRATA_MMQ_WS: the layer's gate/up in one launch, H of all its rows in one pass, its down
                            // in one launch (no expert of the layer is staged or streamed: nothing to wait for or give
                            // back beyond what the walk would)
                            stats_.experts_resident += (int64_t) order.size();
                            pt.mark(kPfGemmGU, cs);
                            if (!ws::gate_up(wl, m.cs)) {   // the layer was taken because ws::faster said so
                                err = "prefill: the weight-stationary gate/up declined a layer it was picked for";
                                return false;
                            }
                            mmq::swiglu_quant(m.GU, m.Hq, T * K, !lay.native, m.cs);
                            pt.mark(kPfGemmD, cs);
                            ws::down(wl, m.cs);
                            if (stream_all && group_gather) give_back(consumed);
                        } else if (!stream_all) {
                            size_t staged = 0;
                            pending = 0;
                            // P4-SMALL: the layer's tables from the routed experts' row bounds (absolute, uploaded above), once; every
                            // batch of experts below reads its own experts' tiles out of them (the streamed path's fused::group, from bounds)
                            if (fz_staged && !order.empty()) fused::group_bounds(m.bounds_dev, (int) order.size(), m.GU, m.cs);
                            const bool stream_ahead = stream_ahead_enabled();
                            const size_t lookahead = group_resident ? (size_t) (stage_n - MMQ_GROUP - 1) : STAGE - 1;
                            const size_t max_pending = (size_t) stage_n;
                            for (size_t j = 0; j < order.size(); ++j) {
                                // Resident experts occupy no staging slot. Keep max_pending actual transfers ahead,
                                // rather than positions in the mixed resident/streamed order; when grouped, do not
                                // block on a next-group Stager job (`staged >= j1 && job_of[staged] >= 0`) before the
                                // open group `[j0, j1)` is flushed and launched on `m.cs`.
                                const size_t j1 = group_resident
                                                      ? std::min(order.size(), (j / MMQ_GROUP + 1) * (size_t) MMQ_GROUP)
                                                      : order.size();
                                while (staged < order.size() &&
                                       (stream_ahead ? pending < max_pending : staged <= j + lookahead) &&
                                       (staged < j1 || job_of[staged] < 0)) {
                                    if (!stage_one(staged)) return false;
                                    if (stage_of[staged] >= 0) ++pending;
                                    ++staged;
                                }
                                const int32_t e = order[j];
                                if (stage_of[j] < 0) {
                                    ++stats_.experts_resident;
                                    if (!compute(j, m.cache->device_slot(m.host_res[(size_t) l * m.g->n_expert + e]), -1,
                                                 m.host_res[(size_t) l * m.g->n_expert + e])) return false;
                                } else {
                                    if (!group_resident) {   // grouped: the flush waits once, on the group's last copy
                                        pt.mark(kPfWaitCopy, cs);
                                        strata::rt::stream_wait_event(m.cs, m.copied[stage_of[j]], 0);
                                    }
                                    if (!compute(j, m.stage_dev[stage_of[j]], stage_of[j], -1)) return false;
                                }
                            }
                        } else {
                            // the streamed walk: this layer's entries [k, kend) in id order; an entry the routing did not
                            // pick only gives its slot back
                            size_t k = seq_start[sidx];
                            const size_t kend = seq_start[sidx + 1];
                            {
                            // STRATA_I8_DEFER=1 (opt-in, the int8 expert groups only): a streamed entry the routing did not pick no longer
                            // launches the open int8 group early.  Without it, every such entry while an int8 group holds ring slots runs the
                            // experts gathered so far as a launch of their own (MMQ's flush only gathers, its GEMM still waits for the full
                            // group; the int8 flush IS the launch), so a group of 16 experts is cut into fragments of one or a few experts and
                            // tens of rows - the int8 kernels' least efficient shape.  With it, the entry's own slot gets its event at once and
                            // the hand-back to the stager waits until the group has launched (the flush records the group's slot events; the
                            // walk's `gg_nslots == 0 -> give_back(consumed)` then hands back everything up to here), so no slot of the open group
                            // can be refilled before it is read.  The stager is held back by those entries meanwhile: when the entries not yet
                            // handed back plus a full group would come near the ring, the early launch is kept.
                            static const bool i8_defer = [] { const char* v = std::getenv("STRATA_I8_DEFER"); return v != nullptr && v[0] == '1'; }();
                            auto release_to = [&](int32_t e_stop) {
                                while (k < kend && seq[k].e < e_stop) {
                                    const bool defer = i8_defer && i8_l && gg_nslots > 0 &&
                                                       (k + 1 - given_upto) + (size_t) strata::prefill::i8grp::kGroupMax + 2 < (size_t) m.ring;
                                    if (gg_nslots > 0 && !defer) flush(0);   // the open group's slots get their event first
                                    const int sl = (int) (k % (size_t) m.ring);
                                    strata::rt::event_record(m.used[sl], m.cs);
                                    m.used_of[sl] = sl;
                                    consumed = ++k;
                                    if (!defer) give_back(consumed);
                                }
                            };
                            for (size_t j = 0; j < order.size(); ++j) {
                                const int32_t e = order[j];
                                release_to(e);
                                if (k < kend && seq[k].e == e) {
                                    const int sl = (int) (k % (size_t) m.ring);
                                    wait_issued(k);
                                    if (!group_gather) {
                                        pt.mark(kPfWaitCopy, cs);
                                        wait_copied(k, (size_t) sl);
                                    }
                                    cur_entry = k;
                                    if (!compute(j, m.stage_dev[sl], sl, -1)) return false;
                                    consumed = ++k;
                                    if (!group_gather || gg_nslots == 0) give_back(consumed);   // its group was gathered
                                } else {
                                    const bool r0 = m.host_res && m.cache && m.host_res[(size_t) l * m.g->n_expert + e] >= 0;
                                    const uint8_t* bp = r0 ? m.cache->device_slot(m.host_res[(size_t) l * m.g->n_expert + e])
                                                           : (m.pp && m.pp->peer ? m.pp->peer->slot_ptr(l, e) : nullptr);   // over the cap: P2P
                                    if (bp == nullptr) { err = "prefill: an expert is neither resident, streamed nor on the peer"; return false; }
                                    ++stats_.experts_resident;
                                    if (!compute(j, bp, -1, r0 ? m.host_res[(size_t) l * m.g->n_expert + e] : -1)) return false;
                                    if (group_gather && gg_nslots == 0) give_back(consumed);
                                }
                            }
                            release_to(m.g->n_expert);
                            }
                        }
                    }
                    pt.mark(kPfCombine, cs);
                    if (cpu_fut.valid()) {   // set_cpu_pool: the CPU's rows into Dm's tail, row_sd 1 (s_down is in them)
                        if (cpu_share_env() < 0.0) strata::rt::event_record(m.cpu_ev[1], m.cs);   // after the GPU's expert work
                        if (!cpu_fut.get()) { err = "prefill: a CPU expert has no blob"; return false; }
                        if (cpu_share_env() < 0.0 && n_stream > n_cpu) {
                            m.cpu_pend = true;
                            m.pend_cpu_ms = cpu_ms;
                            m.pend_n_cpu = n_cpu;
                            m.pend_n_gpu = n_stream - n_cpu;
                        }
                        stats_.cpu_share = cpu_share_env() >= 0.0 ? cpu_share_env() : m.cpu_share_now;
                        const int64_t r0c = cpu_at;
                        strata::rt::memcpy_async(m.Dm + (size_t) r0c * N, m.cpu_rows, (size_t) rows_cpu * N * sizeof(float),
                                        strata::rt::CopyHostToDevice, m.cs);
                        if (use_mmq && !fused_l && !fz_staged_l && lay.native && lay.fmt[(size_t) l].tail_off)
                            strata::rt::memcpy_async(m.row_sd + r0c, m.cpu_ones, (size_t) rows_cpu * sizeof(float),
                                            strata::rt::CopyHostToDevice, m.cs);
                        stats_.experts_cpu += n_cpu;
                    } else if (cpu_x_async) {
                        strata::rt::stream_wait_event(m.cs, m.cpu_x_done, 0);
                    }
                    // no reading from a layer the share could not change (nothing taken) or with one-time costs
                    if (cpu_set >= 0 && n_stream > 0 && (!cpu_arm || n_cpu > 0) && !cpu_cold) {
                        strata::rt::event_record(m.cpu_wall[2 * cpu_set + 1], m.cs);
                        m.pend_wall = cpu_arm ? 2 : 1;
                        m.pend_set = cpu_set;
                        m.pend_l = (int) l;
                        m.pend_wall_n = n_stream;
                    }
                    if (peer_now) {   // multi-GPU: the peer's rows are in Dm (or, without P2P, in host memory)
                        if (m.pp->cross_backend) {
                            int pcur = 0;
                            strata::rt::get_device(&pcur);
                            if (pcur != m.pp->dev) strata::rt::set_device(m.pp->dev);
                            strata::rt::event_sync(m.pp->ev_done);
                            if (pcur != m.pp->dev) strata::rt::set_device(pcur);
                            // 跨后端：把 peer 写回其宿主映射区的结果搬到主设备可直接读的映射区。
                            if (m.pp->sums) {
                                if (m.pp->f16) std::memcpy(m.pp->host_sum16_p, m.pp->host_sum16, (size_t) T * N * 2);
                                else std::memcpy(m.pp->host_sum_p, m.pp->host_sum, (size_t) T * N * 4);
                            } else if (!m.pp->p2p) {
                                std::memcpy(m.pp->host_rows_p, m.pp->host_rows, (size_t) m.pp->back_rows * N * 4);
                            }
                        } else {
                            strata::rt::stream_wait_event(m.cs, m.pp->ev_done, 0);
                        }
                        if (!m.pp->p2p && !m.pp->sums)
                            copy_f32_wide(m.Dm + (size_t) m.pp->back_at * N,
                                          m.pp->cross_backend ? m.pp->host_rows_p : m.pp->host_rows,
                                          m.pp->back_rows * N, m.cs);
                    }
                    // K9-C2 (CUDA): when the MoE combine feeds directly into gr_write_norm_rs on the next half, fuse
                    // moe_combine + gr_write_norm_rs [+ next-half HC inject] into one 1-block-per-token kernel (zero bo DRAM
                    // traffic, 100% bit-exact for FP32 Dm). Check eligibility before running standalone moe_combine.
                    static const bool dbg_nan = std::getenv("STRATA_DBG_NAN") != nullptr;
                    const bool row_sd_on = use_mmq && !fused_l && !fz_staged_l && lay.native && lay.fmt[(size_t) l].tail_off;
                    bool combine_deferred = false;
                    if (!combine_deferred) {
                        if (peer_now && m.pp->sums && m.pp->f16)
                            moe_combine_peer16(m.Dm, m.slot_dev, m.w, m.shared, m.sg,
                                               m.pp->cross_backend ? m.pp->host_sum16_p : m.pp->host_sum16,
                                               m.pp->back_at, m.bo, T, m.cs);
                        else if (peer_now && m.pp->sums)
                            moe_combine_peer(m.Dm, m.slot_dev, m.w, m.shared, m.sg,
                                             m.pp->cross_backend ? m.pp->host_sum_p : m.pp->host_sum,
                                             m.pp->back_at, m.bo, T, m.cs);
                        else if (dm16_used && rows_cpu == 0)
                            moe_combine16(reinterpret_cast<const uint16_t*>(m.Dm), m.slot_dev, m.w, m.shared, m.sg, m.bo, T, m.cs);
                        else
                            moe_combine(m.Dm, m.slot_dev, m.w, m.shared, m.sg, m.bo, T, m.cs,
                                        row_sd_on ? m.row_sd : nullptr);   // (fz_staged_l: the fused kernels applied s_down already)
                    }
                    // debug: STRATA_DBG_NAN=1 reports the first layer of a chunk whose MoE produced non-finite values
                    if (dbg_nan) {
                        strata::rt::stream_sync(m.cs);
                        auto bad = [&](const float* d, int64_t n) {
                            std::vector<float> h((size_t) n);
                            strata::rt::memcpy(h.data(), d, (size_t) n * 4, strata::rt::CopyDeviceToHost);
                            int64_t c = 0;
                            for (float v : h) c += !std::isfinite(v);
                            return c;
                        };
                        // (fused: GU and H hold the grouping tables and int8 rows, not floats)
                        // (the CPU's rows, the last rows_cpu of GU and H, are never written by the GPU: not checked)
                        const int64_t gpu_rows = T * K - rows_cpu;
                        const int64_t bgu = fused_l || fz_staged_l || m.group_cap > 0 ? 0 : bad(m.GU, gpu_rows * kFF2),
                                      bdm = dm16_used ? 0 : bad(m.Dm, T * K * N),
                                      bbo = bad(m.bo, T * N), bsh = bad(m.shared, T * N), bsg = bad(m.sg, T), bw = bad(m.w, T * K);
                        const int64_t bh = m.H && !fused_l && !fz_staged_l && m.group_cap == 0 ? bad(m.H, gpu_rows * kFF) : -1;   // (group scratch: the last range's rows)
                        static int64_t reported = -1;
                        if ((bgu || bdm || bbo || bsh || bsg || bw || bh > 0) && reported != stats_.chunks) {
                            reported = stats_.chunks;
                            std::fprintf(stderr, "strata dbg: layer %lld (mmq %d, types %d/%d, %zu experts): non-finite GU %lld "
                                         "H %lld Dm %lld bo %lld of T %lld\n", (long long) l, (int) use_mmq, mmq_gt, mmq_dt,
                                         n_order, (long long) bgu, (long long) bh, (long long) bdm, (long long) bbo,
                                         (long long) T);
                            std::fprintf(stderr, "strata dbg: layer %lld: non-finite shared %lld sg %lld w %lld\n", (long long) l, (long long) bsh, (long long) bsg, (long long) bw);
                        }
                    }
                }
                if (loop_on && strata::kernels::loop_adapter().dual_coda)   // strata_dual_coda_loop_v1: the block's LoRA on its HC-mixed input, added to its output
                    strata::kernels::loop_lora_add_gated(m.mixed, (int) N, m.bo, (int) N, pass, l,
                                                         half == 0 ? strata::kernels::LoopTarget::kAttn : strata::kernels::LoopTarget::kMlp,
                                                         (int) T, m.cs, m.cd_omega);
                pt.mark(kPfHcWrite, cs);   // the write-back (and the next half's norm) on its own line; it used to be charged to the phase before
                // ---- the hyper-connection write of this half; F-2: fused with the next half's norm when nothing else
                // touches R in between (not the stage's last half, not before the PLE block of layer 1, not under a
                // control vector)
                const bool next_exists = (half == 0) || (sidx + 1 < loop_plan.size());
                const int64_t nl = half == 0 ? l : (next_exists ? loop_plan[sidx + 1].layer : LE);
                const bool steered = half == 1 && strata::kernels::cvec().covers(l);
                const bool loop_mat = half == 1 && loop_on && stp.materialize_after;
                const float *cv_dir = nullptr, *cv_s = nullptr;
                const int* cv_on = nullptr;
                const bool cv_fused = steered && !loop_mat && cvec_fuse() && !gr_unfused() && next_exists &&
                                      !(nl == 1 && ple_on) &&
                                      strata::kernels::cvec().n_embd == N && strata::kernels::cvec().hc == HC &&
                                      strata::kernels::cvec_tables(&cv_dir, &cv_s, &cv_on);
                const bool fuse = !gr_unfused() && !loop_mat && next_exists && !(half == 1 && nl == 1 && ple_on) && (!steered || cv_fused);
                const core::WeightRef* wnn = nullptr;
                if (fuse) {
                    const core::LayerView vn(*m.wt, nl);
                    wnn = need(vn, half == 0 ? "hc_ffn_norm.weight" : "hc_attn_norm.weight", err);
                    if (!wnn) return false;
                }
                if (wnn && cv_fused) {
                    // STRATA_CVEC_FUSE_CHECK=N: on the first N fused writes, also run the three-kernel path on a copy
                    // of R and report whether R, the row scales and the BF16 image are bit-identical
                    static int checks = [] { const char* e = std::getenv("STRATA_CVEC_FUSE_CHECK"); return e ? std::atoi(e) : 0; }();
                    if (checks > 0) {
                        --checks;
                        float *Rc = nullptr, *rc = nullptr;
                        uint16_t* xc = nullptr;
                        strata::rt::malloc(&Rc, (size_t) T * D * 4); strata::rt::malloc(&rc, (size_t) T * HC * 4);
                        strata::rt::malloc(&xc, (size_t) T * D * 2);
                        strata::rt::memcpy_async(Rc, m.R, (size_t) T * D * 4, strata::rt::CopyDeviceToDevice, m.cs);
                        gr_write(Rc, m.bo, inj_cur, HC, T, m.cs);
                        strata::kernels::cvec_apply(Rc, l, T, D, nullptr, 0, nullptr, 0, false, m.cs);
                        gr_norm_rs(Rc, (const float*) wnn->data, EPS, rc, xc, T, m.cs, nullptr, D, xf16);
                        gr_write_cvec_norm_rs(m.R, m.bo, inj_cur, HC, cv_dir + l * N, cv_s + l, cv_on,
                                              strata::kernels::cvec().mode, (const float*) wnn->data, EPS, m.grs,
                                              m.xn16, T, m.cs, m.xn16_lo, ldx, xf16);
                        std::vector<float> a((size_t) T * D), b((size_t) T * D), ra((size_t) T * HC), rb((size_t) T * HC);
                        std::vector<uint16_t> xa((size_t) T * D), xb((size_t) T * D);
                        strata::rt::memcpy_async(a.data(), m.R, a.size() * 4, strata::rt::CopyDeviceToHost, m.cs);
                        strata::rt::memcpy_async(b.data(), Rc, b.size() * 4, strata::rt::CopyDeviceToHost, m.cs);
                        strata::rt::memcpy_async(ra.data(), m.grs, ra.size() * 4, strata::rt::CopyDeviceToHost, m.cs);
                        strata::rt::memcpy_async(rb.data(), rc, rb.size() * 4, strata::rt::CopyDeviceToHost, m.cs);
                        strata::rt::memcpy_async(xa.data(), m.xn16, xa.size() * 2, strata::rt::CopyDeviceToHost, m.cs);
                        strata::rt::memcpy_async(xb.data(), xc, xb.size() * 2, strata::rt::CopyDeviceToHost, m.cs);
                        strata::rt::stream_sync(m.cs);
                        strata::rt::free(Rc); strata::rt::free(rc); strata::rt::free(xc);
                        std::fprintf(stderr, "strata: STRATA_CVEC_FUSE_CHECK layer %lld T %lld: R %s, rs %s, xn16 %s\n",
                                     (long long) l, (long long) T,
                                     std::memcmp(a.data(), b.data(), a.size() * 4) ? "DIFFERS" : "identical",
                                     std::memcmp(ra.data(), rb.data(), ra.size() * 4) ? "DIFFERS" : "identical",
                                     std::memcmp(xa.data(), xb.data(), xa.size() * 2) ? "DIFFERS" : "identical");
                    } else
                    gr_write_cvec_norm_rs(m.R, m.bo, inj_cur, HC, cv_dir + l * N, cv_s + l, cv_on,
                                          strata::kernels::cvec().mode, (const float*) wnn->data, EPS, m.grs, m.xn16,
                                          T, m.cs, m.xn16_lo, ldx, xf16);
                    normed = true;
                } else if (wnn) {
                    bool wrote = false;
                    if (!wrote) {
                        gr_write_norm_rs(use_r16 ? reinterpret_cast<float*>(m.Rb16) : m.R, m.bo, inj_cur, HC, (const float*) wnn->data, EPS, m.grs, m.xn16, T, m.cs,
                                         m.xn16_lo, ldx, xf16, use_r16);
                    }
                    normed = true;
                } else {
                    if (use_r16) gr_write_rb16(m.Rb16, m.bo, inj_cur, HC, T, m.cs);
                    else gr_write(m.R, m.bo, inj_cur, HC, T, m.cs);
                }
                if (steered && !cv_fused)   // --control-vector-scaled
                    strata::kernels::cvec_apply(m.R, l, T, D, nullptr, 0, nullptr, 0, false, m.cs);
                if (loop_mat) {
                    if (stp.save_anchor_after) {
                        strata::rt::memcpy_async(m.R_anchor, m.R, (size_t) T * D * sizeof(float), strata::rt::CopyDeviceToDevice, m.cs);
                    }
                    if (stp.save_mprev_after) {
                        if (pass == 0 && eff_cd_omega != 0.0f && m.R_m0 != nullptr && m.R_m0 != m.R_mprev) {
                            strata::rt::memcpy_async(m.R_m0, m.R, (size_t) T * D * sizeof(float), strata::rt::CopyDeviceToDevice, m.cs);
                        }
                        if (pass == la_pf.num_passes - 1 && eff_cd_omega != 0.0f && m.R_m0 != nullptr) {
                            strata::kernels::loop_cd_hidden_per_tok(m.R, m.R_m0, m.R, m.cd_omega, (int) T, m.cs);
                        }
                        strata::rt::memcpy_async(m.R_mprev, m.R, (size_t) T * D * sizeof(float), strata::rt::CopyDeviceToDevice, m.cs);
                    }
                }
                if (half == 1 && !tap_block_ && tap_rows > 0 && tap_slot[(size_t) l] >= 0 &&   // DFlash2: this layer's completed output, mean of the streams
                    strata::kernels::loop_tap_pass(stp, la_pf, loop_bypass_))   // (a looped core: its final pass)
                {
                    {
                    if (use_r16) r16_to_f32(m.Rb16 + (size_t) tap_t0 * D, m.R + (size_t) tap_t0 * D, tap_rows * D, m.cs);
                    strata::kernels::df2_tap_rows(m.R + (size_t) tap_t0 * D, tap_dev_ + (size_t) tap_slot[(size_t) l] * N, (int64_t) tap_local_.size() * N, N,
                                                  (int) HC, (int) tap_rows, m.cs);
                    }
                }
            }
        }
        if (use_r16) r16_to_f32(m.Rb16, m.R, T * D, m.cs);
        if (!ple_land()) return false;   // a stage that ends before layer 1: the rows land anyway, the next gather starts
        if (issuer.joinable()) {
            issuer.join();
            stats_.ms_experts_host += iss_ms;
            stats_.experts_streamed += iss_streamed;
            stats_.experts_dma += iss_dma;
            if (rs_on && std::getenv("STRATA_TRACE")) {
                std::fprintf(stderr, "strata trace: routed stream: chunk from token %lld (%lld tokens): %lld of %zu ring entries "
                                     "copied, %zu dropped (no token routes to them), depth %d\n", (long long) p0, (long long) T,
                             (long long) iss_streamed, seq.size(), rs_dropped, rs_depth);
                std::fflush(stderr);
            }
            if (copy_wait_dedupe && pt.on)
                std::fprintf(stderr, "strata prefill copies: %lld slot waits, %lld skipped as the same release event\n",
                             (long long) iss_waits, (long long) iss_dedup);
        }
        if (cyc_vis_ == nullptr || cyc_vis_->owner_first) stats_.tokens += T;
        core::progress_at("reading the prompt (batched): finishing the chunk from token", p0);
        pt.mark(kPfStart, cs);
        if (cyc_vis_ != nullptr && !cyc_vis_->head) {
            // a cyclic split's visit before the final one: its rows (and the m_prev it relays) to its hand-off, which
            // the next visit's stage reads once this returns (run_cyclic); the stage's taps and its checkpoint part
            // after its last visit of the chunk
            bool ok = strata::rt::memcpy_async(cyc_out_, m.R, (size_t) T * D * 4, strata::rt::CopyDeviceToHost, m.cs) == strata::rt::Ok;
            if (ok && cyc_mprev_out_ != nullptr)
                ok = strata::rt::memcpy_async(cyc_mprev_out_, m.R_mprev, (size_t) T * D * 4, strata::rt::CopyDeviceToHost, m.cs) == strata::rt::Ok;
            if (!ok || strata::rt::stream_sync(m.cs) != strata::rt::Ok) {
                err = std::string("prefill: the cyclic layer split's hand-off: ") + strata::rt::error_string(strata::rt::last_error());
                return false;
            }
            if (cyc_vis_->owner_last) {
                if (tap_rows > 0 && on_taps && !on_taps(tap_dev_, tap_rows, p0 + tap_t0, err)) return false;
                if (on_stage_chunk && !on_stage_chunk(p0 + T, err)) return false;
            }
            continue;
        }
        if (next_ != nullptr) {
            // The current hand-off slot was used two chunks ago.
            float* h = m.hand[hand_buf_];
            const int hp = m.hand_pieces;
            bool p2p_stage = false;
            if (hp == 0 && detail::mmq_tier_sort_requested() && next_->impl_ != nullptr && next_->impl_->device != m.device &&
                next_->impl_->R != nullptr && T <= next_->impl_->T) {
                int can01 = 0, can10 = 0;
                if (strata::rt::device_can_access_peer(&can01, m.device, next_->impl_->device) == strata::rt::Ok &&
                    strata::rt::device_can_access_peer(&can10, next_->impl_->device, m.device) == strata::rt::Ok && can01 && can10) {
                    int prevd = 0;
                    strata::rt::get_device(&prevd);
                    strata::rt::set_device(m.device);
                    strata::rt::Error pe0 = strata::rt::device_enable_peer(next_->impl_->device, 0);
                    if (pe0 == strata::rt::ErrorPeerAccessAlreadyEnabled) strata::rt::last_error();
                    strata::rt::set_device(next_->impl_->device);
                    strata::rt::Error pe1 = strata::rt::device_enable_peer(m.device, 0);
                    if (pe1 == strata::rt::ErrorPeerAccessAlreadyEnabled) strata::rt::last_error();
                    strata::rt::set_device(prevd);
                    p2p_stage = (pe0 == strata::rt::Ok || pe0 == strata::rt::ErrorPeerAccessAlreadyEnabled) &&
                                (pe1 == strata::rt::Ok || pe1 == strata::rt::ErrorPeerAccessAlreadyEnabled);
                }
            }
            if (hp > 0) {
                // STRATA_HANDOFF_PIPE: the pieces' downloads stay queued; the host waits for the chunk's work only (the
                // state on_stage_chunk saves, the error check), the next stage's uploads wait on the pieces' events
                bool ok = strata::rt::event_record(m.hand_done[hand_buf_], m.cs) == strata::rt::Ok;
                for (int i = 0; ok && i < hp; ++i) {
                    int64_t r0 = 0, nr = 0;
                    handoff_piece(T, hp, i, r0, nr);
                    if (nr > 0)
                        ok = strata::rt::memcpy_async(h + (size_t) r0 * D, m.R + (size_t) r0 * D, (size_t) nr * D * 4,
                                             strata::rt::CopyDeviceToHost, m.cs) == strata::rt::Ok;
                    ok = ok && strata::rt::event_record(m.hand_ev[hand_buf_][i], m.cs) == strata::rt::Ok;
                }
                if (!ok || strata::rt::event_sync(m.hand_done[hand_buf_]) != strata::rt::Ok) {
                    err = std::string("prefill: the layer split's hand-off: ") + strata::rt::error_string(strata::rt::last_error());
                    return false;
                }
            } else if (p2p_stage) {
                if (on_stage_chunk && strata::rt::stream_sync(m.cs) != strata::rt::Ok) {
                    err = std::string("prefill: the layer split's P2P hand-off sync: ") + strata::rt::error_string(strata::rt::last_error());
                    return false;
                }
            } else if (strata::rt::memcpy_async(h, m.R, (size_t) T * D * 4, strata::rt::CopyDeviceToHost, m.cs) != strata::rt::Ok ||
                       strata::rt::stream_sync(m.cs) != strata::rt::Ok) {
                err = std::string("prefill: the layer split's hand-off: ") + strata::rt::error_string(strata::rt::last_error());
                return false;
            }
            // Deliver this stage's prompt taps before handing off the chunk.
            // The drafter's landing waits for every stage that supplies taps.
            if (tap_rows > 0 && on_taps) {
                if (const strata::rt::Error status = strata::rt::stream_sync(m.cs); status != strata::rt::Ok) {
                    err = std::string("prefill: DFlash2 prompt taps: ") + strata::rt::error_string(status);
                    return false;
                }
                if (!on_taps(tap_dev_, tap_rows, p0 + tap_t0, err)) return false;
            }
            // Wait only for the DIRECT successor's previous chunk. That successor
            // may already have forwarded its older chunk to later GPUs.
            if (on_stage_chunk && !on_stage_chunk(p0 + T, err)) return false;
            if (next_run_.valid() && !next_run_.get()) { err = next_err_; return false; }
            next_err_.clear();
            if (p2p_stage) {
                if (!m.p2p_ev && strata::rt::event_create_with_flags(&m.p2p_ev, strata::rt::EventDisableTiming) != strata::rt::Ok) {
                    err = std::string("prefill: the layer split's P2P hand-off event: ") + strata::rt::error_string(strata::rt::last_error());
                    return false;
                }
                if (strata::rt::memcpy_peer_async(next_->impl_->R, next_->impl_->device, m.R, m.device, (size_t) T * D * 4, m.cs) != strata::rt::Ok ||
                    strata::rt::event_record(m.p2p_ev, m.cs) != strata::rt::Ok) {
                    err = std::string("prefill: the layer split's P2P hand-off copy: ") + strata::rt::error_string(strata::rt::last_error());
                    return false;
                }
                next_->hand_in_ = next_->impl_->R;
            } else {
                next_->hand_in_ = h;
            }
            next_->hand_ev_ = hp > 0 ? static_cast<const void*>(m.hand_ev[hand_buf_])
                                     : (p2p_stage ? static_cast<const void*>(&m.p2p_ev) : nullptr);
            next_->hand_pieces_ = hp;
            next_->single_chunk_ = single_chunk;
            next_->pipe_chunked_ = pipe_chunked;
            next_->loop_cd_in_thinking_ = chunk_think_before;
            if (handoff_pipe_worker()) {
                if (!m.hand_worker) m.hand_worker = std::make_unique<HandWorker>();
                next_run_ = m.hand_worker->submit(std::packaged_task<bool()>([this, tokens, c0, T, p0] {
                    const bool r = next_->run_impl(tokens + c0, T, p0, next_err_);
                    (void) strata::rt::last_error();   // clear what a thread's end cleared (std::async)
                    return r;
                }));
            } else
            next_run_ = std::async(std::launch::async, [this, tokens, c0, T, p0] {
                strata::aux_cpus::pin_current_thread();
                return next_->run_impl(tokens + c0, T, p0, next_err_);
            });
            hand_buf_ ^= 1;
            continue;   // the last stage reports the chunk (on_chunk)
        }
        if (i8_count_on()) {   // STRATA_I8_COUNT=1: this chunk's entries by path (the counters restart for the next chunk)
            I8Count& c = i8_count();
            std::fprintf(stderr, "strata i8-count: chunk of %lld tokens: %lld layers reached the group walk, %lld on native_expert_i8; routed entries %lld, on native_expert_i8 %lld (%.2f %%), "
                                 "elsewhere in the walk %lld; i8 groups %lld; smallest group average seen %lld entries; few-rows route (grouped kernels, counted in the int8 ones): %lld layers, %lld entries\n",
                         (long long) T, (long long) c.layers, (long long) c.layers_i8, (long long) c.ent, (long long) c.ent_i8, c.ent > 0 ? 100.0 * (double) c.ent_i8 / (double) c.ent : 0.0,
                         (long long) (c.ent - c.ent_i8), (long long) c.groups_i8, (long long) (c.min_avg == INT64_MAX ? -1 : c.min_avg), (long long) c.layers_few,
                         (long long) c.ent_few);
            c = I8Count{};
        }
        if (const char* dump = std::getenv("STRATA_PREFILL_DUMP_R")) {   // debug: the final residuals, every 64th
            strata::rt::stream_sync(m.cs);                                  // position (A/B quality of this path)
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
        if (const char* dump = std::getenv("STRATA_PREFILL_DUMP_R_ALL")) {
            // S25 (draft-layer distillation data, opt-in): every position's final multi-stream residual as BF16
            // (round-to-nearest-even), rows in position order, appended across chunks and requests: [n][hc*n_embd]
            strata::rt::stream_sync(m.cs);
            if (std::FILE* f = std::fopen(dump, "ab")) {
                constexpr int64_t kRows = 512;
                std::vector<float> rows((size_t) (kRows * D));
                std::vector<uint16_t> out((size_t) (kRows * D));
                for (int64_t t0 = 0; t0 < T; t0 += kRows) {
                    const int64_t nr = std::min<int64_t>(kRows, T - t0);
                    strata::rt::memcpy(rows.data(), m.R + t0 * D, (size_t) (nr * D) * 4, strata::rt::CopyDeviceToHost);
                    for (int64_t i = 0; i < nr * D; ++i) {
                        uint32_t u;
                        std::memcpy(&u, &rows[(size_t) i], 4);
                        if ((u & 0x7fffffffu) > 0x7f800000u) {      // a NaN stays a quiet NaN (bf16_bits.hpp)
                            out[(size_t) i] = (uint16_t) ((u >> 16) | 64u);
                            continue;
                        }
                        u += 0x7fffu + ((u >> 16) & 1u);
                        out[(size_t) i] = (uint16_t) (u >> 16);
                    }
                    std::fwrite(out.data(), 2, (size_t) (nr * D), f);
                }
                std::fclose(f);
            }
        }
        if ((tap_rows > 0 && on_taps) || (land_rows > 0 && on_landmark_taps)) {
            if (strata::rt::stream_sync(m.cs) != strata::rt::Ok) { err = std::string("prefill: ") + strata::rt::error_string(strata::rt::last_error()); return false; }
            if (land_rows > 0 && on_landmark_taps && !on_landmark_taps(tap_land_dev_, land_rows, p0 + land_t0, tap_land_stride_, err)) return false;
            if (tap_rows > 0 && on_taps && !on_taps(tap_dev_, tap_rows, p0 + tap_t0, err)) return false;
        }
        if (on_chunk || on_stage_chunk) {
            const auto toc = Clock::now();
            if (strata::rt::stream_sync(m.cs) != strata::rt::Ok) {
                err = std::string("prefill: ") + strata::rt::error_string(strata::rt::last_error());
                return false;
            }
            const auto toc2 = Clock::now();
            if (on_stage_chunk && !on_stage_chunk(p0 + T, err)) return false;
            if (on_chunk && !on_chunk(m.R, T, p0, err)) return false;
            host_sync_ms += std::chrono::duration<double, std::milli>(toc2 - toc).count();
            host_chunk_ms += ms_since(toc2);
        }
    }
    // Do not drain the successor here. This is the overlap: an intermediate
    // stage can return while later GPUs are still processing the previous chunk.
    if (cyc_vis_ == nullptr || cyc_vis_->owner_first) {   // (a cyclic stage's later visits read the same tokens again)
        ss.ple_prev[0] = prev[0];
        ss.ple_prev[1] = prev[1];
    }
    if (std::getenv("STRATA_DBG_NAN") != nullptr) {   // debug: the state the prompt leaves for the token path
        strata::rt::stream_sync(m.cs);
        auto bad = [&](const float* d, int64_t n) {
            std::vector<float> h((size_t) n);
            strata::rt::memcpy(h.data(), d, (size_t) n * 4, strata::rt::CopyDeviceToHost);
            int64_t c = 0;
            double mx = 0;
            for (float v : h) { c += !std::isfinite(v); if (std::isfinite(v)) mx = std::max(mx, (double) std::fabs(v)); }
            std::fprintf(stderr, " %lld non-finite (max |x| %.3g)", (long long) c, mx);
        };
        const int64_t last = (n - 1) % C;
        std::fprintf(stderr, "strata dbg: prompt end: last residual row");
        bad(m.R + last * D, D);
        if (ss.ple.ready()) { std::fprintf(stderr, "; PLE history"); bad(ss.ple.hist, (int64_t) strata::kernels::NG_HIST * strata::kernels::NG_HC_DIM); }
        std::fprintf(stderr, "; GDN state 0");
        bad(ss.gdn_state, 64 * 1024);
        std::fprintf(stderr, "\n");
    }
    if (strata::rt::stream_sync(m.cs) != strata::rt::Ok) {
        err = std::string("prefill: ") + strata::rt::error_string(strata::rt::last_error());
        return false;
    }
    // (PR #121) an expert copy that failed on the copy stream surfaces here, not in the next request
    if (const strata::rt::Error cst = strata::rt::stream_sync(m.copy); cst != strata::rt::Ok) {
        err = std::string("prefill: expert copy stream: ") + strata::rt::error_string(cst);
        return false;
    }
    if (kv_prefetch) {
        if (const strata::rt::Error cst = strata::rt::stream_sync(m.kv_copy); cst != strata::rt::Ok) {
            err = std::string("prefill: KV prefetch stream: ") + strata::rt::error_string(cst);
            return false;
        }
        std::fprintf(stderr, "strata KV prefetch: %lld layer prefixes, single existing staging pool\n",
                     (long long) kv_prefetches);
    }
    stats_.ms_total += ms_since(t_start);
    if (strata::kernels::qsa_two_pass_on()) {   // STRATA_SELECT_TWO_PASS: what the two-pass scorer did in this prompt
        namespace tp = strata::kernels::two_pass;
        unsigned long long c[tp::kStatCount] = {};
        if (strata::kernels::qsa_two_pass_stats(c, true, m.cs) && c[tp::kStCalls] > 0) {
            const unsigned long long sparse = c[tp::kStQueries], kept = sparse - c[tp::kStFull];
            const int f16_m = strata::kernels::qsa_two_pass_f16_mode();
            const char* tp_mode = f16_m == 2 ? "single-pass FP16 v2+topk (STRATA_SELECT_F16_EXACT=2)"
                                  : f16_m == 3 ? "single-pass FP16 v2-scorer (STRATA_SELECT_F16_EXACT=3)"
                                  : f16_m == 1 ? "single-pass FP16 (STRATA_SELECT_F16_EXACT=1)"
                                               : "single-pass TF32";
            std::fprintf(stderr, "strata prefill: two-pass QSA select: %llu calls, %llu queries (%llu blocks) in %s, "
                                 "%llu blocks again in 3xTF32 (%.1f per query, max %llu), %llu queries flagged (%llu "
                                 "16-query tiles in full), %llu selecting every cell; candidates %.0f per query (max %llu)\n",
                         c[tp::kStCalls], sparse, c[tp::kStBlocks], tp_mode, c[tp::kStBand],
                         kept ? (double) c[tp::kStBand] / kept : 0.0, c[tp::kStBandMax], c[tp::kStFull],
                         c[tp::kStFullTiles], c[tp::kStIdentity], kept ? (double) c[tp::kStCand] / kept : 0.0,
                         c[tp::kStCandMax]);
            if (c[tp::kChkQueries] > 0) {
                const uint32_t rb = (uint32_t) c[tp::kChkRatioMax];
                float ratio = 0.0f;
                std::memcpy(&ratio, &rb, 4);
                std::fprintf(stderr, "strata prefill: two-pass check: %llu queries, %llu with ids not the 3xTF32 scorer's (%llu ids); "
                                     "scored again: %llu of %llu blocks not the 3xTF32 score bit for bit; kept: %llu of %llu "
                                     "single-pass scores outside the bound, the largest |S1 - S3| / bound %.4g\n",
                             c[tp::kChkQueries], c[tp::kChkIdQueries], c[tp::kChkIdEntries], c[tp::kChkRescoredDiff],
                             c[tp::kChkRescored], c[tp::kChkKeptOut], c[tp::kChkKept], (double) ratio);
            }
        }
    }
    {
        static const bool f16_range = std::getenv("STRATA_F16_RANGE") != nullptr;
        float xm = 0.0f, wy[2] = {0.0f, 0.0f}; unsigned long long xo = 0, wyo[2] = {0, 0};
        if (f16_range && f16_range_read(xm, xo, true) && gemm_f16_range_read(wy, wyo, true))
            std::fprintf(stderr, "strata f16 range: %lld tokens: activation images max |x| %.1f (%llu beyond 65504 or NaN), "
                                 "BF16 weights max |w| %.3f (%llu), FP16 GEMM outputs max |y| %.1f (%llu not finite)\n",
                         (long long) n, xm, xo, wy[0], wyo[0], wy[1], wyo[1]);
    }
    if (pt.on) {
        pt.fold();
        double total = 0.0;
        for (double v : pt.ms) total += v;
        std::string line;
        char b[96];
        for (int i = 0; i < kPfCount; ++i) {
            if (pt.ms[i] <= 0.0) continue;
            std::snprintf(b, sizeof b, " %s %.0f (%.1f%%)", kPfNames[i], pt.ms[i], total > 0 ? 100.0 * pt.ms[i] / total : 0.0);
            line += b;
        }
        std::fprintf(stderr, "strata prefill timing: %lld tokens, GPU timeline %.0f ms, wall %.0f ms, host staging %.0f ms:%s\n",
                     (long long) n, total, ms_since(t_start), stats_.ms_experts_host, line.c_str());
        std::fprintf(stderr, "strata prefill timing: host: chunk setup (PLE rows, the expert stream plan) %.0f ms, "
                             "waiting for each chunk %.0f ms, after each chunk (the draft layer, progress) %.0f ms, "
                             "PLE %.0f ms\n", host_setup_ms, host_sync_ms, host_chunk_ms, stats_.ms_ple);
        if (pe.on) {
            int pd = 0; strata::rt::get_device(&pd); strata::rt::set_device(pe.dev); strata::rt::stream_sync(m.pp->s); pe.fold(); strata::rt::set_device(pd);
            std::string pl;
            for (int i = 0; i < kPeCount; ++i) {
                std::snprintf(b, sizeof b, " %s %.0f", kPeNames[i], pe.ms[i]);
                pl += b;
            }
            std::fprintf(stderr, "strata prefill timing (peer GPU, ms):%s; MoE layers %lld, rows/layer %.0f of %lld cap, experts/layer %.0f, "
                                 "over the cap %lld\n", pl.c_str(), (long long) m.pp->layers,
                         m.pp->layers ? (double) m.pp->rows / m.pp->layers : 0.0, (long long) m.pp->cap_rows,
                         m.pp->layers ? (double) m.pp->experts / m.pp->layers : 0.0, (long long) m.pp->over_cap);
            if (m.pp->ps_frac > 0.0)
                std::fprintf(stderr, "strata prefill timing: peer-streamed experts %lld (%.0f per MoE layer)\n",
                             (long long) m.pp->ps_experts, m.pp->layers ? (double) m.pp->ps_experts / m.pp->layers : 0.0);
        }
    }
    if (kva_run || kva.capture) {
        const char* mode = kva.skip == KvaConfig::Skip::Moe ? "moe-skip"
                         : kva.mode == KvaConfig::Mode::Oracle ? "oracle"
                         : kva.mode == KvaConfig::Mode::Linear ? "linear" : "identity";
        const char* only = kva.only == KvaConfig::Only::Gdn ? ", gdn layers only"
                         : kva.only == KvaConfig::Only::Qsa ? ", qsa layers only" : "";
        std::fprintf(stderr, "strata prefill: KVA %s: split %lld, suffix %lld, approximated %lld of %lld positions "
                             "in %lld of %lld chunks, mode %s%s%s\n",
                     kva_run ? "on" : "off (capture)", (long long) kva_split, (long long) kva_suffix,
                     (long long) kva_positions, (long long) n, (long long) kva_chunks,
                     (long long) (n > 0 && m.T > 0 ? (n + m.T - 1) / m.T : 0), mode, only,
                     kva.capture ? ", capturing the late layers' inputs" : "");
        if (kva_positions > 0) {
            // What a later turn does with this state (serve): it continues from the live session or a checkpoint of
            // it and reads only the new tokens, exactly, over the cells this read left; nothing is approximated twice.
            // The answer quality of those turns is that of this read.  STRATA_KVA=0 reads exactly.
            static std::atomic<bool> said{false};
            if (!said.exchange(true))
                std::fprintf(stderr, "strata prefill: KVA: the late layers (%lld and up) hold approximated cells for "
                                     "the first %lld positions of this prompt; a follow-up turn that continues from "
                                     "this state reads its new tokens exactly on top of them (nothing is approximated "
                                     "twice); STRATA_KVA=0 reads every prompt exactly\n",
                             (long long) kva_split, (long long) kva_positions);
        }
    } else if (kva.on && (kva.explicit_on || (n >= kva.min_prompt && !kva_routine && kva_eng.blocked.empty()))) {
        // KVA-8 (observability): a run that was configured for KVA but fell back completely must say so and why,
        // or an operator cannot tell it apart from a run where the feature was never asked for.  (KVA only runs
        // when STRATA_KVA=1 asked for it, so every reason is worth a line.)
        if (kva_why_not == kKvaShapeReason)
            std::fprintf(stderr, "strata prefill: KVA configured but NOT applied: this model's shape (%lld layers, %lld experts) "
                                 "is not one KVA was measured on (STRATA_KVA_ANY_MODEL=1 allows it)\n",
                         (long long) g.n_layers, (long long) g.n_expert);
        else
            std::fprintf(stderr, "strata prefill: KVA configured but NOT applied: %s (prompt %lld positions, "
                                 "min_prompt %lld, suffix %lld, split %lld)\n",
                         kva_why_not != nullptr ? kva_why_not : "not applicable", (long long) n, (long long) kva.min_prompt,
                         (long long) kva_suffix, (long long) kva_split);
    }
    if (std::getenv("STRATA_STATE_HASH_GDN") != nullptr) {   // debug: the GDN states as the prompt path leaves them
        strata::rt::stream_sync(m.cs);
        std::vector<uint8_t> b((size_t) gdn_floats * 4);
        std::string line;
        char h[8];
        for (int64_t i = 0; i < ss.gdn_alloc; ++i) {
            strata::rt::memcpy(b.data(), ss.gdn_state + (size_t) i * gdn_floats, b.size(), strata::rt::CopyDeviceToHost);
            uint64_t x = 1469598103934665603ull;
            for (uint8_t c : b) x = (x ^ c) * 1099511628211ull;
            std::snprintf(h, sizeof(h), "%04llx ", (unsigned long long) (x & 0xffff));
            line += h;
        }
        std::fprintf(stderr, "strata prefill: GDN_HASH %s\n", line.c_str());
    }
    return true;
}


}  // namespace strata::prefill
