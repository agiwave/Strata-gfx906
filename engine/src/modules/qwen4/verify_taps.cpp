// src/core/verify_taps.cpp - Verifier 的 tap 采集/转发/落盘（从 verify.cpp 拆出）。
#include "strata/core/verify.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/p2p_safe.hpp"
#include "strata/core/tap_plan.hpp"
#include "strata/platform/runtime.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace strata::core {

bool Verifier::gather_taps_host(float* dst, int row0, int rows, std::string& err) {
    const int64_t N = g_->n_embd;
    const int nt_all = tap_total();
    for (Verifier* v = this; v != nullptr; v = v->next_) {
        if (!v->tap_layers_.empty() && v->tap_on_) {
            const OnDevice on_stage(v->device_);
            if (v->tap_cs_ == nullptr &&
                (!((v->green_ != nullptr && v->green_->active()) ? v->green_->create_decode_stream(&v->tap_cs_, 0) : (strata::rt::stream_create(&v->tap_cs_, strata::rt::StreamNonBlocking) == strata::rt::Ok)) ||
                 strata::rt::event_create_with_flags(&v->tap_ev_, strata::rt::EventDisableTiming) != strata::rt::Ok)) {
                err = "verify: the tap gather stream could not be created";
                return false;
            }
            int slot0 = strata::core::tap_plan::slot0(tap_req_, tap_block_ ? strata::core::tap_plan::Style::BlockInput : strata::core::tap_plan::Style::Output,
                                                      (int) v->lb_, (int) g_->n_layers);
            const int64_t nv = (int64_t) v->tap_layers_.size();
            for (int r = 0; r < rows; ++r) {
                const strata::rt::Error ce = strata::rt::memcpy_async(dst + ((size_t) r * (size_t) nt_all + (size_t) slot0) * (size_t) N,
                                                       v->tap_dev_ + (size_t) (row0 + r) * (size_t) (nv * N), (size_t) (nv * N) * 4,
                                                       strata::rt::CopyDeviceToHost, v->tap_cs_);
                if (ce != strata::rt::Ok) { err = std::string("verify: the tap gather to the host: ") + strata::rt::error_string(ce); return false; }
            }
            if (strata::rt::stream_sync(v->tap_cs_) != strata::rt::Ok) { err = "verify: the tap gather to the host did not finish"; return false; }
        }
        if (v->le_ >= g_->n_layers) break;
    }
    return true;
}

void Verifier::set_split_tap_forward(float* landing, int landing_device) {
    tap_fwd_landing_ = landing;
    tap_fwd_dev_ = landing_device;
    tap_fwd_rows_ = 0;
    if (next_ != nullptr) next_->set_split_tap_forward(landing, landing_device);
}

void Verifier::forward_stage_taps(int rows, bool wait_cs) {
    tap_fwd_rows_ = 0;
    if (tap_fwd_landing_ == nullptr || !tap_on_ || tap_layers_.empty() || device_ == tap_fwd_dev_ || batch_rec_ || rows <= 0) return;
    if (!strata::core::p2p_topology_safe(device_, tap_fwd_dev_)) return;   // defer to host-staged gather_taps under strict IOMMU / PHB
    const OnDevice on_stage(device_);
    if (tap_cs_ == nullptr &&
        (strata::rt::stream_create(&tap_cs_, strata::rt::StreamNonBlocking) != strata::rt::Ok ||
         strata::rt::event_create_with_flags(&tap_ev_, strata::rt::EventDisableTiming) != strata::rt::Ok)) {
        (void) strata::rt::last_error();
        return;
    }
    if (wait_cs) {
        if (tap_ready_ev_ == nullptr && strata::rt::event_create_with_flags(&tap_ready_ev_, strata::rt::EventDisableTiming) != strata::rt::Ok) {
            (void) strata::rt::last_error();
            return;
        }
        if (strata::rt::event_record(tap_ready_ev_, cs_) != strata::rt::Ok || strata::rt::stream_wait_event(tap_cs_, tap_ready_ev_, 0) != strata::rt::Ok) {
            (void) strata::rt::last_error();
            return;
        }
    }
    const int64_t N = g_->n_embd;
    const int nt_all = tap_total();
    const int slot0 = strata::core::tap_plan::slot0(tap_req_, tap_block_ ? strata::core::tap_plan::Style::BlockInput : strata::core::tap_plan::Style::Output,
                                                    (int) lb_, (int) g_->n_layers);
    const int64_t nv = (int64_t) tap_layers_.size();
    for (int r = 0; r < rows; ++r) {
        const float* src = tap_dev_ + (size_t) r * (size_t) (nv * N);
        float* dst = tap_fwd_landing_ + ((size_t) r * (size_t) nt_all + (size_t) slot0) * (size_t) N;
        if (strata::rt::memcpy_peer_async(dst, tap_fwd_dev_, src, device_, (size_t) (nv * N) * 4, tap_cs_) != strata::rt::Ok) {
            (void) strata::rt::last_error();
            return;
        }
    }
    if (strata::rt::event_record(tap_ev_, tap_cs_) != strata::rt::Ok) {
        (void) strata::rt::last_error();
        return;
    }
    tap_fwd_rows_ = rows;
}

bool Verifier::gather_taps(float* landing, int landing_device, int row0, int rows, int dst_row0, strata::rt::Stream wait_stream, std::string& err) {
    const int64_t N = g_->n_embd;
    const int nt_all = tap_total();
    for (Verifier* v = this; v != nullptr; v = v->next_) {
        if (!v->tap_layers_.empty() && v->tap_on_) {
            const bool eager_hit = v->tap_fwd_landing_ == landing && v->tap_fwd_dev_ == landing_device &&
                                   row0 == 0 && dst_row0 == 0 && rows <= v->tap_fwd_rows_ && v->tap_ev_ != nullptr;
            v->tap_fwd_rows_ = 0;
            if (eager_hit) {
                const OnDevice on_dst(landing_device);
                if (strata::rt::stream_wait_event(wait_stream, v->tap_ev_, 0) != strata::rt::Ok) {
                    err = "verify: the drafter stream cannot wait on an eagerly forwarded stage's taps";
                    return false;
                }
                if (v->le_ >= g_->n_layers) break;
                continue;
            }
            const OnDevice on_stage(v->device_);
            if (v->tap_cs_ == nullptr &&
                (!((v->green_ != nullptr && v->green_->active()) ? v->green_->create_decode_stream(&v->tap_cs_, 0) : (strata::rt::stream_create(&v->tap_cs_, strata::rt::StreamNonBlocking) == strata::rt::Ok)) ||
                 strata::rt::event_create_with_flags(&v->tap_ev_, strata::rt::EventDisableTiming) != strata::rt::Ok)) {
                err = "verify: the tap gather stream could not be created";
                return false;
            }
            // this stage's first tap among all of them: the requested layers below its first layer (core/tap_plan.hpp maps both styles)
            int slot0 = strata::core::tap_plan::slot0(tap_req_, tap_block_ ? strata::core::tap_plan::Style::BlockInput : strata::core::tap_plan::Style::Output,
                                                      (int) v->lb_, (int) g_->n_layers);
            const int64_t nv = (int64_t) v->tap_layers_.size();
            if (v->device_ != landing_device && !strata::core::p2p_topology_safe(v->device_, landing_device)) {
                const size_t row_bytes = (size_t) (nv * N) * 4;
                std::vector<uint8_t> stage((size_t) rows * row_bytes);
                for (int r = 0; r < rows; ++r) {
                    const float* src = v->tap_dev_ + (size_t) (row0 + r) * (size_t) (nv * N);
                    const strata::rt::Error ce = strata::rt::memcpy_async(stage.data() + (size_t) r * row_bytes, src, row_bytes, strata::rt::CopyDeviceToHost, v->tap_cs_);
                    if (ce != strata::rt::Ok) { err = std::string("verify: the tap gather D2H copy: ") + strata::rt::error_string(ce); return false; }
                }
                const strata::rt::Error se = strata::rt::stream_sync(v->tap_cs_);
                if (se != strata::rt::Ok) { err = std::string("verify: the tap gather D2H sync: ") + strata::rt::error_string(se); return false; }
                const OnDevice on_dst(landing_device);
                for (int r = 0; r < rows; ++r) {
                    float* dst = landing + ((size_t) (dst_row0 + r) * (size_t) nt_all + (size_t) slot0) * (size_t) N;
                    const strata::rt::Error ce = strata::rt::memcpy_async(dst, stage.data() + (size_t) r * row_bytes, row_bytes, strata::rt::CopyHostToDevice, wait_stream);
                    if (ce != strata::rt::Ok) { err = std::string("verify: the tap gather H2D copy: ") + strata::rt::error_string(ce); return false; }
                }
                const strata::rt::Error hs = strata::rt::stream_sync(wait_stream);
                if (hs != strata::rt::Ok) { err = std::string("verify: the tap gather H2D sync: ") + strata::rt::error_string(hs); return false; }
            } else {
                for (int r = 0; r < rows; ++r) {
                    const float* src = v->tap_dev_ + (size_t) (row0 + r) * (size_t) (nv * N);
                    float* dst = landing + ((size_t) (dst_row0 + r) * (size_t) nt_all + (size_t) slot0) * (size_t) N;
                    const strata::rt::Error ce = v->device_ == landing_device
                        ? strata::rt::memcpy_async(dst, src, (size_t) (nv * N) * 4, strata::rt::CopyDeviceToDevice, v->tap_cs_)
                        : strata::rt::memcpy_peer_async(dst, landing_device, src, v->device_, (size_t) (nv * N) * 4, v->tap_cs_);
                    if (ce != strata::rt::Ok) { err = std::string("verify: the tap gather copy: ") + strata::rt::error_string(ce); return false; }
                }
                if (strata::rt::event_record(v->tap_ev_, v->tap_cs_) != strata::rt::Ok) { err = "verify: the tap gather event"; return false; }
                const OnDevice on_dst(landing_device);
                if (strata::rt::stream_wait_event(wait_stream, v->tap_ev_, 0) != strata::rt::Ok) { err = "verify: the drafter stream cannot wait on a stage's taps"; return false; }
            }
        }
        if (v->le_ >= g_->n_layers) break;
    }
    return true;
}


// STRATA_TAP_FILE: one record per row of the window: int32 position, int32 input token, then n_taps x n_embd floats
void Verifier::tap_write(int T, const int32_t* tokens, int64_t pos0) {
    if (tap_file_ == nullptr) return;
    const float* src = h_tap_;
    size_t per = tap_layers_.size() * (size_t) g_->n_embd;
    if (tap_split_) {   // a layer split - every stage's rows come to the host through the drafter's gather
        std::string gerr;
        if (!gather_taps_host(tap_split_host_.data(), 0, T, gerr)) { std::fprintf(stderr, "strata: STRATA_TAP_FILE (split): %s\n", gerr.c_str()); return; }
        src = tap_split_host_.data();
        per = (size_t) tap_total() * (size_t) g_->n_embd;
    }
    for (int t = 0; t < T; ++t) {
        const int32_t hdr[2] = {(int32_t) (pos0 + t), tokens[t]};
        std::fwrite(hdr, sizeof hdr, 1, tap_file_);
        std::fwrite(src + (size_t) t * per, sizeof(float), per, tap_file_);
    }
    std::fflush(tap_file_);
}

}  // namespace strata::core
