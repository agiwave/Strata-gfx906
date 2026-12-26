// src/core/verify_report.cpp - Verifier 的 profile / route 统计报告（从 verify.cpp 拆出）。
#include "strata/core/verify.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/platform/runtime.hpp"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace strata::core {

std::string Verifier::profile_by_t_report() {
    if (!prof_on_) return std::string();
    static const char* names[kProfPer] = {"-", "hc-read0", "qkv gemv", "conv", "ab", "z", "rec", "q8+kv-idx",
                                          "k/v+norm-rope", "kv+idx append", "q+q-idx", "scores+topk", "kv-resolve",
                                          "attention", "gate", "", "out-proj", "router+plan", "shared+quant",
                                          "waitA", "VRAM hits", "waitB", "PCIe grp", "waitCPU", "copy+combine",
                                          "(gap)", "head", "layer entry to hc0 down", "hc0 down", "hc0 up",
                                          "hc1 read to down", "hc1 down", "hc1 up",
                                          "router"};
    std::string out;
    char b[96];
    for (int T = 1; T <= strata::kernels::kVerifyLongT; ++T) {
        if (prof_t_win_[T] == 0 || (size_t) T >= prof_t_sum_.size()) continue;
        double total = 0;
        std::snprintf(b, sizeof b, "T%d (n=%lld):", T, (long long) prof_t_win_[T]);
        out += b;
        for (int k = 0; k < 2; ++k) {
            out += k == 0 ? " GDN[" : " | QSA[";
            for (int i = 0; i < kProfPer; ++i) {
                if (prof_t_sum_[(size_t) T][k][i] <= 0) continue;
                total += prof_t_sum_[(size_t) T][k][i];
                std::snprintf(b, sizeof b, " %s %.3f", names[i],
                              prof_t_sum_[(size_t) T][k][i] / 1e6 / (double) prof_t_win_[T]);
                out += b;
            }
            out += " ]";
        }
        std::snprintf(b, sizeof b, " | total %.2f ms\n", total / 1e6 / (double) prof_t_win_[T]);
        out += b;
    }
    prof_t_sum_.clear();
    std::memset(prof_t_win_, 0, sizeof prof_t_win_);
    return out;
}

std::string Verifier::route_stats_report() {
    if (!rs_on_ || rs_dev_ == nullptr || g_ == nullptr) return std::string();
    const int64_t L = g_->n_layers;
    std::vector<unsigned long long> h((size_t) 17 * (size_t) L * 16);
    strata::rt::memcpy(h.data(), rs_dev_, h.size() * 8, strata::rt::CopyDeviceToHost);
    std::string out;
    char b[160];
    for (int T = 1; T <= 16; ++T) {
        if (rs_win_[T] == 0) continue;
        double row[16] = {};
        for (int64_t l = 0; l < L; ++l)
            for (int r = 0; r < 16; ++r) row[r] += (double) h[((size_t) T * (size_t) L + (size_t) l) * 16 + (size_t) r];
        const double denom = (double) rs_win_[T] * (double) L;
        double sum = 0;
        for (int r = 0; r < T; ++r) sum += row[r] / denom;
        std::snprintf(b, sizeof b, "T%d (n=%lld): distinct experts per layer %.2f; new per row:", T,
                      (long long) rs_win_[T], sum);
        out += b;
        for (int r = 0; r < T; ++r) {
            std::snprintf(b, sizeof b, " %.2f", row[r] / denom);
            out += b;
        }
        out += "\n";
    }
    strata::rt::memset(rs_dev_, 0, h.size() * 8);
    std::memset(rs_win_, 0, sizeof rs_win_);
    return out;
}

std::string Verifier::profile_report() {
    if (!prof_on_ || prof_windows_ == 0) return std::string();
    static const char* names[kProfPer] = {"-", "hc-read0", "q8+qkv/q-idx gemv", "conv", "ab", "z", "rec", "q8+kv-idx",
                                          "k/v+norm-rope", "kv+idx append", "q+q-idx", "scores+topk", "kv-resolve",
                                          "attention", "gate", "", "out-proj", "plan+bell", "shared+quant",
                                          "waitA", "VRAM hits", "waitB", "PCIe grp", "waitCPU", "copy+combine",
                                          "(gap)", "head", "  layer entry to hc0 down", "  hc0 down", "  hc0 up",
                                          "  hc1 read to down", "  hc1 down", "  hc1 up",
                                          "router (proj+topk)"};
    std::string out;
    char b[80];
    double total = 0;
    for (int k = 0; k < 2; ++k) {
        out += k == 0 ? " GDN layers:" : " | QSA layers:";
        for (int i = 0; i < kProfPer; ++i) {
            if (prof_sum_[k][i] <= 0) continue;
            total += prof_sum_[k][i];
            std::snprintf(b, sizeof b, " %s %.2f", names[i], prof_sum_[k][i] / 1e6 / (double) prof_windows_);
            out += b;
        }
    }
    std::snprintf(b, sizeof b, " | total %.2f ms/window over %lld windows", total / 1e6 / (double) prof_windows_,
                  (long long) prof_windows_);
    out += b;
    for (auto& r : prof_sum_)
        for (double& d : r) d = 0;
    prof_windows_ = 0;
    return out;
}

}  // namespace strata::core
