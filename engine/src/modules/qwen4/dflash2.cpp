// src/core/dflash2.cpp - see include/strata/core/dflash2.hpp.
#include "strata/platform/runtime.hpp"
#include "strata/ace/kernel_refs.hpp"
#include "strata/quant/host_blocks.hpp"
#include "strata/core/dflash2.hpp"
#include "strata/kernels/window_limits.hpp"
#include "strata/core/dflash2_attention_mode.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/kqp_amd.hpp"
#include "strata/core/r9700_q4_draft.hpp"
#include "strata/quant/act.hpp"
#include "strata/quant/dequant.hpp"
#define STRATA_DF2_Q4_HEAD 1

#include "strata/core/native_head.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/p2p_safe.hpp"
#include "strata/core/weights.hpp"
#include "strata/kernels/dflash2.hpp"
#include "strata/kernels/tree_verify_kernels.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <algorithm>
#include <climits>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <atomic>
#include <initializer_list>
#include <stdexcept>
#include <thread>

namespace strata::core {
namespace {

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

bool mapped(size_t bytes, void** h, void** d) {
    if (strata::rt::host_alloc(h, bytes, strata::rt::HostAllocMapped | strata::rt::HostAllocPortable) != strata::rt::Ok) return false;
    std::memset(*h, 0, bytes);
    return strata::rt::host_get_device_pointer(d, *h, 0) == strata::rt::Ok;
}

constexpr int GGML_Q4_0 = 2;
constexpr int GGML_Q8_0 = 8;

bool df2_to_float(int type, const void* src, float* dst, int64_t n) {
    return strata::quant::dequant_row((strata::quant::Type) type, src, dst, n);
}
void df2_quant_q4_0(const float* x, void* dst, int64_t n) { strata::quant::quantize_q4_0_ref(x, dst, n); }

}  // namespace

Dflash2Drafter::~Dflash2Drafter() {
    if (device_ < 0) return;
    prof_report();
    prof_free();
    const OnDevice on_device(device_);
    if (cs_) strata::rt::stream_sync(cs_);
    if (slot_graph_) strata::rt::graph_exec_destroy(slot_graph_);
    for (strata::rt::GraphExec& e : exec_)
        if (e) strata::rt::graph_exec_destroy(e);
    for (strata::rt::GraphExec& e : exec_tree_)
        if (e) strata::rt::graph_exec_destroy(e);
    if (timing_ && (rounds > 0 || rounds_2br > 0)) {
        const double denom = (double) std::max<int64_t>(1, rounds + (rounds == 0 ? rounds_2br : 0));
        std::fprintf(stderr, "strata dflash2: timing b1=%lld rds %.3f ms_gpu/rd (wall %.3f ms/rd), eagle_b2=%d rds %.3f ms_gpu/call, 2br=%d rds %.3f ms_gpu/call (total_gpu %.3f ms/rd)\n",
                     (long long) rounds, rounds > 0 ? ms_gpu / rounds : 0.0, rounds > 0 ? ms_draft / rounds : 0.0,
                     eagle_rounds, eagle_rounds > 0 ? ms_eagle_gpu / eagle_rounds : 0.0,
                     rounds_2br, rounds_2br > 0 ? ms_2br_gpu / rounds_2br : 0.0,
                     (ms_gpu + ms_eagle_gpu + ms_2br_gpu) / denom);
    }
    for (strata::rt::GraphExec& e : exec_eagle_)
        if (e) strata::rt::graph_exec_destroy(e);
    for (strata::rt::GraphExec& e : exec_2br_)
        if (e) strata::rt::graph_exec_destroy(e);
    for (strata::rt::GraphExec& e : exec_2br_eagle_)
        if (e) strata::rt::graph_exec_destroy(e);
    auto fr = [](void* p) { if (p) strata::rt::free(p); };
    fr(d_kv_desc_); fr(kc_all_); fr(vc_all_);
    for (int l = 0; l < kMaxLayers; ++l) { fr(kpool_[l]); fr(vpool_[l]); fr(kdraft_[l]); fr(vdraft_[l]); }
    fr(pos_to_slot_); fr(d_sparse_slots_); fr(d_nlong_); fr(d_long_slots_tmp_); fr(ksparse_all_); fr(vsparse_all_); fr(fn_save_); fr(eagle_feat_); fr(fn_2br_);
    if (h_logq_) strata::rt::free_host(h_logq_);
    if (h_logd_) strata::rt::free_host(h_logd_);
    fr(rb_q_); fr(rb_d_); fr(rb_pos_);
    if (!blob_shared_) fr(blob_);
    fr(landing_); dpend_.clear([](float* p) { strata::rt::free_host(p); }); fr(tag_); fr(d_meta_); fr(d_qsa_row_); fr(xq_); fr(xil_); fr(xqp_); fr(xdp_); fr(xqc_); fr(xdc_); fr(rt_ctx_); fr(rope_inv_);
    for (int l = 0; l < kMaxLayers; ++l) { fr(kring_[l]); fr(vring_[l]); }
    fr(fcy_); fr(hctx_); fr(kc_); fr(vc_); fr(h_); fr(xn_); fr(xc_); fr(dyn_); fr(q_); fr(qn_); fr(k_); fr(v_); fr(kblk_); fr(ao_); fr(o_);
    fr(gate_); fr(up_); fr(mlp_); fr(part_); fr(fn_); fr(logits_); fr(topval_); fr(hsel_); fr(toptok_); fr(topscratch_);
    if (!dhead_shared_ && !blob_shared_) {
        if (dhead_ != nullptr && head_type_ == 14) kernels::native_q6_k_unpack(dhead_);
        fr(dvocab_); fr(dhead_);
    }
    fr(short_scratch_);
    if (!short_shared_) {
        fr(short_i8_); fr(short_sc_); fr(short_vocab_); fr(short_live_ids_dev_); fr(short_n_dev_);
    }
    if (h_meta_) strata::rt::free_host(h_meta_);
    if (h_out_) strata::rt::free_host(h_out_);
    if (cs_) strata::rt::stream_destroy(cs_);
    if (cs2_) strata::rt::stream_destroy(cs2_);
    if (ev_fork_) strata::rt::event_destroy(ev_fork_);
    if (ev_join_) strata::rt::event_destroy(ev_join_);
    for (strata::rt::Event e : ev_ctx_) if (e) strata::rt::event_destroy(e);
    for (strata::rt::Event e : ev_hs_) if (e) strata::rt::event_destroy(e);
    if (ev_a_) strata::rt::event_destroy(ev_a_);
    if (ev_b_) strata::rt::event_destroy(ev_b_);
    free_ctx_batch();
    free_batch_work();
}

struct Dflash2Drafter::CtxBatch {
    static constexpr int kB = 64;
    int batch_b = kB;
    int32_t* pos = nullptr;
    float* rt = nullptr;
    uint8_t* xqc = nullptr;
    float* xdc = nullptr;
    float* fcy = nullptr;
    float* kc = nullptr;
    float* vc = nullptr;
    int8_t* h_logq[2] = {};
    float* h_logd[2] = {};
    strata::rt::Event ev[2] = {};
};

void Dflash2Drafter::free_ctx_batch() {
    if (!ctx_batch_) return;
    auto* cb = ctx_batch_;
    ctx_batch_ = nullptr;
    auto fr = [](void* p) { if (p) strata::rt::free(p); };
    fr(cb->pos); fr(cb->rt); fr(cb->xqc); fr(cb->xdc); fr(cb->fcy); fr(cb->kc); fr(cb->vc);
    for (int i = 0; i < 2; ++i) {
        if (cb->h_logq[i]) strata::rt::free_host(cb->h_logq[i]);
        if (cb->h_logd[i]) strata::rt::free_host(cb->h_logd[i]);
        if (cb->ev[i]) strata::rt::event_destroy(cb->ev[i]);
    }
    delete cb;
}

bool Dflash2Drafter::ensure_ctx_batch(std::string& err) {
    if (ctx_batch_) return true;
    const int try_b[2] = { r9700_q4_draft_active() ? 1024 : CtxBatch::kB, CtxBatch::kB };
    const int n_try = (try_b[0] != try_b[1]) ? 2 : 1;
    const size_t tap_n = taps_.size() * (size_t) N_;
    for (int t = 0; t < n_try; ++t) {
        const int B = try_b[t];
        auto* cb = new CtxBatch();
        cb->batch_b = B;
        auto dev = [&](auto** p, size_t n) {
            using T = std::remove_pointer_t<std::remove_reference_t<decltype(*p)>>;
            return strata::rt::malloc((void**) p, n * sizeof(T)) == strata::rt::Ok;
        };
        bool ok = dev(&cb->pos, B) && dev(&cb->rt, (size_t) B * 128) &&
                  dev(&cb->xqc, (size_t) B * tap_n + 4096) && dev(&cb->xdc, (size_t) B * (tap_n / 32) + 64) &&
                  dev(&cb->fcy, (size_t) B * N_) && dev(&cb->kc, (size_t) B * NKV_ * HD_) &&
                  dev(&cb->vc, (size_t) B * NKV_ * HD_);
        for (int i = 0; ok && i < 2; ++i) {
            ok = strata::rt::event_create_with_flags(&cb->ev[i], strata::rt::EventDisableTiming) == strata::rt::Ok;
            if (ok && log_on_) {
                ok = strata::rt::host_alloc((void**) &cb->h_logq[i], (size_t) B * N_, strata::rt::HostAllocDefault) == strata::rt::Ok &&
                     strata::rt::host_alloc((void**) &cb->h_logd[i], (size_t) B * (N_ / 32) * sizeof(float), strata::rt::HostAllocDefault) == strata::rt::Ok;
            }
        }
        if (ok) {
            ctx_batch_ = cb;
            return true;
        }
        (void) strata::rt::last_error();
        ctx_batch_ = cb;
        free_ctx_batch();
    }
    (void) err;
    return false;
}

// STRATA_DF2_PROFILE=1 (measurement only): the round runs without its graph and an event follows every stage; the per-stage averages print at exit
struct Dflash2Drafter::Prof {
    std::vector<strata::rt::Event> ev;
    std::vector<std::string> name;
    std::vector<std::pair<std::string, double>> total;
    int64_t rounds = 0;
};

void Dflash2Drafter::prof_free() {
    delete prof_;
    prof_ = nullptr;
}

// STRATA_DF2_SKIP=attn,head,ctx,mlp,qkvo (measurement only): leaves those parts out of the round, so the graph's GPU time without them can be read
static bool skip_part(const char* what) {
    static const std::string list = [] { const char* e = std::getenv("STRATA_DF2_SKIP"); return std::string(e ? e : ""); }();
    return !list.empty() && list.find(what) != std::string::npos;
}

void Dflash2Drafter::stamp(const char* name) {
    if (!prof_) return;
    strata::rt::Event e;
    strata::rt::event_create(&e);
    strata::rt::event_record(e, cs_);
    prof_->ev.push_back(e);
    prof_->name.push_back(name);
}

void Dflash2Drafter::prof_collect() {
    if (!prof_ || prof_->ev.size() < 2) return;
    strata::rt::stream_sync(cs_);
    for (size_t i = 1; i < prof_->ev.size(); ++i) {
        float ms = 0;
        strata::rt::event_elapsed_time(&ms, prof_->ev[i - 1], prof_->ev[i]);
        auto it = std::find_if(prof_->total.begin(), prof_->total.end(), [&](const auto& t) { return t.first == prof_->name[i]; });
        if (it == prof_->total.end()) prof_->total.emplace_back(prof_->name[i], ms); else it->second += ms;
    }
    for (strata::rt::Event e : prof_->ev) strata::rt::event_destroy(e);
    prof_->ev.clear();
    prof_->name.clear();
    ++prof_->rounds;
}

void Dflash2Drafter::prof_report() const {
    if (!prof_ || prof_->rounds == 0) return;
    double sum = 0;
    for (const auto& t : prof_->total) sum += t.second;
    std::fprintf(stderr, "strata dflash2 profile (%lld rounds, ms per round, total %.3f):", (long long) prof_->rounds, sum / (double) prof_->rounds);
    for (const auto& t : prof_->total) std::fprintf(stderr, " %s %.3f", t.first.c_str(), t.second / (double) prof_->rounds);
    std::fputc(10, stderr);
}

const Dflash2Drafter::Tensor& Dflash2Drafter::find(const std::string& name) const {
    for (const Tensor& t : tensors_)
        if (t.name == name) return t;
    throw std::runtime_error("dflash2: tensor " + name + " is missing from the pack");
}

bool Dflash2Drafter::load(const std::string& path, int device, std::string& err) {
    device_ = device;
    const OnDevice on_device(device_);
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) { err = "dflash2: cannot open " + path; return false; }
    struct Closer { std::FILE* f; ~Closer() { std::fclose(f); } } closer{f};
    uint32_t hdr[3];
    if (std::fread(hdr, 4, 3, f) != 3 || std::memcmp(hdr, "DF2P", 4) != 0 || hdr[1] != 1) { err = "dflash2: " + path + " is not a DF2P v1 pack"; return false; }
    std::string index(hdr[2], ' ');
    if (std::fread(index.data(), 1, hdr[2], f) != hdr[2]) { err = "dflash2: the pack's index is cut short"; return false; }
    const long data_off = 12 + (long) hdr[2];
    int block = kRows, conv_kernel = 2, top_k = kernels::kDf2TopK;
    uint64_t total = 0;
    for (size_t i = 0; i < index.size();) {
        const size_t j = index.find('\n', i);
        if (j == std::string::npos) break;
        const std::string line = index.substr(i, j - i);
        i = j + 1;
        char a[256], b[64], c[256];
        long long v1, v2, v3, v4;
        if (std::sscanf(line.c_str(), "cfg %63s %255s", b, c) == 2) {
            const std::string key = b;
            if (key == "hidden") N_ = std::atoi(c);
            else if (key == "layers") L_ = std::atoi(c);
            else if (key == "heads") NH_ = std::atoi(c);
            else if (key == "kv_heads") NKV_ = std::atoi(c);
            else if (key == "head_dim") HD_ = std::atoi(c);
            else if (key == "inter") I_ = std::atoi(c);
            else if (key == "window") window_ = std::atoi(c);
            else if (key == "rope_theta") theta_ = (float) std::atof(c);
            else if (key == "eps") eps_ = (float) std::atof(c);
            else if (key == "conv_kernel") conv_kernel = std::atoi(c);
            else if (key == "block") block = std::atoi(c);
            else if (key == "top_k") top_k = std::atoi(c);
            else if (key == "conv_group") group_ = std::atoi(c);
            else if (key == "rank") rank_ = std::atoi(c);
            else if (key == "mask_token") mask_token_ = std::atoi(c);
            else if (key == "vocab") vocab_ = std::atoll(c);
            else if (key == "tap") pack_tap_ = c;
            else if (key == "source") pack_source_ = c;
            else if (key == "taps") {
                taps_.clear();
                for (const char* q = c; *q;) { taps_.push_back(std::atoi(q)); while (*q && *q != ',') ++q; if (*q == ',') ++q; }
            }
        } else if (std::sscanf(line.c_str(), "t %255s %63s %lld %lld %lld %lld", a, b, &v1, &v2, &v3, &v4) == 6) {
            if (v1 < 1 || v1 > INT_MAX || v2 < 1 || v2 > INT_MAX || v3 < 0 || v3 % 16 || v4 <= 0) {
                err = std::string("dflash2: invalid tensor dimensions or offset for ") + a;
                return false;
            }
            Tensor t;
            t.name = a; t.dtype = b; t.rows = v1; t.cols = v2; t.off = (uint64_t) v3; t.bytes = (uint64_t) v4;
            tensors_.push_back(t);
            total = std::max(total, t.off + t.bytes);
        }
    }
    auto sorted_taps = taps_;
    std::sort(sorted_taps.begin(), sorted_taps.end());
    if ((!sorted_taps.empty() && sorted_taps.front() < 0) ||
        std::adjacent_find(sorted_taps.begin(), sorted_taps.end()) != sorted_taps.end()) {
        err = "dflash2: target tap layers must be distinct and nonnegative";
        return false;
    }
    // The finish convolution (conv_rms_quant_kernel) holds DF2_CONV_TILES=7 tiles of 1024 -> H <= 7168.
    // The hidden, MLP and attention widths are GEMM reduction dimensions (multiples of 512); the GEMMs loop
    // over 512-wide steps dynamically, so a 6656-wide (Muse-Glimmer-1.5) drafter is supported.  Projected
    // outputs need 16 rows.
    constexpr int64_t kMaxHidden = 7 * 1024;   // conv_rms_quant_kernel tile capacity
    if (tensors_.empty() || taps_.empty() || L_ < 1 || L_ > kMaxLayers ||
        HD_ != kernels::kDf2Hd || NH_ < 4 || NH_ % 4 ||
        NKV_ < 1 || (NH_ / 4) % NKV_ || (int64_t) NH_ + NKV_ > 65535 || N_ < 512 || N_ > kMaxHidden || N_ % 512 ||
        I_ <= 0 || I_ > INT_MAX / 2 || I_ % 512 || group_ <= 0 || N_ % group_ || conv_stride() % 16 ||
        window_ < 1 || window_ > kRing - 16 || conv_kernel != 2 || (block != kRows && block != kMaxRows) ||
        top_k != kernels::kDf2TopK || rank_ != 256 || vocab_ <= 0 || vocab_ > INT_MAX ||
        mask_token_ < 0 || mask_token_ >= vocab_) {
        err = "dflash2: unsupported DF2P geometry (check attention heads, 512-wide GEMM tiles, convolution, block, window and selector)";
        return false;
    }
    block_rows_ = block;
    drafts_ = block - 1;
    ndraft_ = drafts_;
    // Check the index before tiling or capturing: the GEMMs take their dimensions from
    // the weight tensors while their destination buffers are sized from the pack geometry.
    try {
        auto matrix = [&](const std::string& name, int rows, int cols) {
            const Tensor& t = find(name);
            if ((t.dtype != "q8_0" && t.dtype != "q4_0") || t.rows != rows || t.cols != cols)
                throw std::runtime_error("dflash2: unexpected matrix shape or type for " + name);
        };
        auto vector = [&](const std::string& name, int elements) {
            const Tensor& t = find(name);
            if (t.dtype != "f32" || t.rows * t.cols != elements)
                throw std::runtime_error("dflash2: unexpected float tensor shape or type for " + name);
        };
        for (const Tensor& t : tensors_) {
            const bool quant = t.dtype == "q4_0" || t.dtype == "q8_0";
            const uint64_t ne = (uint64_t) t.rows * t.cols;
            const bool book = t.name.find("_codebook") != std::string::npos;
            if ((quant && !book && (t.cols % 512 || t.rows % 16)) ||
                (quant && t.cols % 32) ||
                t.bytes != (quant ? ne / 32 * (t.dtype == "q4_0" ? 18 : 34) : ne * (t.dtype == "bf16" ? 2 : 4)))
                throw std::runtime_error("dflash2: invalid storage size or tile shape for " + t.name);
        }
        matrix("fc.weight", N_, (int) taps_.size() * N_);
        vector("hidden_norm.weight", N_);
        vector("norm.weight", N_);
        for (int l = 0; l < L_; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            for (const char* conv : {"attention_conv.", "mlp_conv."}) {
                matrix(p + conv + "kernel_projection.weight", conv_stride(), N_);
                vector(p + conv + "base_kernel", 4 * N_);
            }
            vector(p + "input_layernorm.weight", N_);
            vector(p + "post_attention_layernorm.weight", N_);
            vector(p + "self_attn.q_norm.weight", HD_);
            vector(p + "self_attn.k_norm.weight", HD_);
            matrix(p + "self_attn.q_proj.weight", NH_ * HD_, N_);
            matrix(p + "self_attn.k_proj.weight", NKV_ * HD_, N_);
            matrix(p + "self_attn.v_proj.weight", NKV_ * HD_, N_);
            matrix(p + "self_attn.o_proj.weight", N_, NH_ * HD_);
            matrix(p + "mlp.gate_proj.weight", I_, N_);
            matrix(p + "mlp.up_proj.weight", I_, N_);
            matrix(p + "mlp.down_proj.weight", N_, I_);
        }
        matrix("candidate_selector.hidden_projection.weight", rank_, N_);
        const auto& pred = find("candidate_selector.predecessor_codebook");
        const auto& succ = find("candidate_selector.successor_codebook");
        if ((pred.dtype != "bf16" && pred.dtype != "q4_0") || pred.dtype != succ.dtype ||
            pred.rows != vocab_ || succ.rows != vocab_ || pred.cols != rank_ || succ.cols != rank_)
            throw std::runtime_error("dflash2: selector codebooks disagree with the pack geometry");
        has_eagle_proj_ = false;
        for (const Tensor& t : tensors_) {
            if (t.name == "eagle_proj.weight") {
                matrix("eagle_proj.weight", N_, N_);
                has_eagle_proj_ = true;
                break;
            }
        }
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    if (strata::rt::malloc((void**) &blob_, total) != strata::rt::Ok) { err = "dflash2: the pack does not fit in VRAM (" + std::to_string(total >> 20) + " MiB)"; return false; }
    vram_ += total;
    uint64_t max_bytes = 0;
    for (const Tensor& t : tensors_) max_bytes = std::max(max_bytes, t.bytes);
    std::vector<uint8_t> stage(max_bytes);
    uint8_t* tmp = nullptr;
    if (strata::rt::malloc((void**) &tmp, max_bytes) != strata::rt::Ok) { err = "dflash2: upload scratch"; return false; }
    struct TmpFree { uint8_t* p; ~TmpFree() { strata::rt::free(p); } } tmp_free{tmp};
    for (const Tensor& t : tensors_) {
        fseeko(f, data_off + (off_t) t.off, SEEK_SET);
        if (std::fread(stage.data(), 1, t.bytes, f) != t.bytes) { err = "dflash2: the pack is shorter than its index"; return false; }
        if (t.dtype == "q8_0") {   // GGUF blocks -> the tiled qs plane at the tensor's offset, then the d plane (same total bytes)
            if (strata::rt::memcpy(tmp, stage.data(), t.bytes, strata::rt::CopyHostToDevice) != strata::rt::Ok) { err = "dflash2: weight upload failed"; return false; }
            kernels::df2_q8_tile(tmp, blob_ + t.off, blob_ + t.off + (uint64_t) t.rows * (uint64_t) t.cols, (int) t.cols, t.rows * t.cols / 32, nullptr);
            if (strata::rt::device_sync() != strata::rt::Ok) { err = "dflash2: weight conversion failed"; return false; }
        } else if (t.dtype == "q4_0" && t.name.find("_codebook") != std::string::npos) {   // the selector's Q4_0 rows stay in block order (read row by row)
            if (strata::rt::memcpy(blob_ + t.off, stage.data(), t.bytes, strata::rt::CopyHostToDevice) != strata::rt::Ok) { err = "dflash2: weight upload failed"; return false; }
        } else if (t.dtype == "q4_0") {   // GGML Q4_0 blocks -> the tiled nibble plane at the tensor's offset, then the d plane (same total bytes)
            if (strata::rt::memcpy(tmp, stage.data(), t.bytes, strata::rt::CopyHostToDevice) != strata::rt::Ok) { err = "dflash2: weight upload failed"; return false; }
            kernels::df2_q4_tile(tmp, blob_ + t.off, blob_ + t.off + (uint64_t) t.rows * (uint64_t) t.cols / 2, (int) t.cols, t.rows * t.cols / 32, nullptr);
            if (strata::rt::device_sync() != strata::rt::Ok) { err = "dflash2: weight conversion failed"; return false; }
            q4_ = true;
        } else if (strata::rt::memcpy(blob_ + t.off, stage.data(), t.bytes, strata::rt::CopyHostToDevice) != strata::rt::Ok) {
            err = "dflash2: weight upload failed";
            return false;
        }
    }
    if (!make_streams(err)) return false;
    return alloc(err);
}

bool Dflash2Drafter::make_streams(std::string& err) {
    // the draft round runs while the verifier's async commit still has work on the card: a high-priority stream keeps it from queueing behind that
    // (CUDA by default; on HIP only with STRATA_DF2_PRIO=1, where the engine's other streams keep the default priority)
    auto reset_streams = [&] {
        if (cs_) { (void) strata::rt::stream_destroy(cs_); cs_ = nullptr; }
        if (cs2_) { (void) strata::rt::stream_destroy(cs2_); cs2_ = nullptr; }
    };
    int prio_lo = 0, prio_hi = 0;
    strata::rt::Error ce = strata::rt::Ok;
    static const bool hi_prio = [] { const char* e = std::getenv("STRATA_DF2_PRIO"); return !(e && e[0] == '0'); }();
    if (strata::rt::device_get_stream_priority_range(&prio_lo, &prio_hi) != strata::rt::Ok) {
        (void) strata::rt::last_error();
        prio_lo = prio_hi = 0;
    }
    const int dprio = hi_prio ? prio_hi : 0;
    bool made_green = false;
    if (green_ != nullptr && green_->active()) {
        if (green_->create_decode_stream(&cs_, dprio) && green_->create_decode_stream(&cs2_, dprio)) {
            made_green = true;
        } else {
            reset_streams();
        }
    }
    if (!made_green) {
        ce = strata::rt::stream_create_with_priority(&cs_, strata::rt::StreamNonBlocking, dprio);
        if (ce == strata::rt::Ok) ce = strata::rt::stream_create_with_priority(&cs2_, strata::rt::StreamNonBlocking, dprio);
        if (ce != strata::rt::Ok) {
            // #10735: fall back to default-priority non-blocking streams when priority stream creation fails.
            reset_streams();
            (void) strata::rt::last_error();
            ce = strata::rt::stream_create(&cs_, strata::rt::StreamNonBlocking);
            if (ce == strata::rt::Ok) ce = strata::rt::stream_create(&cs2_, strata::rt::StreamNonBlocking);
        }
        if (ce != strata::rt::Ok) {
            reset_streams();
            err = std::string("dflash2: stream creation failed: ") + strata::rt::error_string(ce);
            return false;
        }
    }
    for (auto& e : ev_hs_)
        if (strata::rt::event_create_with_flags(&e, strata::rt::EventDisableTiming) != strata::rt::Ok) { err = "dflash2: head events"; return false; }
    if (strata::rt::event_create_with_flags(&ev_fork_, strata::rt::EventDisableTiming) != strata::rt::Ok || strata::rt::event_create_with_flags(&ev_join_, strata::rt::EventDisableTiming) != strata::rt::Ok) {
        err = "dflash2: events";
        return false;
    }
    for (int l = 0; l < L_; ++l)
        if (strata::rt::event_create_with_flags(&ev_ctx_[l], strata::rt::EventDisableTiming) != strata::rt::Ok) { err = "dflash2: events"; return false; }
    if (const char* e = std::getenv("STRATA_DF2_PROFILE"); e && e[0] == '1') prof_ = new Prof();
    if (const char* e = std::getenv("STRATA_DF2_TIMING"); e && e[0] == '1') {
        timing_ = true;
        strata::rt::event_create(&ev_a_);
        strata::rt::event_create(&ev_b_);
    }
    return true;
}

/// Stage the verifier's QSA selection row into the draft-device-local buffer (#10809).
/// In a multi-GPU layer split the verifier lives on another card, so build_sparse_slots_kernel
/// must never dereference a cross-device pointer directly. Returns the draft-local row, or
/// nullptr so the kernel takes its existing landmark fallback instead of faulting.
const int32_t* Dflash2Drafter::stage_qsa_row(const int32_t* sel_row_dev, int sel_cap) {
    if (sel_row_dev == nullptr) return nullptr;
    const int n = (sel_cap < 2064) ? sel_cap : 2064;
    if (n <= 0) return nullptr;
    strata::rt::PointerAttributes at{};
    const bool known = (strata::rt::pointer_get_attributes(&at, sel_row_dev) == strata::rt::Ok);
    const int pdev = known ? (int) at.device : -1;
    (void) strata::rt::last_error();
    if (known && pdev == device_) return sel_row_dev;   // already on the draft card: direct is fine
    if (d_qsa_row_ == nullptr) return nullptr;
    // Capture-safe async copy on the draft stream (becomes a graph memcpy node during capture).
    if (strata::rt::memcpy_async(d_qsa_row_, sel_row_dev, sizeof(int32_t) * (size_t) n,
                        strata::rt::CopyDefault, cs_) != strata::rt::Ok) {
        (void) strata::rt::last_error();
        return nullptr;
    }
    return d_qsa_row_;
}

bool Dflash2Drafter::alloc(std::string& err) {
    auto dev = [&](auto** p, size_t n) {
        using T = std::remove_pointer_t<std::remove_reference_t<decltype(*p)>>;
        if (strata::rt::malloc((void**) p, n * sizeof(T)) != strata::rt::Ok) return false;
        vram_ += n * sizeof(T);
        return true;
    };
    const bool block8 = block_rows_ == kRows;
    const bool r97_2br = block8 && r9700_q4_draft_active() && !strata::core::kqp_strix_active();
    const int nsplit = block_rows_ / 8;
    const size_t B = (size_t) block_rows_;
    const size_t B_blk = r97_2br ? (2u * B) : B;
    const size_t D_blk = r97_2br ? (2u * (size_t) drafts_) : (size_t) drafts_;
    const size_t context_width = taps_.size() * N_;
    const size_t block_width = std::max({N_, NH_ * HD_, I_});
    // Q8_1 column bytes for one activation row (native_q8_1_bytes validates ncols <= STRATA_VERIFY_MAX_T; a 16-row block
    // quantizes the head in <= 8-column chunks, so size the buffers directly).
    const size_t q8_row_bytes = (size_t) (N_ / 32) * 36;
    attn_chunks_ = kernels::df2_attn_part_chunks(NKV_);
    bool ok = dev(&d_meta_, kMetaWords) && dev(&xq_, q8_row_bytes * B_blk + 4096) && dev(&xil_, kernels::native_q8_1_il_bytes(N_, (int) std::min<size_t>(B_blk, kRows)) + 4096) &&
              dev(&xqp_, B_blk * block_width + 4096) && dev(&xdp_, B_blk * block_width / 32 + 64) &&
              dev(&xqc_, B * context_width + 4096) && dev(&xdc_, B * context_width / 32 + 64) && dev(&rt_ctx_, (B + B_blk) * 128) && dev(&rope_inv_, 64) &&
              dev(&fcy_, B * N_) && dev(&hctx_, B * N_) && dev(&kc_, B * NKV_ * HD_) && dev(&vc_, B * NKV_ * HD_) && dev(&h_, B_blk * N_) && dev(&xn_, B_blk * N_) &&
              dev(&xc_, B_blk * N_) && dev(&dyn_, B_blk * conv_stride()) && dev(&q_, B_blk * NH_ * HD_) && dev(&qn_, B_blk * NH_ * HD_) && dev(&k_, B_blk * NKV_ * HD_) && dev(&v_, B_blk * NKV_ * HD_) &&
              dev(&kblk_, B_blk * NKV_ * HD_) && dev(&ao_, B_blk * NH_ * HD_) && dev(&o_, B_blk * N_) && dev(&gate_, B_blk * I_) && dev(&up_, B_blk * I_) && dev(&mlp_, B_blk * N_) &&
              dev(&part_, (size_t) (r97_2br ? 2u : 1u) * (size_t) attn_chunks_ * (size_t) (NH_ / 4) * (size_t) nsplit * 32 * 130) && dev(&fn_, B_blk * N_) && dev(&topval_, D_blk * 16) && dev(&toptok_, D_blk * 16) &&
              dev(&hsel_, D_blk * rank_) && dev(&topscratch_, D_blk * kernels::kDf2TopBlocks * kernels::kDf2TopK * 2);
    if (ok && r97_2br) ok = dev(&fn_2br_, D_blk * N_);
    ok = ok && dev(&landing_, (size_t) std::max<int>(kMaxRows, strata::kernels::kVerifyLongT) * std::max<size_t>(taps_.size(), 1) * (size_t) N_);
    // The BF16 TC ring, the sparse KV pool and the Eagle-3 adapter are 8-row kernels; a 16-row block uses the FP32 ring and
    // the shared attention path.
    ring_bf16_ = block8 && (kernels::df2_bf16_ring_supported() ||
                 (!strata::core::kqp_strix_active() && r9700_q4_draft_part("STRATA_R9700_Q4_DF2_SPARSE_KV", true)));
    const size_t ring_bytes = (size_t) kRing * (size_t) NKV_ * (size_t) HD_ * (ring_bf16_ ? sizeof(uint16_t) : sizeof(float));
    for (int l = 0; ok && l < L_; ++l) {
        ok = strata::rt::malloc(&kring_[l], ring_bytes) == strata::rt::Ok && strata::rt::malloc(&vring_[l], ring_bytes) == strata::rt::Ok;
        if (ok) vram_ += 2 * (uint64_t) ring_bytes;
    }
    if (!ok) { err = "dflash2: the drafter's buffers do not fit in VRAM"; return false; }
    void* hd = nullptr;
    void* dd = nullptr;
    if (!mapped(kMetaWords * 4, (void**) &hd, &dd)) { err = "dflash2: mapped staging"; return false; }
    h_meta_ = (int32_t*) hd;
    m_meta_ = (int32_t*) dd;
    if (!mapped((r97_2br ? 1024 : 512) * 4, &hd, &dd)) { err = "dflash2: mapped output"; return false; }
    h_out_ = (int32_t*) hd;
    out_tok_ = (int32_t*) dd;            // the select kernel writes the 7 picks here (host-visible) ...
    out_prob_ = (float*) dd + 16;        // ... and their probabilities at +16 ints
    rt_blk_ = rt_ctx_ + B * 128;
    strata::rt::memset(rt_ctx_, 0, (B + B_blk) * 128 * 4);
    kernels::df2_rope_inv(theta_, rope_inv_, nullptr);
    if (strata::rt::malloc((void**) &tag_, (size_t) kRing * 8) != strata::rt::Ok) { err = "dflash2: ring tags"; return false; }
    vram_ += (uint64_t) kRing * 8;
    strata::rt::memset(tag_, 0xff, (size_t) kRing * 8);   // -1: no slot holds a context row yet
    for (int64_t& t : slot_pos_) t = -1;
    init_ring_log();
    strata::rt::memset(xqp_, 0, B_blk * block_width + 4096);
    strata::rt::memset(xdp_, 0, (B_blk * block_width / 32 + 64) * 4);
    strata::rt::memset(xqc_, 0, B * context_width + 4096);
    strata::rt::memset(xdc_, 0, (B * context_width / 32 + 64) * 4);
    for (int l = 0; l < L_; ++l) { strata::rt::memset(kring_[l], 0, ring_bytes); strata::rt::memset(vring_[l], 0, ring_bytes); }
    // Opt-in STRATA_DF2_KV_FUSE=1: build device descriptor table for all-layer 2-launch fused INT8 TC record_kv.
    if (block8 && kernels::df2_kv_fuse_supported() && N_ % 512 == 0) {
        float* kc_tmp = nullptr;
        float* vc_tmp = nullptr;
        kernels::Df2KvLayerDesc* desc_tmp = nullptr;
        const size_t kv_layer_elems = B * (size_t) NKV_ * (size_t) HD_;
        const size_t kv_bytes = (size_t) L_ * kv_layer_elems * sizeof(float);
        const size_t desc_bytes = (size_t) L_ * sizeof(kernels::Df2KvLayerDesc);
        try {
            bool uniform = true;
            bool first_q4 = false;
            std::vector<kernels::Df2KvLayerDesc> hdesc((size_t) L_);
            if (strata::rt::malloc((void**) &kc_tmp, kv_bytes) == strata::rt::Ok &&
                strata::rt::malloc((void**) &vc_tmp, kv_bytes) == strata::rt::Ok &&
                strata::rt::malloc((void**) &desc_tmp, desc_bytes) == strata::rt::Ok) {
                for (int l = 0; l < L_; ++l) {
                    const std::string p = "layers." + std::to_string(l) + ".";
                    const Tensor& kt = find(p + "self_attn.k_proj.weight");
                    const Tensor& vt = find(p + "self_attn.v_proj.weight");
                    const bool kq4 = (kt.dtype == "q4_0");
                    const bool vq4 = (vt.dtype == "q4_0");
                    if (l == 0) first_q4 = kq4;
                    if (kq4 != first_q4 || vq4 != first_q4) { uniform = false; break; }
                    const uint8_t* kq_ptr = blob_ + kt.off;
                    const uint8_t* vq_ptr = blob_ + vt.off;
                    hdesc[(size_t) l] = kernels::Df2KvLayerDesc{
                        kq_ptr,
                        kq_ptr + (size_t) kt.rows * (size_t) kt.cols / (kq4 ? 2 : 1),
                        vq_ptr,
                        vq_ptr + (size_t) vt.rows * (size_t) vt.cols / (vq4 ? 2 : 1),
                        f32(p + "self_attn.k_norm.weight"),
                        kring_[l],
                        vring_[l],
                        kc_tmp + (size_t) l * kv_layer_elems,
                        vc_tmp + (size_t) l * kv_layer_elems};
                }
                if (uniform && strata::rt::memcpy(desc_tmp, hdesc.data(), desc_bytes, strata::rt::CopyHostToDevice) == strata::rt::Ok) {
                    kc_all_ = kc_tmp;
                    vc_all_ = vc_tmp;
                    d_kv_desc_ = desc_tmp;
                    kc_tmp = nullptr;
                    vc_tmp = nullptr;
                    desc_tmp = nullptr;
                    vram_ += (uint64_t) kv_bytes * 2 + (uint64_t) desc_bytes;
                    kv_fuse_ = true;
                    kv_fuse_q4_ = first_q4;
                }
            }
        } catch (...) {
            kv_fuse_ = false;
        }
        if (!kv_fuse_) {
            if (desc_tmp) strata::rt::free(desc_tmp);
            if (kc_tmp) strata::rt::free(kc_tmp);
            if (vc_tmp) strata::rt::free(vc_tmp);
            (void) strata::rt::last_error();
        }
    }
    // R9700 / CUDA KQP Addition 1: 128K QSA-sparse BF16 drafter KV pool (strictly gated on active draft switch;
    // solo drafter only - batch slot clones never receive QSA selection rows and copy_state_from only copies kring/vring/tag;
    // gfx906 local: also gated on block8).
    sparse_kv_on_ = !blob_shared_ && block8 && ring_bf16_ && r9700_q4_draft_part("STRATA_R9700_Q4_DF2_SPARSE_KV", true);
    if (sparse_kv_on_) {
        int def_long_cap = 24576;
        const char* ce = std::getenv("STRATA_R9700_Q4_DF2_LONG_CAP");
        long_cap_ = (ce && ce[0]) ? std::clamp(std::atoi(ce), 4096, 65536) : def_long_cap;
        const char* le = std::getenv("STRATA_R9700_Q4_DF2_LOCAL_KEEP");
        local_keep_ = (le && le[0]) ? std::clamp(std::atoi(le), 256, 2048) : 1912;
        const char* me = std::getenv("STRATA_R9700_Q4_DF2_MAX_LONG");
        max_long_keys_ = (me && me[0]) ? std::clamp(std::atoi(me), 32, 1024) : 128;
        const size_t pool_bytes = (size_t) long_cap_ * (size_t) NKV_ * (size_t) HD_ * sizeof(uint16_t);
        const size_t sp_elems = (size_t) L_ * (size_t) NKV_ * (size_t) max_long_keys_ * (size_t) HD_;
        bool pok = true;
        for (int l = 0; pok && l < L_; ++l) {
            pok = strata::rt::malloc((void**) &kpool_[l], pool_bytes) == strata::rt::Ok &&
                  strata::rt::malloc((void**) &vpool_[l], pool_bytes) == strata::rt::Ok;
            if (pok) vram_ += 2 * (uint64_t) pool_bytes;
        }
        pok = pok && dev(&pos_to_slot_, (size_t) kPosMapCap) && dev(&d_sparse_slots_, 1024) &&
              dev(&d_nlong_, 1) && dev(&d_long_slots_tmp_, 1024) && dev(&d_qsa_row_, 2064) &&
              dev(&ksparse_all_, sp_elems) && dev(&vsparse_all_, sp_elems);
        if (pok) {
            strata::rt::memset(pos_to_slot_, 0xff, (size_t) kPosMapCap * sizeof(int32_t));
            strata::rt::memset(d_nlong_, 0, sizeof(int32_t));
            std::fprintf(stderr, "strata dflash2: R9700 128K QSA-sparse KV pool active (%d BF16 slots, %.1f MiB, local=%d + long<=%d)\n",
                         long_cap_, (double) (2 * (uint64_t) L_ * pool_bytes) / 1048576.0, local_keep_, max_long_keys_);
        } else {
            (void) strata::rt::last_error();
            for (int l = 0; l < L_; ++l) { if (kpool_[l]) strata::rt::free(kpool_[l]); if (vpool_[l]) strata::rt::free(vpool_[l]); kpool_[l] = vpool_[l] = nullptr; }
            if (pos_to_slot_) { strata::rt::free(pos_to_slot_); pos_to_slot_ = nullptr; }
            if (d_qsa_row_) { strata::rt::free(d_qsa_row_); d_qsa_row_ = nullptr; }
            if (d_sparse_slots_) { strata::rt::free(d_sparse_slots_); d_sparse_slots_ = nullptr; }
            if (d_nlong_) { strata::rt::free(d_nlong_); d_nlong_ = nullptr; }
            if (d_long_slots_tmp_) { strata::rt::free(d_long_slots_tmp_); d_long_slots_tmp_ = nullptr; }
            if (ksparse_all_) { strata::rt::free(ksparse_all_); ksparse_all_ = nullptr; }
            if (vsparse_all_) { strata::rt::free(vsparse_all_); vsparse_all_ = nullptr; }
            sparse_kv_on_ = false;
            long_cap_ = 0;
        }
    }
    if (block8 && has_eagle_proj_ && !blob_shared_ && r9700_q4_draft_active()) {
        bool eok = dev(&fn_save_, B * (size_t) N_) && dev(&eagle_feat_, 4 * (size_t) N_);
        for (int l = 0; eok && l < L_; ++l) {
            eok = dev(&kdraft_[l], B * (size_t) NKV_ * (size_t) HD_) && dev(&vdraft_[l], B * (size_t) NKV_ * (size_t) HD_);
        }
        if (eok) {
            std::fprintf(stderr, "strata dflash2: R9700 Eagle-3 feature-conditioned adapter active (eagle_proj.weight + drafted KV)\n");
        } else {
            (void) strata::rt::last_error();
            has_eagle_proj_ = false;
        }
    } else if (!block8) {
        has_eagle_proj_ = false;
    }
    return strata::rt::device_sync() == strata::rt::Ok;
}

bool Dflash2Drafter::bind_raw(EmbedFn embed, const void* head_w, int head_type, int64_t head_rows, const std::vector<int32_t>& vocab, std::string& err) {
    const OnDevice on_device(device_);
    embed_ = std::move(embed);
    head_w_ = head_w;
    head_type_ = head_type;
    n_dvocab_ = head_rows;
    if (!vocab.empty()) {
        n_dvocab_ = (int64_t) vocab.size();
        if (dhead_shared_) {   // the MTP drafter's copy of the same vocabulary (checked in bind)
            dvocab_ = const_cast<int32_t*>(shared_.vocab_dev);
        } else {
            if (strata::rt::malloc((void**) &dvocab_, vocab.size() * 4) != strata::rt::Ok) { err = "dflash2: draft vocabulary"; return false; }
            vram_ += vocab.size() * 4;
            strata::rt::memcpy(dvocab_, vocab.data(), vocab.size() * 4, strata::rt::CopyHostToDevice);
        }
    }
    if ((n_dvocab_ + kernels::kDf2TopBlocks - 1) / kernels::kDf2TopBlocks > 4096) { err = "dflash2: the head has too many rows for the top-k"; return false; }
    const size_t logits_rows = (block_rows_ == kRows && r9700_q4_draft_active()) ? (size_t) (2 * drafts_) : (size_t) drafts_;
    if (!logits_ && strata::rt::malloc((void**) &logits_, logits_rows * (size_t) n_dvocab_ * 4) != strata::rt::Ok) { err = "dflash2: the draft logits do not fit"; return false; }
    vram_ += (uint64_t) drafts_ * (uint64_t) n_dvocab_ * 4;
    bound_ = true;
    return true;
}

bool Dflash2Drafter::bind(const WeightTable& wt, const NativeHead* head, const std::string& vocab_file, std::string& err, int head_device) {
    const OnDevice on_device(device_);
    if (head == nullptr || !head->loaded()) { err = "dflash2: the drafter needs the native head (--native)"; return false; }
    const WeightRef* we = wt.find("token_embd.weight");
    if (we == nullptr && native_embed() == nullptr) { err = "dflash2: token_embd.weight is missing"; return false; }   // (a later stage of a layer split may not carry it: the native table serves)
    EmbedFn embed = [we](const int32_t* tok, int n, float* out, strata::rt::Stream cs) {
        if (const NativeEmbed* ne = native_embed()) {
            ne->gather_dev(tok, n, out, cs);
        } else if (we != nullptr) {
            const auto* codes = (const uint8_t*) we->data;
            const auto* scales = (const float*) (codes + we->codes_bytes);
            const auto* offsets = we->has_offset ? (const float*) (codes + we->codes_bytes + we->scales_bytes) : nullptr;
            kernels::embedding_gather_dev(codes, scales, offsets, tok, n, we->ne0, we->code_bits, we->code_bias, we->group_elems,
                                          (uint64_t) (we->ne0 / (8 / we->code_bits)), (uint64_t) (we->ne0 / we->group_elems), out, cs);
        }
    };
    std::vector<int32_t> vocab;
    // STRATA_DF2_HEAD=native: the drafter runs its head on the target's own resident head (every vocabulary row, no 213 MiB pruned copy, no vocabulary file read)
    // (a head on another card, a layer split's last stage, is not read in place: the pruned copy is gathered there and copied over, as before)
    const bool head_native = Dflash2Drafter::head_native() && (head_device < 0 || head_device == device_);
    if (!vocab_file.empty() && !head_native) {
        if (std::FILE* vf = std::fopen(vocab_file.c_str(), "rb")) {
            std::fseek(vf, 0, SEEK_END);
            const long size = std::ftell(vf);
            std::fseek(vf, 0, SEEK_SET);
            if (size >= 4 && size % 4 == 0) {
                vocab.resize((size_t) size / 4);
                if (std::fread(vocab.data(), 4, vocab.size(), vf) != vocab.size()) vocab.clear();
            }
            std::fclose(vf);
        }
        // R9700 L3-resident Q4_0 draft head vocab cap (default 49152 + specials ~= 55.1 MiB fits in 64 MiB L3,
        // halving native_mmvq 0.340->0.169ms and accelerating all 4 classes incl. multilingual; set =0 for full vocab).
        if (!vocab.empty() && !strata::core::kqp_strix_active() && (r9700_q4_draft_active() || strata::core::kqp_r9700_active())) {
            const char* ve = std::getenv("STRATA_R9700_Q4_DF2_VOCAB");
            const int cap = (ve && ve[0]) ? std::atoi(ve) : 49152;
            if (cap >= 8192 && (size_t) cap < vocab.size()) {
                std::vector<int32_t> pruned;
                pruned.reserve((size_t) cap + 512);
                for (int32_t id : vocab) {
                    if ((int) pruned.size() < cap || id >= 247000) pruned.push_back(id);
                }
                vocab.swap(pruned);
            }
        }
    }
    const void* hw = head->weights();
    const int64_t row_bytes = (int64_t) head->row_bytes();
    int64_t head_rows = row_bytes > 0 ? (int64_t) (head->weight_bytes() / (uint64_t) row_bytes) : 0;
    if (head_rows != vocab_ || kernels::native_mmvq_weight_bytes(head->type(), N_, 1) != head->row_bytes()) {
        err = "dflash2: the target head and drafter have different hidden or vocabulary sizes";
        return false;
    }
    if (std::any_of(vocab.begin(), vocab.end(), [&](int32_t id) { return id < 0 || id >= head_rows; })) {
        err = "dflash2: token outside the target vocabulary in the draft subset";
        return false;
    }
    if (!vocab.empty() && shared_.rows != nullptr && !std::getenv("STRATA_DF2_SHARE_HEAD_OFF") && shared_.type == head->type() &&
        shared_.n == (int64_t) vocab.size() && shared_.vocab_host != nullptr && *shared_.vocab_host == vocab && shared_.vocab_dev != nullptr) {
        // DF-05: the MTP drafter gathered these very rows (same vocabulary ids in the same order, the main head's own layout and type): use them
        dhead_ = const_cast<uint8_t*>(shared_.rows);
        dhead_shared_ = true;
        hw = dhead_;
        head_rows = (int64_t) vocab.size();
    } else if (!vocab.empty() && head_device >= 0 && head_device != device_) {
        // the head is on another card: gather the subset's rows there, copy them over once
        const size_t bytes = (size_t) ((int64_t) vocab.size() * row_bytes);
        uint8_t* tmp = nullptr;
        int32_t* dv = nullptr;
        {
            const OnDevice on_head(head_device);
            if (strata::rt::malloc((void**) &dv, vocab.size() * 4) != strata::rt::Ok || strata::rt::malloc((void**) &tmp, bytes) != strata::rt::Ok) {
                if (dv) strata::rt::free(dv);
                err = "dflash2: the draft vocabulary's head rows do not fit on the head's card";
                return false;
            }
            strata::rt::memcpy(dv, vocab.data(), vocab.size() * 4, strata::rt::CopyHostToDevice);
            kernels::gather_rows((const uint8_t*) hw, row_bytes, dv, (int64_t) vocab.size(), tmp, nullptr);
            strata::rt::device_sync();
            strata::rt::free(dv);
        }
        if (strata::rt::malloc((void**) &dhead_, bytes) != strata::rt::Ok) {
            { const OnDevice on_head(head_device); strata::rt::free(tmp); }
            err = "dflash2: the draft vocabulary's head rows do not fit";
            return false;
        }
        const strata::rt::Error pe = strata::core::p2p_safe_memcpy_sync(dhead_, device_, tmp, head_device, bytes);
        { const OnDevice on_head(head_device); strata::rt::free(tmp); }
        if (pe != strata::rt::Ok) { err = std::string("dflash2: the head rows' copy to the drafter's card: ") + strata::rt::error_string(pe); return false; }
        vram_ += bytes;
        hw = dhead_;
        head_rows = (int64_t) vocab.size();
    } else if (!vocab.empty() && head->is_split()) {
        const size_t bytes = (size_t) ((int64_t) vocab.size() * row_bytes);
        if (strata::rt::malloc((void**) &dhead_, bytes) != strata::rt::Ok) {
            err = "dflash2: the draft vocabulary's head rows do not fit";
            return false;
        }
        if (!head->gather_rows(vocab.data(), (int64_t) vocab.size(), device_, dhead_, err)) {
            strata::rt::free(dhead_);
            dhead_ = nullptr;
            return false;
        }
        vram_ += bytes;
        hw = dhead_;
        head_rows = (int64_t) vocab.size();
    } else if (!vocab.empty()) {
        int32_t* dv = nullptr;
        if (strata::rt::malloc((void**) &dv, vocab.size() * 4) != strata::rt::Ok || strata::rt::malloc((void**) &dhead_, (size_t) ((int64_t) vocab.size() * row_bytes)) != strata::rt::Ok) {
            if (dv) strata::rt::free(dv);
            err = "dflash2: the draft vocabulary's head rows do not fit";
            return false;
        }
        strata::rt::memcpy(dv, vocab.data(), vocab.size() * 4, strata::rt::CopyHostToDevice);
        kernels::gather_rows((const uint8_t*) hw, row_bytes, dv, (int64_t) vocab.size(), dhead_, nullptr);
        strata::rt::device_sync();
        strata::rt::free(dv);
        vram_ += (uint64_t) ((int64_t) vocab.size() * row_bytes);
        hw = dhead_;
        head_rows = (int64_t) vocab.size();
    }
    int eff_head_type = head->type();
    int64_t eff_row_bytes = row_bytes;
    if (!vocab.empty() && dhead_ != nullptr && !dhead_shared_ && eff_head_type != GGML_Q4_0 && (N_ % 32) == 0 &&
        (r9700_q4_draft_part("STRATA_R9700_Q4_DF2_HEAD_Q4", true) || strata::core::kqp_amd_active())) {
        const size_t in_rb = (size_t) row_bytes;
        const size_t out_rb = (size_t) (N_ / 32) * 18;
        if (out_rb < in_rb) {
            std::vector<uint8_t> hsrc((size_t) head_rows * in_rb);
            std::vector<uint8_t> hdst((size_t) head_rows * out_rb);
            if (strata::rt::memcpy(hsrc.data(), dhead_, hsrc.size(), strata::rt::CopyDeviceToHost) == strata::rt::Ok) {
                bool qok = true;
                std::vector<float> frow((size_t) N_);
                for (int64_t r = 0; r < head_rows; ++r) {
                    if (!df2_to_float(eff_head_type, hsrc.data() + (size_t) r * in_rb, frow.data(), N_)) { qok = false; break; }
                    df2_quant_q4_0(frow.data(), hdst.data() + (size_t) r * out_rb, N_);
                }
                if (qok) {
                    uint8_t* q4_dev = nullptr;
                    if (strata::rt::malloc((void**) &q4_dev, hdst.size()) == strata::rt::Ok &&
                        strata::rt::memcpy(q4_dev, hdst.data(), hdst.size(), strata::rt::CopyHostToDevice) == strata::rt::Ok) {
                        strata::rt::free(dhead_);
                        vram_ -= (uint64_t) hsrc.size();
                        dhead_ = q4_dev;
                        vram_ += (uint64_t) hdst.size();
                        hw = dhead_;
                        eff_head_type = GGML_Q4_0;
                        eff_row_bytes = (int64_t) out_rb;
                        std::fprintf(stderr, "strata dflash2: R9700 Q4_0 draft head over %lld tokens (%.1f MiB read/pass, was %.1f MiB)\n",
                                     (long long) head_rows, (double) hdst.size() / 1048576.0, (double) hsrc.size() / 1048576.0);
                    } else if (q4_dev != nullptr) {
                        strata::rt::free(q4_dev);
                    }
                }
            }
        }
    }
    if (!bind_raw(embed, hw, eff_head_type, head_rows, vocab, err)) return false;
    if (dhead_ != nullptr && !dhead_shared_ && head_type_ == 14 && kernels::native_q6_k_packed_enabled()) {
        kernels::native_q6_k_pack(dhead_, (int) N_, (int) n_dvocab_, "dflash2 draft head");
    }
    std::fprintf(stderr, "strata dflash2: %lld-token draft head (%.1f MiB%s), drafter %.0f MiB of VRAM (%s weights)\n", (long long) n_dvocab_,
                 (double) (n_dvocab_ * eff_row_bytes) / 1048576.0, dhead_shared_ ? ", the MTP drafter's copy, no second one" : "", (double) vram_ / 1048576.0, q4_ ? "Q4_0" : "Q8_0");
    // the pack's selector codebooks as Q4_0 rows (tools/dflash2_pack.py --q4_0-selector; strata_control/drafting.py reads this text from the program to know it can use that pack)
    if (find("candidate_selector.predecessor_codebook").dtype == "q4_0")
        std::fprintf(stderr, "strata dflash2: selector codebooks: Q4_0 rows (about 174 MiB less than bf16)\n");
    return true;
}

void Dflash2Drafter::gemm(std::initializer_list<const char*> names, std::initializer_list<float*> outs, int ncols, strata::rt::Stream cs, const uint8_t* xq, const float* xd, bool prefer_tc) {
    kernels::Df2Mat mats[3];
    int n = 0, n_in = 0;
    auto o = outs.begin();
    for (const char* name : names) {
        const Tensor& t = find(name);
        mats[n] = kernels::Df2Mat{blob_ + t.off, *o++, (int) t.rows, t.dtype == "q4_0"};
        if (n == 0) n_in = (int) t.cols;
        ++n;
    }
    kernels::df2_gemm(mats, n, xq, xd, n_in, ncols, cs, prefer_tc);
}

void Dflash2Drafter::head_mmvq(const float* x, int rows, strata::rt::Stream cs) {
    using namespace kernels;
    // One Q8_1 column is (N_/32) blocks of 36 bytes; the multi-column layout keeps the columns contiguous.
    const size_t col_bytes = (size_t) (N_ / 32) * 36;
    if (rows <= kRows) {
        // the verify window's head kernel (interleaved activations, rows a warp by the card's table): bitwise native_mmvq's output, so the drafts are the same
        static const bool il_on = [] { const char* e = std::getenv("STRATA_DF2_HEAD_IL"); return !(e && e[0] == '0'); }();
        native_quantize_q8_1(x, xq_, N_, rows, cs);
        if (il_on && native_mmvq_il_supported(head_type_, rows, (int) n_dvocab_)) {
            native_q8_1_interleave(xq_, xil_, N_, rows, cs);
            native_mmvq_il(head_type_, head_w_, xq_, xil_, logits_, N_, (int) n_dvocab_, rows, cs);
        } else {
            native_mmvq(head_type_, head_w_, xq_, logits_, N_, (int) n_dvocab_, rows, cs);
        }
        return;
    }
    // > 8 rows (a 16-row block: 15 drafts): quantize and run the head in chunks of kRows = 8 columns, the
    // width native_quantize_q8_1 / the multi-column Q8_1 layout accepts; every column is its own Q8_1 block.
    for (int r0 = 0; r0 < rows; r0 += kRows) {
        const int m = std::min<int>(kRows, rows - r0);
        native_quantize_q8_1(x + (size_t) r0 * (size_t) N_, xq_, N_, m, cs);
        native_mmvq(head_type_, head_w_, xq_, logits_ + (size_t) r0 * (size_t) n_dvocab_, N_, (int) n_dvocab_, m, cs);
    }
    (void) col_bytes;
}

// The part of a context update after the activations are quantized: per layer the keys and values (projection, k-norm, rope, ring write).  Also what a ring
// rebuild runs over logged rows: `xq` / `xd` are then the log's codes and scales, `pos` the rows' positions (device), rt_ctx_ their rope table.
bool Dflash2Drafter::record_kv(int n, strata::rt::Stream cs, const uint8_t* xq, const float* xd, const int32_t* pos, std::string& err,
                               const int32_t* epoch_dev) {
    using namespace kernels;
    const int32_t* ep = epoch_dev != nullptr ? epoch_dev : (d_meta_ + kMetaEpoch);
    try {
        if (kv_fuse_ && d_kv_desc_ != nullptr && n >= 1 && n <= block_rows_) {
            df2_record_kv_all(d_kv_desc_, L_, NKV_, xq, xd, pos, rt_ctx_, kRing, N_, n, eps_, kv_fuse_q4_, ring_bf16_, cs, tag_, ep);
            stamp("df2_record_kv_all");
            if (fork_) {
                for (int l = 0; l < L_; ++l) strata::rt::event_record(ev_ctx_[l], cs);
            }
            return true;
        }
        for (int l = 0; l < L_; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            const std::string kp = p + "self_attn.k_proj.weight", vp = p + "self_attn.v_proj.weight";
            gemm({kp.c_str(), vp.c_str()}, {kc_, vc_}, n, cs, xq, xd, /*prefer_tc=*/true);
            stamp("gemm:kp");
            if (ring_bf16_ && sparse_kv_on_ && kpool_[l] != nullptr)
                df2_kv_ring_bf16_dual(kc_, vc_, f32(p + "self_attn.k_norm.weight"), pos, rt_ctx_,
                                      static_cast<uint16_t*>(kring_[l]), static_cast<uint16_t*>(vring_[l]), kRing,
                                      kpool_[l], vpool_[l], long_cap_, d_meta_ + kMetaLongCursor, pos_to_slot_, kPosMapCap,
                                      n, NKV_, eps_, cs, tag_, ep);
            else if (ring_bf16_)
                df2_kv_ring_bf16(kc_, vc_, f32(p + "self_attn.k_norm.weight"), pos, rt_ctx_, static_cast<uint16_t*>(kring_[l]), static_cast<uint16_t*>(vring_[l]), kRing, n, NKV_, eps_, cs, tag_, ep);
            else
                df2_kv_ring(kc_, vc_, f32(p + "self_attn.k_norm.weight"), pos, rt_ctx_, static_cast<float*>(kring_[l]), static_cast<float*>(vring_[l]), kRing, n, NKV_, eps_, cs, tag_, ep);
            stamp("df2_kv_ring");
            if (fork_) strata::rt::event_record(ev_ctx_[l], cs);   // layer l's keys and values are in the ring
        }
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    return true;
}

bool Dflash2Drafter::record_context(const float* taps, int n, strata::rt::Stream cs, std::string& err, bool rope,
                                    const int32_t* pos_dev, const int32_t* epoch_dev) {
    using namespace kernels;
    if (skip_part("ctx")) return true;
    const int32_t* pos = pos_dev != nullptr ? pos_dev : (d_meta_ + 0);
    const int32_t* ep = epoch_dev != nullptr ? epoch_dev : (d_meta_ + kMetaEpoch);
    try {
        const int tap_n = (int) taps_.size() * N_;
        if (rope) df2_rope_table_inv(pos, n, rope_inv_, rt_ctx_, cs);
        stamp("df2_rope_table");
        df2_quant_rows(taps, tap_n, n, xqc_, xdc_, cs);
        stamp("df2_quant_rows");
        gemm({"fc.weight"}, {fcy_}, n, cs, xqc_, xdc_, /*prefer_tc=*/true);
        stamp("gemm:fc");
        df2_rms_quant(fcy_, f32("hidden_norm.weight"), nullptr, n, N_, eps_, xqc_, xdc_, cs);
        stamp("df2_rms_quant");
        if (log_on_) {   // the ring log: these codes and scales are all the K/V of all layers are made from (see begin_request)
            strata::rt::memcpy_async(h_logq_, xqc_, (size_t) n * N_, strata::rt::CopyDeviceToHost, cs);
            strata::rt::memcpy_async(h_logd_, xdc_, (size_t) n * (N_ / 32) * 4, strata::rt::CopyDeviceToHost, cs);
        }
        if (!record_kv(n, cs, xqc_, xdc_, pos, err, ep)) return false;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    return true;
}

bool Dflash2Drafter::record_block(strata::rt::Stream cs, std::string& err, bool rope) {
    using namespace kernels;
    try {
        static const bool causal = [] {
            const char* mode = std::getenv("STRATA_DF2_ATTN_MODE");
            return dflash2_causal_attention(mode ? mode : "", kGeometryName);
        }();
        const int B = block_rows_;
        if (rope) df2_rope_table_inv(d_meta_ + kMetaBlkPos, B, rope_inv_, rt_blk_, cs);
        stamp("df2_rope_table");
        embed_(d_meta_ + kMetaBlkTok, B, h_, cs);
        stamp("embed_");
        df2_rms_quant(h_, f32("layers.0.input_layernorm.weight"), xn_, B, N_, eps_, xqp_, xdp_, cs);
        stamp("df2_rms_quant");
        for (int l = 0; l < L_; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            const float* base_a = f32(p + "attention_conv.base_kernel");
            const float* base_m = f32(p + "mlp_conv.base_kernel");
            const std::string akp = p + "attention_conv.kernel_projection.weight", mkp = p + "mlp_conv.kernel_projection.weight";
            const std::string qp = p + "self_attn.q_proj.weight", kp = p + "self_attn.k_proj.weight", vp = p + "self_attn.v_proj.weight";
            const std::string gp = p + "mlp.gate_proj.weight", up = p + "mlp.up_proj.weight";
            const std::string op = p + "self_attn.o_proj.weight";
            if (!skip_part("tiny")) gemm({akp.c_str()}, {dyn_}, B, cs, xqp_, xdp_);
            stamp("gemm:akp");
            if (!skip_part("small")) df2_conv_quant(xn_, dyn_, conv_stride(), base_a, B, N_, group_, xqp_, xdp_, cs);
            stamp("df2_conv_quant");
            if (!skip_part("qkvo")) gemm({qp.c_str(), kp.c_str(), vp.c_str()}, {q_, k_, v_}, B, cs, xqp_, xdp_);
            stamp("gemm:qp");
            if (!skip_part("small")) df2_norm_rope_qk(q_, k_, f32(p + "self_attn.q_norm.weight"), f32(p + "self_attn.k_norm.weight"), rt_blk_, qn_, kblk_, B, NH_, NKV_, eps_, cs);
            stamp("df2_norm_rope_qk");
            if (has_eagle_proj_ && kdraft_[l] != nullptr) {
                const size_t dkv_b = (size_t) B * (size_t) NKV_ * (size_t) HD_ * sizeof(float);
                strata::rt::memcpy_async(kdraft_[l], kblk_, dkv_b, strata::rt::CopyDeviceToDevice, cs);
                strata::rt::memcpy_async(vdraft_[l], v_, dkv_b, strata::rt::CopyDeviceToDevice, cs);
            }
            if (fork_) strata::rt::stream_wait_event(cs, ev_ctx_[l], 0);   // the context update has written this layer's ring
            if (!skip_part("attn")) {
                if (ring_bf16_ && sparse_kv_on_ && ksparse_all_ != nullptr) {
                    const size_t sp_off = (size_t) l * (size_t) NKV_ * (size_t) max_long_keys_ * (size_t) HD_;
                    df2_attention_bf16_sparse(qn_, static_cast<const uint16_t*>(kring_[l]), static_cast<const uint16_t*>(vring_[l]),
                                              ksparse_all_ + sp_off, vsparse_all_ + sp_off, max_long_keys_, nullptr, d_nlong_, local_keep_,
                                              nullptr, nullptr, nullptr, kblk_, v_, d_meta_ + kMetaAnchorPos, kRing, window_, NH_, NKV_,
                                              part_, xqp_, xdp_, cs, tag_, d_meta_ + kMetaEpoch, causal);   // 1 branch (no max_chunks here: HIP only, kDf2MaxChunks)
                }
                else if (ring_bf16_)
                    df2_attention_bf16(qn_, static_cast<const uint16_t*>(kring_[l]), static_cast<const uint16_t*>(vring_[l]), kblk_, v_, d_meta_ + kMetaAnchorPos, kRing, window_, NH_, NKV_, part_, xqp_, xdp_, cs, tag_, d_meta_ + kMetaEpoch, causal, attn_chunks_);
                else if (block_rows_ == kRows)
                    df2_attention(qn_, static_cast<const float*>(kring_[l]), static_cast<const float*>(vring_[l]), kblk_, v_, d_meta_ + kMetaAnchorPos, kRing, window_, NH_, NKV_, part_, xqp_, xdp_, cs, tag_, d_meta_ + kMetaEpoch, causal);
                else
                    df2_attention_rows(qn_, static_cast<const float*>(kring_[l]), static_cast<const float*>(vring_[l]), kblk_, v_, d_meta_ + kMetaAnchorPos, kRing, window_, NH_, NKV_, part_, xqp_, xdp_, cs, tag_, d_meta_ + kMetaEpoch, causal, block_rows_);
            }
            stamp("df2_attention");
            if (!skip_part("qkvo")) gemm({op.c_str()}, {o_}, B, cs, xqp_, xdp_);
            stamp("gemm:o_proj");
            if (!skip_part("small")) df2_conv_rms_quant(o_, dyn_ + conv_stride() / 2, conv_stride(), base_a + 2 * N_, h_, f32(p + "post_attention_layernorm.weight"), xn_, B, N_, group_, eps_, xqp_, xdp_, cs);
            stamp("df2_conv_rms_quant");
            if (!skip_part("tiny")) gemm({mkp.c_str()}, {dyn_}, B, cs, xqp_, xdp_);
            stamp("gemm:mkp");
            if (!skip_part("small")) df2_conv_quant(xn_, dyn_, conv_stride(), base_m, B, N_, group_, xqp_, xdp_, cs);
            stamp("df2_conv_quant");
            if (!skip_part("mlp")) gemm({gp.c_str(), up.c_str()}, {gate_, up_}, B, cs, xqp_, xdp_);
            stamp("gemm:gp");
            if (!skip_part("small")) df2_swiglu_quant(gate_, up_, B, I_, xqp_, xdp_, cs);
            stamp("df2_swiglu_quant");
            if (!skip_part("mlp")) gemm({(p + "mlp.down_proj.weight").c_str()}, {mlp_}, B, cs, xqp_, xdp_);
            stamp("gemm:mlp.down_proj");
            // the next layer's input norm, or after the last layer the final norm (-> fn_, the rows the head and the selector read)
            const std::string next_gamma = l + 1 < L_ ? "layers." + std::to_string(l + 1) + ".input_layernorm.weight" : std::string("norm.weight");
            if (!skip_part("small")) df2_conv_rms_quant(mlp_, dyn_ + conv_stride() / 2, conv_stride(), base_m + 2 * N_, h_, f32(next_gamma), l + 1 < L_ ? xn_ : fn_, B, N_, group_, eps_, xqp_, xdp_, cs);
            stamp("df2_conv_rms_quant");
        }
        if (has_eagle_proj_ && fn_save_ != nullptr)
            strata::rt::memcpy_async(fn_save_, fn_, (size_t) B * (size_t) N_ * sizeof(float), strata::rt::CopyDeviceToDevice, cs);
        // rows 1..drafts_ of fn_ (the head's format): the block head runs in <= 8-column chunks (see head_mmvq)
        // Opt-in STRATA_DF2_KV_FUSE=1: layer L_-1's df2_conv_rms_quant already planar-quantized rows 0..B-1 of fn_
        // into xqp_/xdp_ bit-identically; reuse rows 1..ndraft_ at +N_ / +(N_/32) when xdp_ has >= B rows capacity.
        const size_t block_width_q = std::max({(size_t) N_, (size_t) NH_ * (size_t) HD_, (size_t) I_});
        const bool reuse_fn_q = kv_fuse_ && !skip_part("small") &&
                                ((size_t) block_rows_ * (size_t) (N_ / 32) <= (size_t) block_rows_ * (block_width_q / 32) + 64);
        const uint8_t* sel_xq = reuse_fn_q ? (xqp_ + N_) : xqp_;
        const float* sel_xd = reuse_fn_q ? (xdp_ + N_ / 32) : xdp_;
        if (!reuse_fn_q) df2_quant_rows(fn_ + N_, N_, ndraft_, xqp_, xdp_, cs);   // and the selector projection's
        if (split_head_ && !tree_mode_) {
            gemm({"candidate_selector.hidden_projection.weight"}, {hsel_}, ndraft_, cs, sel_xq, sel_xd);
            return true;
        }
        const bool hs_fork = fork_ && cs2_ != nullptr && ev_hs_[0] != nullptr;   // the selector's projection beside the head, the top-k and their launches
        if (hs_fork) {
            strata::rt::event_record(ev_hs_[0], cs);
            strata::rt::stream_wait_event(cs2_, ev_hs_[0], 0);
            gemm({"candidate_selector.hidden_projection.weight"}, {hsel_}, ndraft_, cs2_, sel_xq, sel_xd);
            strata::rt::event_record(ev_hs_[1], cs2_);
        }
        if (!skip_part("head")) {
            bool fused_short_done = false;
            if (!fused_short_done) {
                // the verify window's head kernel (interleaved activations, rows a warp by the card's table): bitwise native_mmvq's output, so the drafts are the same
                // head_mmvq quantizes fn_ + N_ into xq_ (and chunks > kRows for a 16-row block) before the matmul.
                head_mmvq(fn_ + N_, ndraft_, cs);
                stamp("native_mmvq");
                df2_topk(logits_, (int) n_dvocab_, dvocab_, ndraft_, topscratch_, topval_, toptok_, cs);
                stamp("df2_topk");
            } else {
                stamp("df2_head_i8_mma_topk");
            }
        } else {
            stamp("native_mmvq");
            df2_topk(logits_, (int) n_dvocab_, dvocab_, ndraft_, topscratch_, topval_, toptok_, cs);
            stamp("df2_topk");
        }
        if (hs_fork) strata::rt::stream_wait_event(cs, ev_hs_[1], 0);
        else gemm({"candidate_selector.hidden_projection.weight"}, {hsel_}, ndraft_, cs, sel_xq, sel_xd);
        stamp("gemm:candidate_selector.hidden_projection");
        const auto& pred_t = find("candidate_selector.predecessor_codebook");
        const auto& succ_t = find("candidate_selector.successor_codebook");
        const bool cb_q4 = pred_t.dtype == "q4_0";
        // Overlap tree tail-sink + df2_select_tree on cs2_ concurrently with linear df2_select on cs
        // (fn_ is dead after line 699 and disjoint from topscratch_; out_tok_[32..79] is disjoint from out_tok_[0..31]).
        // the 8-node UBTree selector is an 8-row model; the T<=16 tree works for both block heights
        const bool tree_ok = tree_mode_ && (tree16_mode_ || block_rows_ == kRows);
        const bool tree_fork = tree_ok && cs2_ != nullptr && ev_hs_[0] != nullptr && ev_hs_[1] != nullptr && prof_ == nullptr;
        if (tree_fork) {
            strata::rt::event_record(ev_hs_[0], cs);
            strata::rt::stream_wait_event(cs2_, ev_hs_[0], 0);
        }
        df2_select(hsel_, topval_, toptok_,
                   reinterpret_cast<const uint16_t*>(blob_ + pred_t.off),
                   reinterpret_cast<const uint16_t*>(blob_ + succ_t.off),
                   rank_, ndraft_, d_meta_ + kMetaAnchorTok, out_tok_, out_prob_, cs, cb_q4,
                   reinterpret_cast<float*>(topscratch_));
        if (tree_ok) {
            strata::rt::Stream tcs = tree_fork ? cs2_ : cs;
            float* d_lzt = nullptr;
            if (tree_sink_) {
                d_lzt = reinterpret_cast<float*>(out_tok_ + 72);
                df2_logits_tail_sink(logits_, (int) n_dvocab_, topval_, ndraft_, d_lzt, tcs,
                                     tree_fork ? fn_ : reinterpret_cast<float*>(topscratch_));
            }
            if (tree16_mode_) {
                df2_select_tree16(hsel_, topval_, toptok_,
                                  reinterpret_cast<const uint16_t*>(blob_ + pred_t.off),
                                  reinterpret_cast<const uint16_t*>(blob_ + succ_t.off),
                                  rank_, ndraft_, std::min<int>(strata::spec::TreePlan16::kMaxT, strata::kernels::kWindowMaxT), d_meta_ + kMetaAnchorTok,
                                  out_tok_ + 128, out_tok_ + 160, out_tok_ + 192,
                                  reinterpret_cast<uint32_t*>(out_tok_ + 224),
                                  reinterpret_cast<float*>(out_tok_ + 256),
                                  tcs, cb_q4, d_lzt);
            } else {
                df2_select_tree(hsel_, topval_, toptok_,
                                reinterpret_cast<const uint16_t*>(blob_ + pred_t.off),
                                reinterpret_cast<const uint16_t*>(blob_ + succ_t.off),
                                rank_, ndraft_, d_meta_ + kMetaAnchorTok,
                                out_tok_ + 32, out_tok_ + 40, out_tok_ + 48,
                                reinterpret_cast<uint32_t*>(out_tok_ + 56),
                                reinterpret_cast<float*>(out_tok_ + 64),
                                nullptr, nullptr, tcs, cb_q4, d_lzt);
            }
            if (tree_fork) {
                strata::rt::event_record(ev_hs_[1], cs2_);
                strata::rt::stream_wait_event(cs, ev_hs_[1], 0);
            }
        }
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    return true;
}

bool Dflash2Drafter::capture(int n, const float* taps, std::string& err) {
    strata::rt::GraphExec& slot = tree_mode_ ? exec_tree_[n] : exec_[n];
    if (slot) return true;
    if (strata::rt::stream_begin_capture(cs_, strata::rt::CaptureModeThreadLocal) != strata::rt::Ok) { err = "dflash2: begin capture"; return false; }
    struct Df2PdlScope {
        bool prev;
        explicit Df2PdlScope(bool on) : prev(kernels::pdl_scope()) { kernels::pdl_scope() = on; }
        ~Df2PdlScope() { kernels::pdl_scope() = prev; }
    };
    const Df2PdlScope pdl_guard(kernels::pdl_supported());
    kernels::copy_i32_from_mapped(d_meta_, m_meta_, kMetaWords, cs_);
    bool ok = true;
    if (n == 0) {
        // block-only draft graph used after wide (> block_rows_) verify commits whose context rows were flushed via context()
        kernels::df2_rope_table_inv(d_meta_ + kMetaBlkPos, block_rows_, rope_inv_, rt_blk_, cs_);
        fork_ = false;
        ok = record_block(cs_, err, false);
    } else {
        // the context rows' and the block rows' tables, before the branches split
        kernels::df2_rope_table_inv(d_meta_, n, rope_inv_, rt_ctx_, cs_);
        kernels::df2_rope_table_inv(d_meta_ + kMetaBlkPos, block_rows_, rope_inv_, rt_blk_, cs_);
        // the context update (fc, the keys and values) and the block's front run side by side: they meet before each layer's attention
        // measured: -0.3 ms a round on an RTX 3060, +0.0..0.7 on a Strix Halo (gfx1151), so the HIP builds keep one stream (STRATA_DF2_FORK=1 / 0 overrides)
        static const bool fork_default = true;
        static const bool fork_on = [] { const char* e = std::getenv("STRATA_DF2_FORK"); return e && e[0] ? e[0] == '1' : fork_default; }();
        const bool context_only = split_block_ && !tree_mode_;
        fork_ = !context_only && fork_on && prof_ == nullptr && cs2_ != nullptr;
        if (fork_) {
            strata::rt::event_record(ev_fork_, cs_);
            strata::rt::stream_wait_event(cs2_, ev_fork_, 0);
        }
        ok = record_context(taps, n, fork_ ? cs2_ : cs_, err, false);
        if (fork_) strata::rt::event_record(ev_join_, cs2_);
        if (ok && !context_only) ok = record_block(cs_, err, false);
        if (fork_) strata::rt::stream_wait_event(cs_, ev_join_, 0);
        fork_ = false;
    }
    strata::rt::Graph graph = nullptr;
    strata::rt::Error ce = strata::rt::stream_end_capture(cs_, &graph);
    if (!ok) { if (graph) strata::rt::graph_destroy(graph); return false; }
    if (ce == strata::rt::Ok) ce = strata::rt::graph_instantiate(&slot, graph, 0);
    if (graph) strata::rt::graph_destroy(graph);
    if (ce != strata::rt::Ok) {
        err = std::string("dflash2: capture: ") + strata::rt::error_string(ce);
        return false;
    }
    // Upload is optional; the first launch uploads a graph if the warm-up could not.
    if (strata::rt::graph_upload(slot, cs_) != strata::rt::Ok || strata::rt::stream_sync(cs_) != strata::rt::Ok)
        (void) strata::rt::last_error();
    return true;
}

bool Dflash2Drafter::clone_alloc(const Dflash2Drafter& parent, std::string& err) {
    if (parent.blob_ == nullptr) { err = "dflash2: the parent drafter has no pack loaded"; return false; }
    device_ = parent.device_;
    const OnDevice on_device(device_);
    N_ = parent.N_; L_ = parent.L_; NH_ = parent.NH_; NKV_ = parent.NKV_; HD_ = parent.HD_; I_ = parent.I_; window_ = parent.window_;
    group_ = parent.group_; rank_ = parent.rank_; mask_token_ = parent.mask_token_; theta_ = parent.theta_; eps_ = parent.eps_;
    taps_ = parent.taps_; vocab_ = parent.vocab_; q4_ = parent.q4_; tensors_ = parent.tensors_;
    block_rows_ = parent.block_rows_; drafts_ = parent.drafts_;
    blob_ = parent.blob_; blob_shared_ = true;
    if (green_ == nullptr) green_ = parent.green_;
    return make_streams(err) && alloc(err);
}

bool Dflash2Drafter::clone_bind(const Dflash2Drafter& parent, std::string& err) {
    if (!parent.bound_ || !blob_shared_) { err = "dflash2: the parent drafter is not bound"; return false; }
    const OnDevice on_device(device_);
    embed_ = parent.embed_; head_w_ = parent.head_w_; head_type_ = parent.head_type_; n_dvocab_ = parent.n_dvocab_;
    dvocab_ = parent.dvocab_; dhead_ = parent.dhead_; dhead_shared_ = true;
    ndraft_ = parent.ndraft_;
    if (parent.short_i8_ != nullptr && parent.short_base_ > 0) {
        const size_t n_blk_s = (size_t) ((parent.short_base_ + 63) / 64);
        const size_t scr_bytes = (size_t) kDrafts * n_blk_s * 16u * 8u + (size_t) 8 * (size_t) N_ + 2048u;
        if (strata::rt::malloc((void**) &short_scratch_, scr_bytes) == strata::rt::Ok) {
            short_i8_ = parent.short_i8_;
            short_sc_ = parent.short_sc_;
            short_vocab_ = parent.short_vocab_;
            short_base_ = parent.short_base_;
            short_shared_ = true;
            short_live_on_ = false;   // Batch slots share read-only base shortlist only (zero cross-slot race!)
            vram_ += scr_bytes;
        } else {
            (void) strata::rt::last_error();
            short_scratch_ = nullptr;
        }
    }
    const size_t logits_rows = (block_rows_ == kRows && r9700_q4_draft_active()) ? (size_t) (2 * drafts_) : (size_t) drafts_;
    if (strata::rt::malloc((void**) &logits_, logits_rows * (size_t) n_dvocab_ * 4) != strata::rt::Ok) { err = "dflash2: the slot drafter's draft logits do not fit"; return false; }
    vram_ += (uint64_t) logits_rows * (uint64_t) n_dvocab_ * 4;
    bound_ = true;
    return true;
}

bool Dflash2Drafter::copy_state_from(Dflash2Drafter& src, std::string& err) {
    if (src.device_ != device_ || src.L_ != L_ || src.N_ != N_ || src.NKV_ != NKV_ || src.taps_ != taps_ || src.ring_bf16_ != ring_bf16_) { err = "dflash2: the two drafters are not alike"; return false; }
    if (!src.context_wait(err) || !context_wait(err)) return false;
    const OnDevice on_device(device_);
    if (strata::rt::stream_sync(src.cs_) != strata::rt::Ok || strata::rt::stream_sync(cs_) != strata::rt::Ok) { err = "dflash2: sync before a state copy"; return false; }
    const size_t ring_bytes = (size_t) kRing * (size_t) NKV_ * (size_t) HD_ * (ring_bf16_ ? sizeof(uint16_t) : sizeof(float));
    for (int l = 0; l < L_; ++l)
        if (strata::rt::memcpy_async(kring_[l], src.kring_[l], ring_bytes, strata::rt::CopyDeviceToDevice, cs_) != strata::rt::Ok ||
            strata::rt::memcpy_async(vring_[l], src.vring_[l], ring_bytes, strata::rt::CopyDeviceToDevice, cs_) != strata::rt::Ok) { err = "dflash2: ring copy"; return false; }
    if (strata::rt::memcpy_async(tag_, src.tag_, (size_t) kRing * 8, strata::rt::CopyDeviceToDevice, cs_) != strata::rt::Ok) { err = "dflash2: tag copy"; return false; }
    if (strata::rt::stream_sync(cs_) != strata::rt::Ok) { err = std::string("dflash2: state copy: ") + strata::rt::error_string(strata::rt::last_error()); return false; }
    clear_deferred();
    copy_log_state_from(src);   // history, the log (shared copy-on-write), the tag shadow, the epoch, ring_hi_ and have_ctx_
    return true;
}

float* Dflash2Drafter::defer_rows(int64_t pos0, int n, std::string& err, bool batch) {
    const size_t width = taps_.size() * (size_t) N_;
    float* dst = dpend_.reserve(pos0, n, width, batch, [&](size_t bytes) -> float* {
        const OnDevice on_device(device_);
        float* p = nullptr;
        if (strata::rt::host_alloc((void**) &p, bytes, strata::rt::HostAllocPortable) == strata::rt::Ok) return p;
        (void) strata::rt::last_error();
        return nullptr;
    });
    if (!dst) {
        err = "dflash2: invalid deferred span or insufficient pinned memory";
        return nullptr;
    }
    if (!has_deferred() || pos0 != dpend_hi_) { dpend_lo_ = pos0; dpend_hi_ = pos0; }
    dpend_hi_ = pos0 + n;
    if (dpend_hi_ - dpend_lo_ > kRing2048) dpend_lo_ = dpend_hi_ - kRing2048;
    n_deferred_rows += n;
    return dst;
}

bool Dflash2Drafter::catch_up(int64_t upto, std::string& err) {
    if (!has_deferred()) return true;
    const Clock::time_point t0 = Clock::now();
    const OnDevice on_device(device_);
    const size_t row = taps_.size() * (size_t) N_;
    int64_t from = std::max<int64_t>(dpend_lo_, upto - (window_ - 1));
    upto = std::min<int64_t>(upto, dpend_hi_);
    int64_t replayed = 0;
    const int chunk_cap = std::max<int>(kRows, std::min<int>(strata::kernels::kVerifyLongT, CtxBatch::kB));
    while (from < upto) {
        const int m = (int) std::min<int64_t>(chunk_cap, upto - from);
        if (!context_wait(err)) return false;
        // Split only the transport. Context receives the original m rows at once.
        for (int done = 0; done < m;) {
            const int part = std::min(m - done, dpend_.contiguous(from + done));
            const float* src = deferred_row(from + done);
            if (!src || strata::rt::memcpy_async(landing_ + (size_t) done * row, src, (size_t) part * row * sizeof(float),
                                        strata::rt::CopyHostToDevice, cs_) != strata::rt::Ok) {
                err = "dflash2: the deferred rows' upload";
                return false;
            }
            done += part;
        }
        if (!context(landing_, m, from, err)) return false;   // (waits for the stream, so the next chunk may reuse the landing)
        from += m;
        replayed += m;
    }
    dpend_lo_ = std::max<int64_t>(upto, dpend_lo_);
    if (dpend_lo_ >= dpend_hi_) dpend_lo_ = dpend_hi_ = 0;
    ++n_catchups;
    n_catchup_rows += replayed;
    ms_catchup += ms_since(t0);
    return true;
}

void Dflash2Drafter::set_max_drafts(int n) {
    n = std::max(1, std::min(n, drafts_));
    if (n == ndraft_) return;
    const OnDevice on_device(device_);
    strata::rt::device_sync();
    for (auto& e : exec_)
        if (e) { strata::rt::graph_exec_destroy(e); e = nullptr; }
    for (auto& e : exec_tree_)
        if (e) { strata::rt::graph_exec_destroy(e); e = nullptr; }
    graph_taps_ = nullptr;
    ndraft_ = n;
}

void Dflash2Drafter::set_tree_mode(bool on, bool tail_sink) {
    if (on == tree_mode_ && tail_sink == tree_sink_) return;
    if (tail_sink != tree_sink_) {
        const OnDevice on_device(device_);
        strata::rt::device_sync();
        for (auto& e : exec_tree_)
            if (e) { strata::rt::graph_exec_destroy(e); e = nullptr; }
    }
    tree_mode_ = on;
    tree_sink_ = tail_sink;
}

void Dflash2Drafter::set_tree16_mode(bool on, bool tail_sink) {
    if (on == tree16_mode_ && on == tree_mode_ && tail_sink == tree_sink_) return;
    if (device_ >= 0) {
        const OnDevice on_device(device_);
        strata::rt::device_sync();
        for (auto& e : exec_tree_)
            if (e) { strata::rt::graph_exec_destroy(e); e = nullptr; }
    }
    tree16_mode_ = on;
    tree_mode_ = on;
    tree_sink_ = tail_sink;
}

void Dflash2Drafter::last_tree(strata::spec::TreePlan& plan) const {
    plan = {};
    if (!tree_mode_ || h_out_ == nullptr) return;
    const int n_nodes = std::min(ndraft_ + 1, strata::spec::TreePlan::kMaxT);
    plan.T = n_nodes;
    const volatile int32_t* pi = h_out_;
    const volatile uint32_t* pu = reinterpret_cast<const volatile uint32_t*>(h_out_);
    const volatile float* pf = reinterpret_cast<const volatile float*>(h_out_);
    if (tree16_mode_) {
        for (int u = 0; u < n_nodes; ++u) {
            plan.tok[u] = pi[128 + u];
            plan.parent[u] = pi[144 + u];
            plan.depth[u] = pi[160 + u];
            plan.anc_mask[u] = pu[176 + u];
            plan.reach[u] = pf[192 + u];
        }
        return;
    }
    for (int u = 0; u < n_nodes; ++u) {
        plan.tok[u] = pi[32 + u];
        plan.parent[u] = pi[40 + u];
        plan.depth[u] = pi[48 + u];
        plan.anc_mask[u] = pu[56 + u];
        plan.reach[u] = pf[64 + u];
    }
}

void Dflash2Drafter::last_tree16(strata::spec::TreePlan16& plan) const {
    plan = {};
    if (!tree16_mode_ || h_out_ == nullptr) return;
    const int kN = std::min<int>(strata::spec::TreePlan16::kMaxT, strata::kernels::kWindowMaxT);
    plan.T = kN;
    const volatile int32_t* pi = h_out_;
    const volatile uint32_t* pu = reinterpret_cast<const volatile uint32_t*>(h_out_);
    const volatile float* pf = reinterpret_cast<const volatile float*>(h_out_);
    for (int u = 0; u < kN; ++u) {
        plan.tok[u] = pi[128 + u];
        plan.parent[u] = pi[160 + u];
        plan.depth[u] = pi[192 + u];
        plan.anc_mask[u] = pu[224 + u];
        plan.reach[u] = pf[256 + u];
    }
}

bool Dflash2Drafter::prepare(const float* taps, std::string& err) {
    if (!bound_) { err = "dflash2: not bound"; return false; }
    if (prof_ != nullptr) return true;   // the profile runs without graphs
    const OnDevice on_device(device_);
    const Clock::time_point t0 = Clock::now();
    if (split_block_ && (strata::rt::memset_async(qn_, 0, kRows * NH_ * HD_ * sizeof(float), cs_) != strata::rt::Ok ||
        strata::rt::memset_async(kblk_, 0, kRows * NKV_ * HD_ * sizeof(float), cs_) != strata::rt::Ok ||
        strata::rt::memset_async(v_, 0, kRows * NKV_ * HD_ * sizeof(float), cs_) != strata::rt::Ok)) {
        err = "DFlash2 attention padding"; return false;
    }
    for (int i = 0; i < block_rows_; ++i) { h_meta_[i] = i; h_meta_[kMetaBlkPos + i] = i; }
    for (int n = 0; n <= block_rows_; ++n)
        if (!capture(n, taps, err)) return false;
    graph_taps_ = taps;
    ms_capture = ms_since(t0);
    return true;
}


// ---- ring log -----------------------------------------------------------------------------------------------------------------------------------------
// The ring holds the last 2064 positions of the lineage it was filled for.  Resuming a prompt below the highest position written (a repeated or rewound
// prefix, a parked conversation brought back) leaves the part of the first draft's window [n - 2047, resume) either overwritten by the later positions
// (the slots are position % 2064) or never written for this lineage.  The drafts are then poor until the window refills, and the engine said nothing for the
// first kind.  The K/V rows are a function of the quantized hidden rows (codes and block scales after hidden_norm) alone, so those rows are logged as the
// updates make them, per lineage, and a rebuild runs record_kv over them: the same kernels on the
// same bytes, so the rebuilt K/V rows are bitwise those of the original update.
bool Dflash2Drafter::Lineage::logged(int64_t pos) const {
    const size_t c = (size_t) (pos / kLogChunk);
    return pos >= 0 && c < chunks.size() && chunks[c] && chunks[c]->ok[(size_t) (pos % kLogChunk)] != 0;
}

uint64_t Dflash2Drafter::Lineage::bytes() const {
    uint64_t b = (uint64_t) hist.capacity() * 4;
    for (const auto& c : chunks)
        if (c) b += c->q.size() + c->d.size() * 4 + c->ok.size();
    return b;
}

Dflash2Drafter::LogChunk& Dflash2Drafter::Lineage::writable(size_t chunk, int width) {
    if (chunks.size() <= chunk) chunks.resize(chunk + 1);
    if (!chunks[chunk]) {
        auto c = std::make_shared<LogChunk>();
        c->q.assign((size_t) kLogChunk * width, 0);
        c->d.assign((size_t) kLogChunk * (width / 32), 0.0f);
        c->ok.assign((size_t) kLogChunk, 0);
        chunks[chunk] = std::move(c);
    } else if (chunks[chunk].use_count() > 1) {
        chunks[chunk] = std::make_shared<LogChunk>(*chunks[chunk]);   // copy on write: a stashed copy keeps the old rows
    }
    return *chunks[chunk];
}

void Dflash2Drafter::Lineage::truncate(int64_t keep, int width) {
    keep = std::max<int64_t>(0, keep);
    const size_t c0 = (size_t) (keep / kLogChunk);
    for (size_t c = c0 + 1; c < chunks.size(); ++c) chunks[c].reset();
    if (chunks.size() > c0 + 1) chunks.resize(c0 + 1);
    if (c0 < chunks.size() && chunks[c0]) {
        if (keep % kLogChunk == 0) {
            chunks[c0].reset();
        } else {
            LogChunk& ch = writable(c0, width);
            for (int i = (int) (keep % kLogChunk); i < kLogChunk; ++i) ch.ok[(size_t) i] = 0;
        }
    }
}

uint64_t Dflash2Drafter::ring_log_bytes() const { return cur_.bytes(); }
uint64_t Dflash2Drafter::ring_stash_bytes() const {
    uint64_t b = 0;
    for (const Lineage& l : stash_) b += l.bytes();
    return b;
}

// The log is OFF until this has allocated its pinned staging: a drafter that never ran alloc() (a --parallel slot's clone) keeps the old behaviour instead of
// copying into a null staging buffer. Callable again by a clone's allocation, on the drafter's device.
void Dflash2Drafter::init_ring_log() {
    const OnDevice on_device(device_);
    for (int64_t& t : slot_pos_) t = -1;
    const char* off = std::getenv("STRATA_DF2_RING_LOG");
    if (off && off[0] == '0') { log_on_ = false; return; }
    if (const char* e = std::getenv("STRATA_DF2_LOG_MIB"); e && e[0]) stash_budget_ = (uint64_t) std::max(0, std::atoi(e)) << 20;
    if (h_logq_ == nullptr && strata::rt::host_alloc((void**) &h_logq_, (size_t) block_rows_ * N_, strata::rt::HostAllocDefault) != strata::rt::Ok) h_logq_ = nullptr;
    if (h_logd_ == nullptr && strata::rt::host_alloc((void**) &h_logd_, (size_t) block_rows_ * (N_ / 32) * 4, strata::rt::HostAllocDefault) != strata::rt::Ok) h_logd_ = nullptr;
    log_on_ = h_logq_ != nullptr && h_logd_ != nullptr;
    if (!log_on_) {
        (void) strata::rt::last_error();
        std::fprintf(stderr, "strata dflash2: the ring log's staging does not fit in pinned memory: the log is off\n");
    }
}

void Dflash2Drafter::reset() {
    clear_deferred();
    have_ctx_ = 0;
    cur_ = Lineage{};
    stash_.clear();
    invalidate_ring();
    shortlist_reset_live();
}

void Dflash2Drafter::shortlist_reset_live() {
    if (!short_live_on_ || short_i8_ == nullptr || short_n_dev_ == nullptr) return;
    for (int32_t id : short_live_list_) {
        if (id >= 0 && (size_t) id < short_in_live_.size()) short_in_live_[(size_t) id] = 0u;
    }
    short_live_list_.clear();
    short_live_ = 0;
    const OnDevice on_device(device_);
    (void) strata::rt::memcpy(short_n_dev_, &short_base_, sizeof(int32_t), strata::rt::CopyHostToDevice);
}

void Dflash2Drafter::shortlist_observe_tokens(const int32_t* toks, int64_t n) {
    (void) toks; (void) n;
}

void Dflash2Drafter::discard_live() {
    clear_deferred();
    have_ctx_ = 0;
    stash_push(std::move(cur_));
    cur_ = Lineage{};
    invalidate_ring();
}

void Dflash2Drafter::copy_log_state_from(const Dflash2Drafter& src) {
    if (this != &src && log_on_ && !cur_.chunks.empty()) {
        stash_push(std::move(cur_));
    }
    cur_.hist = src.cur_.hist;
    cur_.chunks = src.cur_.chunks;
    std::memcpy(slot_pos_, src.slot_pos_, sizeof(slot_pos_));
    epoch_ = src.epoch_;
    ring_hi_ = src.ring_hi_;
    have_ctx_ = src.have_ctx_;
}

void Dflash2Drafter::invalidate_ring() {
    ++epoch_;
    ring_hi_ = 0;
    for (int64_t& t : slot_pos_) t = -1;
    if (sparse_kv_on_) reset_long_pool(1);
}

void Dflash2Drafter::reset_long_pool(int prompt_stride) {
    if (!sparse_kv_on_) return;
    const OnDevice on_device(device_);
    long_cursor_ = 0;
    long_stride_ = std::max(1, prompt_stride);
    qsa_sel_row_ = nullptr;
    qsa_sel_cap_ = 0;
    if (pos_to_slot_) strata::rt::memset_async(pos_to_slot_, 0xff, (size_t) kPosMapCap * sizeof(int32_t), cs_);
    if (d_nlong_) strata::rt::memset_async(d_nlong_, 0, sizeof(int32_t), cs_);
}

bool Dflash2Drafter::context_long(const float* taps, int64_t n, int64_t pos0, int stride, std::string& err) {
    if (!sparse_kv_on_ || n <= 0) return true;
    if (!context_wait(err)) return false;
    const OnDevice on_device(device_);
    const int tap_n = (int) taps_.size() * N_;
    if (!ensure_ctx_batch(err)) return false;
    auto* cb = ctx_batch_;
    const int B = std::min(cb->batch_b, 1024);
    try {
        for (int64_t r0 = 0; r0 < n; r0 += B) {
            const int m = (int) std::min<int64_t>(B, n - r0);
            const int slot0 = long_cursor_ % long_cap_;
            kernels::df2_iota_pos_strided(cb->pos, d_long_slots_tmp_, (int32_t) (pos0 + r0 * stride), stride, slot0, long_cap_, m, cs_);
            kernels::df2_quant_rows(taps + (size_t) r0 * (size_t) tap_n, tap_n, m, cb->xqc, cb->xdc, cs_);
            gemm({"fc.weight"}, {cb->fcy}, m, cs_, cb->xqc, cb->xdc, /*prefer_tc=*/true);
            kernels::df2_rms_quant(cb->fcy, f32("hidden_norm.weight"), nullptr, m, N_, eps_, cb->xqc, cb->xdc, cs_);
            kernels::df2_rope_table_inv(cb->pos, m, rope_inv_, cb->rt, cs_);
            for (int l = 0; l < L_; ++l) {
                const std::string p = "layers." + std::to_string(l) + ".";
                const std::string kp = p + "self_attn.k_proj.weight", vp = p + "self_attn.v_proj.weight";
                gemm({kp.c_str(), vp.c_str()}, {cb->kc, cb->vc}, m, cs_, cb->xqc, cb->xdc, /*prefer_tc=*/true);
                kernels::df2_kv_pool_write_bf16(cb->kc, cb->vc, f32(p + "self_attn.k_norm.weight"), cb->pos, d_long_slots_tmp_, cb->rt,
                                                kpool_[l], vpool_[l], long_cap_, m, NKV_, eps_, pos_to_slot_, kPosMapCap, cs_);
            }
            long_cursor_ += m;
        }
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    if (strata::rt::stream_sync(cs_) != strata::rt::Ok) {
        err = std::string("dflash2 context_long: ") + strata::rt::error_string(strata::rt::last_error());
        return false;
    }
    return true;
}

void Dflash2Drafter::stash_push(Lineage&& l) {
    if (!log_on_ || stash_budget_ == 0 || l.hist.size() < 128 || l.chunks.empty()) return;
    stash_.push_back(std::move(l));
    ++ring_stats.stash_stores;
    uint64_t total = ring_stash_bytes();
    while (!stash_.empty() && total > stash_budget_) {
        total -= std::min(total, stash_.front().bytes());
        stash_.pop_front();
        ++ring_stats.stash_evictions;
    }
}

void Dflash2Drafter::log_stage(int64_t pos0, int n) {
    if (!log_on_) return;
    pend_pos0_ = pos0;
    pend_n_ = n;
    for (int i = 0; i < n; ++i) slot_pos_[(size_t) ((pos0 + i) % kRing)] = ((int64_t) epoch_ << 32) | (pos0 + i);
}

void Dflash2Drafter::log_flush() {
    if (!log_on_ || pend_pos0_ < 0) return;
    log_rows(pend_pos0_, pend_n_, h_logq_, h_logd_);
    pend_pos0_ = -1;
}

void Dflash2Drafter::log_rows(int64_t pos0, int n, const int8_t* q, const float* d) {
    const size_t blocks = N_ / 32;
    for (int i = 0; i < n; ++i) {
        const int64_t pos = pos0 + i;
        LogChunk& ch = cur_.writable((size_t) (pos / kLogChunk), N_);
        const size_t r = (size_t) (pos % kLogChunk);
        std::memcpy(&ch.q[r * N_], q + (size_t) i * N_, N_);
        std::memcpy(&ch.d[r * blocks], d + (size_t) i * blocks, blocks * sizeof(float));
        ch.ok[r] = 1;
    }
}

bool Dflash2Drafter::rebuild(int64_t lo, int64_t hi, int64_t* rebuilt, int64_t* missing, std::string& err) {
    *rebuilt = 0;
    *missing = 0;
    std::vector<int32_t> pos;
    for (int64_t p = lo; p < hi; ++p) {
        if (slot_pos_[(size_t) (p % kRing)] == (((int64_t) epoch_ << 32) | p)) continue;   // the ring already holds this row
        if (cur_.logged(p)) pos.push_back((int32_t) p);
        else {
            if (++*missing <= 8 && std::getenv("STRATA_DF2_RING_STATS") != nullptr) std::fprintf(stderr, "strata dflash2 ring: position %lld was never logged (hist %zu)\n", (long long) p, cur_.hist.size());
        }
    }
    if (pos.empty()) return true;
    const OnDevice on_device(device_);
    const size_t rows = pos.size();
    const size_t blocks = N_ / 32;
    const size_t cap = (size_t) kRing;   // a window is at most 2048 rows
    if (rb_q_ == nullptr) {
        if (strata::rt::malloc((void**) &rb_q_, (cap + block_rows_) * N_) != strata::rt::Ok || strata::rt::malloc((void**) &rb_d_, (cap + block_rows_) * blocks * sizeof(float)) != strata::rt::Ok ||
            strata::rt::malloc((void**) &rb_pos_, (cap + block_rows_) * sizeof(int32_t)) != strata::rt::Ok) {
            if (rb_q_) strata::rt::free(rb_q_);
            if (rb_d_) strata::rt::free(rb_d_);
            rb_q_ = nullptr; rb_d_ = nullptr; rb_pos_ = nullptr;
            (void) strata::rt::last_error();
            err = "dflash2: the ring rebuild's scratch does not fit";
            return false;
        }
        strata::rt::memset_async(rb_q_, 0, (cap + block_rows_) * N_, cs_);
        strata::rt::memset_async(rb_d_, 0, (cap + block_rows_) * blocks * sizeof(float), cs_);
        rb_bytes_ = (cap + block_rows_) * (N_ + blocks * sizeof(float) + sizeof(int32_t));
        vram_ += rb_bytes_;
    }
    std::vector<int8_t> q(rows * N_);
    std::vector<float> d(rows * blocks);
    for (size_t i = 0; i < rows; ++i) {
        const int64_t p = pos[i];
        const LogChunk& ch = *cur_.chunks[(size_t) (p / kLogChunk)];
        const size_t r = (size_t) (p % kLogChunk);
        std::memcpy(&q[i * N_], &ch.q[r * N_], N_);
        std::memcpy(&d[i * blocks], &ch.d[r * blocks], blocks * sizeof(float));
    }
    h_meta_[kMetaEpoch] = epoch_;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    kernels::copy_i32_from_mapped(d_meta_, m_meta_, kMetaWords, cs_);
    strata::rt::memcpy_async(rb_q_, q.data(), q.size(), strata::rt::CopyHostToDevice, cs_);
    strata::rt::memcpy_async(rb_d_, d.data(), d.size() * sizeof(float), strata::rt::CopyHostToDevice, cs_);
    strata::rt::memcpy_async(rb_pos_, pos.data(), rows * sizeof(int32_t), strata::rt::CopyHostToDevice, cs_);
    // (the host vectors die with this scope: wait for the copies)
    if (strata::rt::stream_sync(cs_) != strata::rt::Ok) { err = std::string("dflash2: ring rebuild: ") + strata::rt::error_string(strata::rt::last_error()); return false; }
    static const bool batch_on = [] {
        const char* e = std::getenv("STRATA_DF2_CTX_BATCH");
        return !(e && e[0] == '0');
    }();
    const bool was_fork = fork_;
    fork_ = false;
    bool ok = true;
    if (batch_on && rows > (size_t) block_rows_ && prof_ == nullptr && ensure_ctx_batch(err)) {
        auto* cb = ctx_batch_;
        const size_t B = (size_t) cb->batch_b;
        try {
            for (size_t r0 = 0; r0 < rows; r0 += B) {
                const int m = (int) std::min<size_t>(B, rows - r0);
                const uint8_t* xq_r = reinterpret_cast<const uint8_t*>(rb_q_) + r0 * N_;
                const float* xd_r = rb_d_ + r0 * blocks;
                const int32_t* pos_r = rb_pos_ + r0;
                kernels::df2_rope_table_inv(pos_r, m, rope_inv_, cb->rt, cs_);
                for (int l = 0; l < L_; ++l) {
                    const std::string p = "layers." + std::to_string(l) + ".";
                    const std::string kp = p + "self_attn.k_proj.weight", vp = p + "self_attn.v_proj.weight";
                    gemm({kp.c_str(), vp.c_str()}, {cb->kc, cb->vc}, m, cs_, xq_r, xd_r, /*prefer_tc=*/true);
                    if (ring_bf16_)
                        kernels::df2_kv_ring_bf16(cb->kc, cb->vc, f32(p + "self_attn.k_norm.weight"), pos_r, cb->rt,
                                                  static_cast<uint16_t*>(kring_[l]), static_cast<uint16_t*>(vring_[l]), kRing, m, NKV_, eps_, cs_, tag_, d_meta_ + kMetaEpoch);
                    else
                        kernels::df2_kv_ring(cb->kc, cb->vc, f32(p + "self_attn.k_norm.weight"), pos_r, cb->rt,
                                             static_cast<float*>(kring_[l]), static_cast<float*>(vring_[l]), kRing, m, NKV_, eps_, cs_, tag_, d_meta_ + kMetaEpoch);
                }
            }
        } catch (const std::exception& e) {
            err = e.what();
            ok = false;
        }
    } else {
        for (size_t r0 = 0; ok && r0 < rows; r0 += block_rows_) {
            const int m = (int) std::min<size_t>(block_rows_, rows - r0);
            try { kernels::df2_rope_table_inv(rb_pos_ + r0, m, rope_inv_, rt_ctx_, cs_); } catch (const std::exception& e) { err = e.what(); ok = false; break; }
            ok = record_kv(m, cs_, reinterpret_cast<const uint8_t*>(rb_q_) + r0 * N_, rb_d_ + r0 * blocks, rb_pos_ + r0, err);
        }
    }
    fork_ = was_fork;
    if (!ok) return false;
    if (strata::rt::stream_sync(cs_) != strata::rt::Ok) { err = std::string("dflash2: ring rebuild: ") + strata::rt::error_string(strata::rt::last_error()); return false; }
    for (int32_t p : pos) slot_pos_[(size_t) (p % kRing)] = ((int64_t) epoch_ << 32) | p;
    *rebuilt = (int64_t) rows;
    return true;
}

bool Dflash2Drafter::begin_request(const int32_t* ids, int64_t n, int64_t resume, bool* cold) {
    resume = std::max<int64_t>(0, std::min(resume, n));
    if (cold) *cold = false;
    ++ring_stats.requests;
    last_rebuilt = last_missing = 0;
    last_ms = 0;
    last_swapped = false;
    std::string err;
    (void) context_wait(err);
    const Clock::time_point t0 = Clock::now();
    auto lcp_of = [&](const std::vector<int32_t>& h) {
        int64_t l = 0;
        const int64_t lim = std::min<int64_t>((int64_t) h.size(), resume);
        while (l < lim && h[(size_t) l] == ids[l]) ++l;
        return l;
    };
    if (!log_on_) {   // the pre-log rule: a history that does not cover the resumed prefix starts the ring over
        const int64_t lcp = lcp_of(cur_.hist);
        const bool stale = ring_hi_ > lcp && lcp < resume;
        if (stale) { ++epoch_; ring_hi_ = 0; }
        if (cold) *cold = stale;
        cur_.hist.assign(ids, ids + resume);
        shortlist_reset_live();
        shortlist_observe_tokens(ids, n);
        return true;
    }
    bool covered = lcp_of(cur_.hist) >= resume;
    bool swapped = false;
    if (!covered) {   // a parked lineage may be the one this request resumes
        for (size_t i = stash_.size(); i-- > 0;) {
            if (lcp_of(stash_[i].hist) < resume) continue;
            Lineage got = std::move(stash_[i]);
            stash_.erase(stash_.begin() + (std::ptrdiff_t) i);
            stash_push(std::move(cur_));
            cur_ = std::move(got);
            invalidate_ring();
            covered = swapped = true;
            ++ring_stats.stash_hits;
            break;
        }
    }
    if (!covered) {   // another conversation: the live lineage is parked, this one starts empty
        stash_push(std::move(cur_));
        cur_ = Lineage{};
        invalidate_ring();
        ++ring_stats.cold_starts;
    } else if ((int64_t) cur_.hist.size() >= resume + 128) {
        // the rows past `resume` are about to be rewritten (a rewound or branching request): keep the old branch as it is, sharing the log's chunks
        Lineage copy;
        copy.hist = cur_.hist;
        copy.chunks = cur_.chunks;
        stash_push(std::move(copy));
    }
    if ((int64_t) cur_.hist.size() > resume) { cur_.hist.resize((size_t) resume); cur_.truncate(resume, N_); }
    if (!covered) cur_.hist.assign(ids, ids + resume);
    // the window the first draft reads, below `resume` (the prompt's own taps cover [resume, n)): every slot that does not hold its row is rebuilt from the log
    int64_t rebuilt = 0, missing = 0;
    const int64_t lo = std::max<int64_t>(0, n - (window_ - 1)), hi = resume;
    if (hi > lo) {
        if (!rebuild(lo, hi, &rebuilt, &missing, err)) {
            std::fprintf(stderr, "strata dflash2: %s: the ring starts over for this request\n", err.c_str());
            invalidate_ring();
            missing = hi - lo;
            rebuilt = 0;
        }
    }
    static const bool verbose = std::getenv("STRATA_DF2_RING_STATS") != nullptr;
    if (verbose)
        std::fprintf(stderr, "strata dflash2 ring: request %lld resume %lld of %lld: live log %.1f MiB (%lld positions), parked %zu lineages %.1f MiB, rebuilt %lld rows (missing %lld) in %.2f ms%s\n",
                     (long long) ring_stats.requests, (long long) resume, (long long) n, (double) cur_.bytes() / 1048576.0, (long long) cur_.hist.size(), stash_.size(),
                     (double) ring_stash_bytes() / 1048576.0, (long long) rebuilt, (long long) missing, ms_since(t0), swapped ? " (swapped in)" : "");
    ring_stats.rows_rebuilt += rebuilt;
    ring_stats.rows_missing += missing;
    if (rebuilt > 0) ++ring_stats.rebuilds;
    const double ms = ms_since(t0);
    if (rebuilt > 0) ring_stats.ms_rebuild += ms;
    if (swapped) ring_stats.ms_swap += ms;
    if (cold) *cold = missing > 0;
    last_rebuilt = rebuilt;
    last_missing = missing;
    last_ms = ms;
    last_swapped = swapped;
    shortlist_reset_live();
    shortlist_observe_tokens(ids, n);
    return true;
}

void Dflash2Drafter::note_rows(const int32_t* toks, int64_t n, int64_t pos0) {
    if (pos0 < 0) return;
    if ((int64_t) cur_.hist.size() > pos0) { cur_.hist.resize((size_t) pos0); if (log_on_) cur_.truncate(pos0, N_); }
    if ((int64_t) cur_.hist.size() < pos0) return;   // a gap: the history stops being a prefix, so it stays where it is (the next begin_request starts over)
    cur_.hist.insert(cur_.hist.end(), toks, toks + n);
    shortlist_observe_tokens(toks, n);
}

bool Dflash2Drafter::context(const float* taps, int64_t n, int64_t pos0, std::string& err) {
    if (!context_wait(err)) return false;
    const OnDevice on_device(device_);
    const int tap_n = (int) taps_.size() * N_;
    static const bool batch_on = [] {
        const char* e = std::getenv("STRATA_DF2_CTX_BATCH");
        return !(e && e[0] == '0');
    }();
    if (batch_on && n > block_rows_ && prof_ == nullptr && ensure_ctx_batch(err)) {
        auto* cb = ctx_batch_;
        const int B = cb->batch_b;
        h_meta_[kMetaEpoch] = epoch_;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        kernels::copy_i32_from_mapped(d_meta_, m_meta_, kMetaWords, cs_);

        bool slot_pend[2] = {false, false};
        int64_t slot_p0[2] = {-1, -1};
        int slot_cnt[2] = {0, 0};
        auto flush_slot = [&](int s) -> bool {
            if (!slot_pend[s]) return true;
            slot_pend[s] = false;
            if (strata::rt::event_sync(cb->ev[s]) != strata::rt::Ok) {
                err = std::string("dflash2: ") + strata::rt::error_string(strata::rt::last_error());
                return false;
            }
            if (log_on_) log_rows(slot_p0[s], slot_cnt[s], cb->h_logq[s], cb->h_logd[s]);
            return true;
        };

        try {
            int b_idx = 0;
            for (int64_t r0 = 0; r0 < n; r0 += B, ++b_idx) {
                const int m = (int) std::min<int64_t>(B, n - r0);
                const bool need_kv = (r0 + m) > (n - kRing);
                if (!log_on_ && !need_kv) continue;
                const int s = b_idx & 1;
                if (log_on_ && !flush_slot(s)) return false;

                kernels::df2_iota_pos(cb->pos, (int32_t) (pos0 + r0), m, cs_);
                kernels::df2_quant_rows(taps + (size_t) r0 * (size_t) tap_n, tap_n, m, cb->xqc, cb->xdc, cs_);
                gemm({"fc.weight"}, {cb->fcy}, m, cs_, cb->xqc, cb->xdc, /*prefer_tc=*/true);
                kernels::df2_rms_quant(cb->fcy, f32("hidden_norm.weight"), nullptr, m, N_, eps_, cb->xqc, cb->xdc, cs_);
                if (log_on_) {
                    strata::rt::memcpy_async(cb->h_logq[s], cb->xqc, (size_t) m * N_, strata::rt::CopyDeviceToHost, cs_);
                    strata::rt::memcpy_async(cb->h_logd[s], cb->xdc, (size_t) m * (N_ / 32) * sizeof(float), strata::rt::CopyDeviceToHost, cs_);
                    strata::rt::event_record(cb->ev[s], cs_);
                    slot_pend[s] = true;
                    slot_p0[s] = pos0 + r0;
                    slot_cnt[s] = m;
                }
                if (need_kv) {
                    kernels::df2_rope_table_inv(cb->pos, m, rope_inv_, cb->rt, cs_);
                    for (int l = 0; l < L_; ++l) {
                        const std::string p = "layers." + std::to_string(l) + ".";
                        const std::string kp = p + "self_attn.k_proj.weight", vp = p + "self_attn.v_proj.weight";
                        gemm({kp.c_str(), vp.c_str()}, {cb->kc, cb->vc}, m, cs_, cb->xqc, cb->xdc, /*prefer_tc=*/true);
                        if (ring_bf16_ && sparse_kv_on_ && kpool_[l] != nullptr) {
                            if (l == 0) {
                                h_meta_[kMetaLongCursor] = long_cursor_ % long_cap_;
                                std::atomic_thread_fence(std::memory_order_seq_cst);
                                kernels::copy_i32_from_mapped(d_meta_ + kMetaLongCursor, m_meta_ + kMetaLongCursor, 1, cs_);
                            }
                            kernels::df2_kv_ring_bf16_dual(cb->kc, cb->vc, f32(p + "self_attn.k_norm.weight"), cb->pos, cb->rt,
                                                           static_cast<uint16_t*>(kring_[l]), static_cast<uint16_t*>(vring_[l]), kRing,
                                                           kpool_[l], vpool_[l], long_cap_, d_meta_ + kMetaLongCursor, pos_to_slot_, kPosMapCap,
                                                           m, NKV_, eps_, cs_, tag_, d_meta_ + kMetaEpoch);
                        } else if (ring_bf16_)
                            kernels::df2_kv_ring_bf16(cb->kc, cb->vc, f32(p + "self_attn.k_norm.weight"), cb->pos, cb->rt,
                                                      static_cast<uint16_t*>(kring_[l]), static_cast<uint16_t*>(vring_[l]), kRing, m, NKV_, eps_, cs_, tag_, d_meta_ + kMetaEpoch);
                        else
                            kernels::df2_kv_ring(cb->kc, cb->vc, f32(p + "self_attn.k_norm.weight"), cb->pos, cb->rt,
                                                 static_cast<float*>(kring_[l]), static_cast<float*>(vring_[l]), kRing, m, NKV_, eps_, cs_, tag_, d_meta_ + kMetaEpoch);
                    }
                    if (sparse_kv_on_) long_cursor_ += m;
                    for (int i = 0; i < m; ++i)
                        slot_pos_[(size_t) ((pos0 + r0 + i) % kRing)] = ((int64_t) epoch_ << 32) | (pos0 + r0 + i);
                }
            }
        } catch (const std::exception& e) {
            err = e.what();
            return false;
        }
        if (strata::rt::stream_sync(cs_) != strata::rt::Ok) {
            err = std::string("dflash2: ") + strata::rt::error_string(strata::rt::last_error());
            return false;
        }
        if (log_on_ && (!flush_slot(0) || !flush_slot(1))) return false;
        have_ctx_ = std::max<int64_t>(have_ctx_, pos0 + n);
        ring_hi_ = std::max<int64_t>(ring_hi_, pos0 + n);
        return true;
    }
    for (int64_t r0 = 0; r0 < n; r0 += block_rows_) {
        const int m = (int) std::min<int64_t>(block_rows_, n - r0);
        for (int i = 0; i < m; ++i) h_meta_[i] = (int32_t) (pos0 + r0 + i);
        h_meta_[kMetaEpoch] = epoch_;
        h_meta_[kMetaLongCursor] = sparse_kv_on_ ? (long_cursor_ % long_cap_) : -1;
        if (sparse_kv_on_) long_cursor_ += m;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        kernels::copy_i32_from_mapped(d_meta_, m_meta_, kMetaWords, cs_);
        log_stage(pos0 + r0, m);
        if (!record_context(taps + (size_t) r0 * (size_t) tap_n, m, cs_, err)) return false;
        if (strata::rt::stream_sync(cs_) != strata::rt::Ok) { err = std::string("dflash2: ") + strata::rt::error_string(strata::rt::last_error()); return false; }
        log_flush();
    }
    have_ctx_ = std::max<int64_t>(have_ctx_, pos0 + n);
    ring_hi_ = std::max<int64_t>(ring_hi_, pos0 + n);
    return true;
}

bool Dflash2Drafter::context_async(const float* taps, int64_t n, int64_t pos0, std::string& err) {
    if (n < 1) { err = "dflash2: context_async rows out of range"; return false; }
    if (n > block_rows_) return context(taps, n, pos0, err);
    if (!context_wait(err)) return false;   // h_meta_ is read by the queued copy: the previous call must be done
    const OnDevice on_device(device_);
    for (int i = 0; i < (int) n; ++i) h_meta_[i] = (int32_t) (pos0 + i);
    h_meta_[kMetaEpoch] = epoch_;
    h_meta_[kMetaLongCursor] = sparse_kv_on_ ? (long_cursor_ % long_cap_) : -1;
    if (sparse_kv_on_) long_cursor_ += (int) n;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    kernels::copy_i32_from_mapped(d_meta_, m_meta_, kMetaWords, cs_);
    log_stage(pos0, (int) n);
    if (!record_context(taps, (int) n, cs_, err)) return false;
    ctx_pending_ = true;
    have_ctx_ = std::max<int64_t>(have_ctx_, pos0 + n);
    ring_hi_ = std::max<int64_t>(ring_hi_, pos0 + n);
    return true;
}

bool Dflash2Drafter::context_wait(std::string& err) {
    if (!ctx_pending_) return true;
    ctx_pending_ = false;
    const OnDevice on_device(device_);
    if (strata::rt::stream_sync(cs_) != strata::rt::Ok) { err = std::string("dflash2: ") + strata::rt::error_string(strata::rt::last_error()); return false; }
    log_flush();
    return true;
}

bool Dflash2Drafter::draft(const float* taps, int n_new, int64_t pos0, int32_t anchor, int32_t* drafts, float* probs, std::string& err) {
    return draft_launch(taps, n_new, pos0, anchor, err) && draft_finish(drafts, probs, err);
}

bool Dflash2Drafter::draft_block_only(int64_t s, int32_t anchor, int32_t* drafts, float* probs, std::string& err) {
    if (!bound_) { err = "dflash2: not bound"; return false; }
    if (!context_wait(err)) return false;
    const OnDevice on_device(device_);
    strata::rt::GraphExec& ex = tree_mode_ ? exec_tree_[0] : exec_[0];
    if (!prof_ && !ex) {
        for (int i = 0; i < block_rows_; ++i) { h_meta_[i] = 0; h_meta_[kMetaBlkPos + i] = (int32_t) (s + i); }
        if (!capture(0, nullptr, err)) return false;
    }
    for (int i = 0; i < block_rows_; ++i) { h_meta_[i] = 0; h_meta_[kMetaBlkPos + i] = (int32_t) (s + i); }
    const int64_t kv_len = (have_ctx_ > 0) ? std::min<int64_t>(s, have_ctx_) : s;
    h_meta_[kMetaAnchorTok] = anchor;
    h_meta_[kMetaAnchorPos] = (int32_t) kv_len;   // bound KV ring attention strictly to valid target-tap slots [0..have_ctx_-1]
    h_meta_[kMetaEpoch] = epoch_;
    h_meta_[kMetaBlkTok] = anchor;
    for (int i = 1; i < block_rows_; ++i) h_meta_[kMetaBlkTok + i] = mask_token_;
    for (int i = 0; i < drafts_; ++i) { ((volatile int32_t*) h_out_)[i] = -1; }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (prof_) {
        kernels::copy_i32_from_mapped(d_meta_, m_meta_, kMetaWords, cs_);
        if (!record_block(cs_, err)) return false;
    } else if (strata::rt::graph_launch(ex, cs_) != strata::rt::Ok) {
        err = std::string("dflash2 draft_block_only: ") + strata::rt::error_string(strata::rt::last_error());
        return false;
    }
    if (strata::rt::stream_sync(cs_) != strata::rt::Ok) {
        err = std::string("dflash2 draft_block_only: ") + strata::rt::error_string(strata::rt::last_error());
        return false;
    }
    for (int i = 0; i < drafts_; ++i) {
        const bool made = i < ndraft_;
        drafts[i] = made ? ((volatile int32_t*) h_out_)[i] : 0;
        if (probs) probs[i] = made ? ((volatile float*) h_out_)[16 + i] : 0.0f;
    }
    return true;
}

bool Dflash2Drafter::draft_block_overlap(int64_t s_start, const int32_t* prefix_toks, int n_prefix,
                                         int32_t* drafts, float* probs, int& n_out, std::string& err) {
    n_out = 0;
    if (!bound_) { err = "dflash2: not bound"; return false; }
    if (!context_wait(err)) return false;
    if (prefix_toks == nullptr || n_prefix < 1 || n_prefix > 5) {
        err = "dflash2: invalid overlap prefix";
        return false;
    }
    if (n_prefix == 1) {
        if (!draft_block_only(s_start, prefix_toks[0], drafts, probs, err)) return false;
        n_out = ndraft_;
        return true;
    }
    const OnDevice on_device(device_);
    strata::rt::GraphExec& ex = tree_mode_ ? exec_tree_[0] : exec_[0];
    if (!prof_ && !ex) {
        for (int i = 0; i < block_rows_; ++i) { h_meta_[i] = 0; h_meta_[kMetaBlkPos + i] = (int32_t) (s_start + i); }
        if (!capture(0, nullptr, err)) return false;
    }
    for (int i = 0; i < block_rows_; ++i) { h_meta_[i] = 0; h_meta_[kMetaBlkPos + i] = (int32_t) (s_start + i); }
    const int64_t kv_len = (have_ctx_ > 0) ? std::min<int64_t>(s_start, have_ctx_) : s_start;
    h_meta_[kMetaAnchorTok] = prefix_toks[0];
    h_meta_[kMetaAnchorPos] = (int32_t) kv_len;
    h_meta_[kMetaEpoch] = epoch_;
    for (int i = 0; i < n_prefix; ++i) h_meta_[kMetaBlkTok + i] = prefix_toks[i];
    for (int i = n_prefix; i < block_rows_; ++i) h_meta_[kMetaBlkTok + i] = mask_token_;
    for (int i = 0; i < drafts_; ++i) { ((volatile int32_t*) h_out_)[i] = -1; }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (prof_) {
        kernels::copy_i32_from_mapped(d_meta_, m_meta_, kMetaWords, cs_);
        if (!record_block(cs_, err)) return false;
    } else if (strata::rt::graph_launch(ex, cs_) != strata::rt::Ok) {
        err = std::string("dflash2 draft_block_overlap: ") + strata::rt::error_string(strata::rt::last_error());
        return false;
    }
    if (strata::rt::stream_sync(cs_) != strata::rt::Ok) {
        err = std::string("dflash2 draft_block_overlap: ") + strata::rt::error_string(strata::rt::last_error());
        return false;
    }
    const int start_d = n_prefix - 1;   // row n_prefix is first MASK -> index n_prefix-1 in h_out_[0..ndraft_-1]
    for (int d = start_d; d < ndraft_; ++d) {
        drafts[n_out] = ((volatile int32_t*) h_out_)[d];
        if (probs) probs[n_out] = ((volatile float*) h_out_)[16 + d];
        ++n_out;
    }
    for (int i = n_out; i < drafts_; ++i) {
        drafts[i] = 0;
        if (probs) probs[i] = 0.0f;
    }
    return true;
}

bool Dflash2Drafter::draft_launch(const float* taps, int n_new, int64_t pos0, int32_t anchor, std::string& err) {
    if (!bound_) { err = "dflash2: not bound"; return false; }
    if (!context_wait(err)) return false;
    if (n_new < 1) { err = "dflash2: draft rows out of range"; return false; }
    const OnDevice on_device(device_);
    const Clock::time_point t0 = Clock::now();
    const bool wide = n_new > block_rows_;
    bool spec_ctx_hit = false;
    if (wide) {
        // Wide commit (e.g. --lookup-max-t 12/16 accepting > kRows tokens): flush all n_new context rows into
        // the KV ring + ring log first (bitwise identical to chunked record_context), then run block-only exec_[0].
        if (!context(taps, n_new, pos0, err)) return false;
    } else if (graph_taps_ != nullptr && graph_taps_ != taps) {
        err = "dflash2: the taps buffer moved after capture";
        return false;
    }
    const int g_idx = (wide || spec_ctx_hit) ? 0 : n_new;
    strata::rt::GraphExec& ex = tree_mode_ ? exec_tree_[g_idx] : exec_[g_idx];
    if (!prof_ && !ex) {
        // the staging must hold valid positions while the capture runs the (empty) kernels' parameter checks
        for (int i = 0; i < block_rows_; ++i) { h_meta_[i] = (int32_t) (pos0 + i); h_meta_[kMetaBlkPos + i] = (int32_t) (pos0 + n_new + i); }
        if (!capture(g_idx, taps, err)) return false;
        if (!wide && !spec_ctx_hit) graph_taps_ = taps;
    }
    const int64_t s = pos0 + n_new;
    for (int i = 0; i < block_rows_; ++i) { h_meta_[i] = (int32_t) (pos0 + std::min(i, n_new - 1)); h_meta_[kMetaBlkPos + i] = (int32_t) (s + i); }
    h_meta_[kMetaAnchorTok] = anchor;
    h_meta_[kMetaEpoch] = epoch_;
    h_meta_[kMetaAnchorPos] = (int32_t) s;
    h_meta_[kMetaLongCursor] = (!wide && sparse_kv_on_) ? (long_cursor_ % long_cap_) : -1;
    if (!wide && sparse_kv_on_) long_cursor_ += n_new;
    h_meta_[kMetaBlkTok] = anchor;
    for (int i = 1; i < block_rows_; ++i) h_meta_[kMetaBlkTok + i] = mask_token_;
    for (int i = 0; i < drafts_; ++i) { ((volatile int32_t*) h_out_)[i] = -1; }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (!wide && !spec_ctx_hit) log_stage(pos0, n_new);
    if (timing_) strata::rt::event_record(ev_a_, cs_);
    if (sparse_kv_on_ && d_sparse_slots_ != nullptr && d_nlong_ != nullptr && ksparse_all_ != nullptr) {
        kernels::copy_i32_from_mapped(d_meta_ + kMetaAnchorPos, m_meta_ + kMetaAnchorPos, 1, cs_);
        kernels::df2_build_sparse_slots(qsa_sel_row_, qsa_sel_cap_, pos_to_slot_, kPosMapCap,
                                        d_meta_ + kMetaAnchorPos, local_keep_, max_long_keys_, long_stride_,
                                        d_sparse_slots_, d_nlong_, cs_);
        kernels::df2_gather_rope_sparse_kv(kpool_, vpool_, long_cap_, d_sparse_slots_, d_nlong_,
                                           d_meta_ + kMetaAnchorPos, local_keep_, max_long_keys_, rope_inv_,
                                           ksparse_all_, vsparse_all_, L_, NKV_, cs_);
    }
    if (prof_) {   // the same round without its graph, an event after every stage
        strata::rt::stream_sync(cs_);
        for (strata::rt::Event e : prof_->ev) strata::rt::event_destroy(e);   // the stamps of context() calls are not a round
        prof_->ev.clear();
        prof_->name.clear();
        kernels::copy_i32_from_mapped(d_meta_, m_meta_, kMetaWords, cs_);
        stamp("start");
        if ((!wide && !record_context(taps, n_new, cs_, err)) || !record_block(cs_, err)) return false;
        prof_collect();
    } else {
        {
            if (strata::rt::graph_launch(ex, cs_) != strata::rt::Ok) {
                pend_pos0_ = -1;
                err = std::string("dflash2 draft: ") + strata::rt::error_string(strata::rt::last_error());
                return false;
            }
        }
    }
    if (timing_) strata::rt::event_record(ev_b_, cs_);
    (void) strata::rt::stream_query(cs_);
    launch_t0_ = t0;
    head_done_ = 0;
    pending_block_ = split_block_ && !tree_mode_ && !wide;
    partial_block_ = false;
    launch_n_ = n_new;
    launch_pos0_ = pos0;
    launched_ = true;
    return true;
}

void Dflash2Drafter::enable_shared_head() {
    split_head_ = blob_shared_ && !prof_ && N_ == 2048 && n_dvocab_ == 248320 && head_type_ == 14 && ndraft_ == 5 &&
        kernels::native_q8_1_il_bytes(N_, kRows) + 4096 >= kernels::native_q8_1_bytes(N_, 6);
    const char* mode = std::getenv("STRATA_DF2_ATTN_MODE");
    const char* flag = std::getenv("STRATA_AD102_TRUNK");
    split_block_ = split_head_ && flag && flag[0] == '1' && dflash2_causal_attention(mode ? mode : "", kGeometryName);
    for (const auto& tensor : tensors_)
        if (tensor.dtype == "q4_0" && tensor.name.find("_codebook") == std::string::npos) split_block_ = false;
}

bool Dflash2Drafter::finish_block(std::string& err) {
    if (!pending_block_ && !partial_block_) return true;
    if (!exec_[0] && !capture(0, landing_, err)) return false;
    if (strata::rt::graph_launch(exec_[0], cs_) != strata::rt::Ok) { err = "DFlash2 block replay"; return false; }
    pending_block_ = partial_block_ = false;
    return true;
}

bool Dflash2Drafter::joint_block(Dflash2Drafter** slots, std::string& err) {
    using namespace kernels;
    for (int index = 1; index < 3; ++index) {
        auto& slot = *slots[index];
        if (strata::rt::event_record(slot.ev_join_, slot.cs_) != strata::rt::Ok || strata::rt::stream_wait_event(cs_, slot.ev_join_, 0) != strata::rt::Ok) {
            err = "DFlash2 context join"; return false;
        }
    }
    if (slot_graph_ && (partners_[0] != slots[1] || partners_[1] != slots[2])) {
        strata::rt::graph_exec_destroy(slot_graph_);
        slot_graph_ = nullptr;
    }
    if (!slot_graph_) {
        if (strata::rt::stream_begin_capture(cs_, strata::rt::CaptureModeThreadLocal) != strata::rt::Ok) { err = "DFlash2 slot capture"; return false; }
        const int rows = 3;
        using Member = float* Dflash2Drafter::*;
        auto project = [&](std::initializer_list<std::pair<std::string, Member>> matrices, int columns) {
            Df2Slots args{};
            Df2Mat weights[3]{};
            int count = 0, width = 0;
            for (const auto& [name, output] : matrices) {
                const auto& tensor = find(name);
                width = tensor.cols;
                weights[count] = {blob_ + tensor.off, nullptr, (int)tensor.rows, false};
                for (int index = 0; index < 3; ++index) {
                    args.codes[index] = slots[index]->xqp_;
                    args.scales[index] = slots[index]->xdp_;
                    args.output[index][count] = slots[index]->*output;
                }
                ++count;
            }
            df2_slot_gemm(weights, count, args, width, columns, cs_);
        };
        auto each = [&](auto operation) {
            for (int index = 0; index < 3; ++index) operation(*slots[index]);
        };
        try {
            each([&](auto& slot) {
                slot.embed_(slot.d_meta_ + 24, kRows, slot.h_, cs_);
                df2_rms_quant(slot.h_, f32("layers.0.input_layernorm.weight"), slot.xn_, rows, N_, eps_, slot.xqp_, slot.xdp_, cs_);
            });
            for (int layer = 0; layer < L_; ++layer) {
                const std::string prefix = "layers." + std::to_string(layer) + ".";
                const auto* attention = f32(prefix + "attention_conv.base_kernel");
                const auto* mlp = f32(prefix + "mlp_conv.base_kernel");
                project({{prefix + "attention_conv.kernel_projection.weight", &Dflash2Drafter::dyn_}}, rows);
                each([&](auto& slot) {
                    df2_conv_quant(slot.xn_, slot.dyn_, conv_stride(), attention, rows, N_, group_, slot.xqp_, slot.xdp_, cs_);
                });
                project({{prefix + "self_attn.q_proj.weight", &Dflash2Drafter::q_},
                         {prefix + "self_attn.k_proj.weight", &Dflash2Drafter::k_},
                         {prefix + "self_attn.v_proj.weight", &Dflash2Drafter::v_}}, rows);
                each([&](auto& slot) {
                    df2_norm_rope_qk(slot.q_, slot.k_, f32(prefix + "self_attn.q_norm.weight"), f32(prefix + "self_attn.k_norm.weight"),
                                     slot.rt_blk_, slot.qn_, slot.kblk_, rows, NH_, NKV_, eps_, cs_);
                    if (ring_bf16_)
                        df2_attention_bf16(slot.qn_, static_cast<const uint16_t*>(slot.kring_[layer]), static_cast<const uint16_t*>(slot.vring_[layer]),
                            slot.kblk_, slot.v_, slot.d_meta_ + 17, kRing, window_, NH_, NKV_, slot.part_, slot.xqp_, slot.xdp_, cs_, slot.tag_, slot.d_meta_ + 18, true);
                    else
                        df2_attention(slot.qn_, static_cast<const float*>(slot.kring_[layer]), static_cast<const float*>(slot.vring_[layer]),
                            slot.kblk_, slot.v_, slot.d_meta_ + 17, kRing, window_, NH_, NKV_, slot.part_, slot.xqp_, slot.xdp_, cs_, slot.tag_, slot.d_meta_ + 18, true);
                });
                project({{prefix + "self_attn.o_proj.weight", &Dflash2Drafter::o_}}, rows);
                each([&](auto& slot) {
                    df2_conv_rms_quant(slot.o_, slot.dyn_ + conv_stride()/2, conv_stride(), attention + 2*N_, slot.h_,
                        f32(prefix + "post_attention_layernorm.weight"), slot.xn_, rows, N_, group_, eps_, slot.xqp_, slot.xdp_, cs_);
                });
                project({{prefix + "mlp_conv.kernel_projection.weight", &Dflash2Drafter::dyn_}}, rows);
                each([&](auto& slot) {
                    df2_conv_quant(slot.xn_, slot.dyn_, conv_stride(), mlp, rows, N_, group_, slot.xqp_, slot.xdp_, cs_);
                });
                project({{prefix + "mlp.gate_proj.weight", &Dflash2Drafter::gate_},
                         {prefix + "mlp.up_proj.weight", &Dflash2Drafter::up_}}, rows);
                each([&](auto& slot) { df2_swiglu_quant(slot.gate_, slot.up_, rows, I_, slot.xqp_, slot.xdp_, cs_); });
                project({{prefix + "mlp.down_proj.weight", &Dflash2Drafter::mlp_}}, rows);
                const bool last = layer + 1 == L_;
                const auto* gamma = f32(last ? "norm.weight" : "layers." + std::to_string(layer + 1) + ".input_layernorm.weight");
                each([&](auto& slot) {
                    df2_conv_rms_quant(slot.mlp_, slot.dyn_ + conv_stride()/2, conv_stride(), mlp + 2*N_, slot.h_,
                        gamma, last ? slot.fn_ : slot.xn_, rows, N_, group_, eps_, slot.xqp_, slot.xdp_, cs_);
                });
            }
            each([&](auto& slot) {
                native_quantize_q8_1(slot.fn_ + N_, slot.xq_, N_, rows-1, cs_);
                df2_quant_rows(slot.fn_ + N_, N_, rows-1, slot.xqp_, slot.xdp_, cs_);
            });
            project({{"candidate_selector.hidden_projection.weight", &Dflash2Drafter::hsel_}}, rows-1);
            const size_t bytes = native_q8_1_bytes(N_, 2);
            for (int index = 0; index < 3; ++index)
                if (strata::rt::memcpy_async(xil_ + index * bytes, slots[index]->xq_, bytes, strata::rt::CopyDeviceToDevice, cs_) != strata::rt::Ok)
                    throw std::runtime_error("DFlash2 joint head copy");
            native_mmvq(head_type_, head_w_, xil_, logits_, N_, (int)n_dvocab_, 6, cs_);
            df2_topk(logits_, (int)n_dvocab_, dvocab_, 6, topscratch_, topval_, toptok_, cs_);
            const auto& pred = find("candidate_selector.predecessor_codebook");
            const auto& succ = find("candidate_selector.successor_codebook");
            for (int index = 0; index < 3; ++index) {
                auto& slot = *slots[index];
                const int start = index * 2 * kDf2TopK;
                df2_select(slot.hsel_, topval_ + start, toptok_ + start, reinterpret_cast<const uint16_t*>(blob_ + pred.off),
                    reinterpret_cast<const uint16_t*>(blob_ + succ.off), rank_, 2, slot.d_meta_ + 16,
                    slot.out_tok_, slot.out_prob_, cs_, pred.dtype == "q4_0", reinterpret_cast<float*>(slot.topscratch_));
            }
        } catch (const std::exception& exception) {
            err = exception.what();
            strata::rt::Graph failed = nullptr;
            strata::rt::stream_end_capture(cs_, &failed);
            if (failed) strata::rt::graph_destroy(failed);
            return false;
        }
        strata::rt::Graph graph = nullptr;
        auto status = strata::rt::stream_end_capture(cs_, &graph);
        if (status == strata::rt::Ok) status = strata::rt::graph_instantiate(&slot_graph_, graph, 0);
        if (graph) strata::rt::graph_destroy(graph);
        if (status != strata::rt::Ok) { err = strata::rt::error_string(status); return false; }
        partners_[0] = slots[1];
        partners_[1] = slots[2];
    }
    if (strata::rt::graph_launch(slot_graph_, cs_) != strata::rt::Ok) { err = "DFlash2 joint replay"; return false; }
    if (strata::rt::stream_sync(cs_) != strata::rt::Ok) { err = "DFlash2 joint completion"; return false; }
    for (int index = 0; index < 3; ++index) {
        slots[index]->pending_block_ = false;
        slots[index]->partial_block_ = true;
        slots[index]->head_done_ = 2;
    }
    return true;
}

void Dflash2Drafter::select_head(const float* logits, int count, strata::rt::Stream stream) {
    const auto& pred = find("candidate_selector.predecessor_codebook");
    const auto& succ = find("candidate_selector.successor_codebook");
    kernels::df2_topk(logits, (int)n_dvocab_, dvocab_, count, topscratch_, topval_, toptok_, stream);
    kernels::df2_select(hsel_, topval_, toptok_, reinterpret_cast<const uint16_t*>(blob_ + pred.off),
        reinterpret_cast<const uint16_t*>(blob_ + succ.off), rank_, count, d_meta_ + 16,
        out_tok_, out_prob_, stream, pred.dtype == "q4_0", reinterpret_cast<float*>(topscratch_));
    head_done_ = count;
}

bool Dflash2Drafter::shared_head(Dflash2Drafter** slots, int count, std::string& err) {
    if (count < 2 || count > 3) return true;
    auto& lead = *slots[0];
    for (int index = 0; index < count; ++index) {
        auto& slot = *slots[index];
        if (!slot.split_head_ || slot.tree_mode_ || slot.head_w_ != lead.head_w_ || slot.device_ != lead.device_) return true;
    }
    const OnDevice on_device(lead.device_);
    bool joint = count == 3;
    for (int index = 0; index < count; ++index)
        joint = joint && slots[index]->pending_block_ && slots[index]->blob_ == lead.blob_;
    if (joint) {
        return lead.joint_block(slots, err);
    } else {
        for (int index = 0; index < count; ++index)
            if (!slots[index]->finish_block(err)) return false;
    }
    const int width = 6 / count;
    const size_t bytes = kernels::native_q8_1_bytes(lead.N_, width);
    for (int index = 0; index < count; ++index) {
        auto& slot = *slots[index];
        if ((index && (strata::rt::event_record(slot.ev_join_, slot.cs_) != strata::rt::Ok ||
            strata::rt::stream_wait_event(lead.cs_, slot.ev_join_, 0) != strata::rt::Ok)) ||
            strata::rt::memcpy_async(lead.xil_ + index * bytes, slot.xq_, bytes, strata::rt::CopyDeviceToDevice, lead.cs_) != strata::rt::Ok) {
            err = "DFlash2 shared head input"; return false;
        }
    }
    kernels::native_mmvq(lead.head_type_, lead.head_w_, lead.xil_, lead.logits_, lead.N_, (int)lead.n_dvocab_, 6, lead.cs_);
    for (int index = 0; index < count; ++index)
        slots[index]->select_head(lead.logits_ + index * width * lead.n_dvocab_, width, lead.cs_);
    if (strata::rt::event_record(lead.ev_join_, lead.cs_) != strata::rt::Ok) {
        err = "DFlash2 shared head completion";
        return false;
    }
    for (int index = 1; index < count; ++index) {
        if (strata::rt::stream_wait_event(slots[index]->cs_, lead.ev_join_, 0) != strata::rt::Ok) {
            err = "DFlash2 shared head output";
            return false;
        }
    }
    return true;
}

bool Dflash2Drafter::ensure_drafts(int count, int32_t* drafts, float* probs, std::string& err) {
    if (!split_head_ || tree_mode_ || count <= head_done_) return true;
    const OnDevice on_device(device_);
    if (!finish_block(err)) return false;
    kernels::native_mmvq(head_type_, head_w_, xq_, logits_, N_, (int)n_dvocab_, ndraft_, cs_);
    select_head(logits_, ndraft_, cs_);
    if (strata::rt::stream_sync(cs_) != strata::rt::Ok) { err = "DFlash2 full head"; return false; }
    for (int index = 0; index < ndraft_; ++index) {
        drafts[index] = ((volatile int32_t*)h_out_)[index];
        if (probs) probs[index] = ((volatile float*)h_out_)[16 + index];
    }
    return true;
}

bool Dflash2Drafter::draft_finish(int32_t* drafts, float* probs, std::string& err) {
    if (!launched_) { err = "dflash2: draft_finish without draft_launch"; return false; }
    launched_ = false;
    const OnDevice on_device(device_);
    const int n_new = launch_n_;
    const int64_t pos0 = launch_pos0_, s = pos0 + n_new;
    const Clock::time_point t0 = launch_t0_;
    if (!ensure_drafts(1, drafts, probs, err)) return false;
    if (!partial_block_ && strata::rt::stream_sync(cs_) != strata::rt::Ok) { err = std::string("dflash2 draft: ") + strata::rt::error_string(strata::rt::last_error()); return false; }
    log_flush();
    for (int i = 0; i < drafts_; ++i) {
        const bool made = i < (split_head_ && !tree_mode_ ? head_done_ : ndraft_);
        drafts[i] = made ? ((volatile int32_t*) h_out_)[i] : 0;
        if (probs) probs[i] = made ? ((volatile float*) h_out_)[16 + i] : 0.0f;
    }
    if (timing_) {
        float ms = 0;
        if (strata::rt::event_elapsed_time(&ms, ev_a_, ev_b_) == strata::rt::Ok) ms_gpu += ms;
    }
    have_ctx_ = std::max<int64_t>(have_ctx_, s);
    ring_hi_ = std::max<int64_t>(ring_hi_, pos0 + n_new);
    ms_draft += ms_since(t0);
    ++rounds;
    return true;
}

bool Dflash2Drafter::debug_ring(std::vector<float>& kv, std::vector<int64_t>& tags, std::string& err) {
    const OnDevice on_device(device_);
    if (!context_wait(err)) return false;
    const size_t per = (size_t) kRing * NKV_ * HD_;
    kv.resize((size_t) L_ * 2 * per);
    tags.resize((size_t) kRing);
    if (strata::rt::device_sync() != strata::rt::Ok) { err = "dflash2: debug ring sync"; return false; }
    if (ring_bf16_) {
        std::vector<uint16_t> tmp(per);
        auto expand = [&](const void* src, float* dst) -> bool {
            if (strata::rt::memcpy(tmp.data(), src, per * 2, strata::rt::CopyDeviceToHost) != strata::rt::Ok) return false;
            for (size_t i = 0; i < per; ++i) {
                const uint32_t u = (uint32_t) tmp[i] << 16;
                std::memcpy(dst + i, &u, 4);
            }
            return true;
        };
        for (int l = 0; l < L_; ++l) {
            if (!expand(kring_[l], kv.data() + ((size_t) l * 2) * per) ||
                !expand(vring_[l], kv.data() + ((size_t) l * 2 + 1) * per)) { err = "dflash2: debug ring copy"; return false; }
        }
    } else {
        for (int l = 0; l < L_; ++l) {
            if (strata::rt::memcpy(kv.data() + ((size_t) l * 2) * per, kring_[l], per * 4, strata::rt::CopyDeviceToHost) != strata::rt::Ok ||
                strata::rt::memcpy(kv.data() + ((size_t) l * 2 + 1) * per, vring_[l], per * 4, strata::rt::CopyDeviceToHost) != strata::rt::Ok) { err = "dflash2: debug ring copy"; return false; }
        }
    }
    if (strata::rt::memcpy(tags.data(), tag_, (size_t) kRing * 8, strata::rt::CopyDeviceToHost) != strata::rt::Ok) { err = "dflash2: debug tag copy"; return false; }
    return true;
}

bool Dflash2Drafter::record_block_eagle(strata::rt::Stream cs, int n_prefix, std::string& err, bool rope) {
    using namespace kernels;
    try {
        static const bool causal = [] {
            const char* mode = std::getenv("STRATA_DF2_ATTN_MODE");
            return dflash2_causal_attention(mode ? mode : "", kGeometryName);
        }();
        const int B = block_rows_;
        const int n_out_rows = std::clamp(block_rows_ - n_prefix, 1, ndraft_);
        if (rope) df2_rope_table_inv(d_meta_ + kMetaBlkPos, B, rope_inv_, rt_blk_, cs);
        df2_eagle_gather_quant(fn_save_, d_meta_ + kMetaSrcRow0, d_meta_ + kMetaNPrefix, N_, xqp_, xdp_, cs);
        gemm({"eagle_proj.weight"}, {eagle_feat_}, 4, cs, xqp_, xdp_);
        embed_(d_meta_ + kMetaBlkTok, B, h_, cs);
        df2_eagle_inject(h_, eagle_feat_, d_meta_ + kMetaNPrefix, N_, cs);
        df2_rms_quant(h_, f32("layers.0.input_layernorm.weight"), xn_, B, N_, eps_, xqp_, xdp_, cs);
        for (int l = 0; l < L_; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            const float* base_a = f32(p + "attention_conv.base_kernel");
            const float* base_m = f32(p + "mlp_conv.base_kernel");
            const std::string akp = p + "attention_conv.kernel_projection.weight", mkp = p + "mlp_conv.kernel_projection.weight";
            const std::string qp = p + "self_attn.q_proj.weight", kp = p + "self_attn.k_proj.weight", vp = p + "self_attn.v_proj.weight";
            const std::string gp = p + "mlp.gate_proj.weight", up = p + "mlp.up_proj.weight";
            const std::string op = p + "self_attn.o_proj.weight";
            gemm({akp.c_str()}, {dyn_}, B, cs, xqp_, xdp_);
            df2_conv_quant(xn_, dyn_, conv_stride(), base_a, B, N_, group_, xqp_, xdp_, cs);
            gemm({qp.c_str(), kp.c_str(), vp.c_str()}, {q_, k_, v_}, B, cs, xqp_, xdp_);
            df2_norm_rope_qk(q_, k_, f32(p + "self_attn.q_norm.weight"), f32(p + "self_attn.k_norm.weight"), rt_blk_, qn_, kblk_, B, NH_, NKV_, eps_, cs);
            if (ring_bf16_) {
                const size_t sp_off = (size_t) l * (size_t) NKV_ * (size_t) max_long_keys_ * (size_t) HD_;
                df2_attention_bf16_sparse(qn_, static_cast<const uint16_t*>(kring_[l]), static_cast<const uint16_t*>(vring_[l]),
                                          (sparse_kv_on_ && ksparse_all_) ? (ksparse_all_ + sp_off) : nullptr,
                                          (sparse_kv_on_ && vsparse_all_) ? (vsparse_all_ + sp_off) : nullptr,
                                          (sparse_kv_on_ && ksparse_all_) ? max_long_keys_ : 0, nullptr,
                                          (sparse_kv_on_ && ksparse_all_) ? d_nlong_ : nullptr, local_keep_,
                                          kdraft_[l], vdraft_[l], d_meta_ + kMetaNDraftKv, kblk_, v_, d_meta_ + kMetaAnchorPos, kRing, window_, NH_, NKV_,
                                          part_, xqp_, xdp_, cs, tag_, d_meta_ + kMetaEpoch, causal);
            } else {
                df2_attention(qn_, static_cast<const float*>(kring_[l]), static_cast<const float*>(vring_[l]),
                              kblk_, v_, d_meta_ + kMetaAnchorPos, kRing, window_, NH_, NKV_, part_, xqp_, xdp_, cs, tag_, d_meta_ + kMetaEpoch, causal);
            }
            gemm({op.c_str()}, {o_}, B, cs, xqp_, xdp_);
            df2_conv_rms_quant(o_, dyn_ + conv_stride() / 2, conv_stride(), base_a + 2 * N_, h_, f32(p + "post_attention_layernorm.weight"), xn_, B, N_, group_, eps_, xqp_, xdp_, cs);
            gemm({mkp.c_str()}, {dyn_}, B, cs, xqp_, xdp_);
            df2_conv_quant(xn_, dyn_, conv_stride(), base_m, B, N_, group_, xqp_, xdp_, cs);
            gemm({gp.c_str(), up.c_str()}, {gate_, up_}, B, cs, xqp_, xdp_);
            df2_swiglu_quant(gate_, up_, B, I_, xqp_, xdp_, cs);
            gemm({(p + "mlp.down_proj.weight").c_str()}, {mlp_}, B, cs, xqp_, xdp_);
            const std::string next_gamma = l + 1 < L_ ? "layers." + std::to_string(l + 1) + ".input_layernorm.weight" : std::string("norm.weight");
            df2_conv_rms_quant(mlp_, dyn_ + conv_stride() / 2, conv_stride(), base_m + 2 * N_, h_, f32(next_gamma), l + 1 < L_ ? xn_ : fn_, B, N_, group_, eps_, xqp_, xdp_, cs);
        }
        // Only run vocab head & bilinear selector on MASK output rows [n_prefix..7] with exact prev = prefix_toks[n_prefix-1]!
        const float* fn_out = fn_ + (size_t) n_prefix * (size_t) N_;
        native_quantize_q8_1(fn_out, xq_, N_, n_out_rows, cs);
        df2_quant_rows(fn_out, N_, n_out_rows, xqp_, xdp_, cs);
        const bool hs_fork = fork_ && cs2_ != nullptr && ev_hs_[0] != nullptr && ev_hs_[1] != nullptr;
        if (hs_fork) {
            strata::rt::event_record(ev_hs_[0], cs);
            strata::rt::stream_wait_event(cs2_, ev_hs_[0], 0);
            gemm({"candidate_selector.hidden_projection.weight"}, {hsel_}, n_out_rows, cs2_, xqp_, xdp_);
            strata::rt::event_record(ev_hs_[1], cs2_);
        }
        static const bool il_on = [] { const char* e = std::getenv("STRATA_DF2_HEAD_IL"); return !(e && e[0] == '0'); }();
        if (il_on && native_mmvq_il_supported(head_type_, n_out_rows, (int) n_dvocab_)) {
            native_q8_1_interleave(xq_, xil_, N_, n_out_rows, cs);
            native_mmvq_il(head_type_, head_w_, xq_, xil_, logits_, N_, (int) n_dvocab_, n_out_rows, cs);
        } else
            native_mmvq(head_type_, head_w_, xq_, logits_, N_, (int) n_dvocab_, n_out_rows, cs);
        df2_topk(logits_, (int) n_dvocab_, dvocab_, n_out_rows, topscratch_, topval_, toptok_, cs);
        if (hs_fork) strata::rt::stream_wait_event(cs, ev_hs_[1], 0);
        else gemm({"candidate_selector.hidden_projection.weight"}, {hsel_}, n_out_rows, cs, xqp_, xdp_);
        const auto& pred_t = find("candidate_selector.predecessor_codebook");
        const auto& succ_t = find("candidate_selector.successor_codebook");
        const bool cb_q4 = pred_t.dtype == "q4_0";
        df2_select(hsel_, topval_, toptok_, reinterpret_cast<const uint16_t*>(blob_ + pred_t.off),
                   reinterpret_cast<const uint16_t*>(blob_ + succ_t.off), rank_, n_out_rows, d_meta_ + kMetaAnchorTok,
                   out_tok_, out_prob_, cs, cb_q4, reinterpret_cast<float*>(topscratch_));
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    return true;
}

bool Dflash2Drafter::capture_eagle(int n_prefix, std::string& err) {
    strata::rt::GraphExec& slot = exec_eagle_[n_prefix];
    if (slot) return true;
    if (strata::rt::stream_begin_capture(cs_, strata::rt::CaptureModeThreadLocal) != strata::rt::Ok) { err = "dflash2: eagle begin capture"; return false; }
    kernels::copy_i32_from_mapped(d_meta_, m_meta_, kMetaWords, cs_);
    kernels::df2_rope_table_inv(d_meta_ + kMetaBlkPos, block_rows_, rope_inv_, rt_blk_, cs_);
    const bool ok = record_block_eagle(cs_, n_prefix, err, false);
    strata::rt::Graph graph = nullptr;
    strata::rt::Error ce = strata::rt::stream_end_capture(cs_, &graph);
    if (!ok) { if (graph) strata::rt::graph_destroy(graph); return false; }
    if (ce == strata::rt::Ok) ce = strata::rt::graph_instantiate(&slot, graph, 0);
    if (graph) strata::rt::graph_destroy(graph);
    if (ce != strata::rt::Ok) { err = std::string("dflash2: eagle capture: ") + strata::rt::error_string(ce); return false; }
    if (strata::rt::graph_upload(slot, cs_) != strata::rt::Ok || strata::rt::stream_sync(cs_) != strata::rt::Ok) (void) strata::rt::last_error();
    return true;
}

bool Dflash2Drafter::draft_block_eagle(int64_t s_start, const int32_t* prefix_toks, int src_row0, int n_prefix, int n_draft_kv,
                                       int32_t* drafts, float* probs, int& n_out, std::string& err) {
    if (!has_eagle_proj_ || fn_save_ == nullptr || eagle_feat_ == nullptr || n_prefix < 1 || n_prefix > 4)
        return draft_block_overlap(s_start, prefix_toks, n_prefix, drafts, probs, n_out, err);
    n_out = 0;
    if (!bound_) { err = "dflash2: not bound"; return false; }
    if (!context_wait(err)) return false;
    const OnDevice on_device(device_);
    strata::rt::GraphExec& ex = exec_eagle_[n_prefix];
    if (!prof_ && !ex) {
        for (int i = 0; i < block_rows_; ++i) { h_meta_[i] = 0; h_meta_[kMetaBlkPos + i] = (int32_t) (s_start + i); }
        h_meta_[kMetaNPrefix] = n_prefix; h_meta_[kMetaSrcRow0] = src_row0; h_meta_[kMetaNDraftKv] = n_draft_kv;
        if (!capture_eagle(n_prefix, err)) return false;
    }
    for (int i = 0; i < block_rows_; ++i) { h_meta_[i] = 0; h_meta_[kMetaBlkPos + i] = (int32_t) (s_start + i); }
    const int64_t kv_len = (have_ctx_ > 0) ? std::min<int64_t>(s_start, have_ctx_) : s_start;
    h_meta_[kMetaAnchorTok] = prefix_toks[n_prefix - 1];   // exact predecessor for first MASK output row
    h_meta_[kMetaAnchorPos] = (int32_t) kv_len;
    h_meta_[kMetaEpoch] = epoch_;
    h_meta_[kMetaNPrefix] = n_prefix;
    h_meta_[kMetaSrcRow0] = src_row0;
    h_meta_[kMetaNDraftKv] = std::clamp(n_draft_kv, 0, block_rows_);
    for (int i = 0; i < n_prefix; ++i) h_meta_[kMetaBlkTok + i] = prefix_toks[i];
    for (int i = n_prefix; i < block_rows_; ++i) h_meta_[kMetaBlkTok + i] = mask_token_;
    for (int i = 0; i < drafts_; ++i) { ((volatile int32_t*) h_out_)[i] = -1; }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (timing_) strata::rt::event_record(ev_a_, cs_);
    if (prof_) {
        kernels::copy_i32_from_mapped(d_meta_, m_meta_, kMetaWords, cs_);
        if (!record_block_eagle(cs_, n_prefix, err)) return false;
    } else if (strata::rt::graph_launch(ex, cs_) != strata::rt::Ok) {
        err = std::string("dflash2 draft_block_eagle: ") + strata::rt::error_string(strata::rt::last_error());
        return false;
    }
    if (timing_) strata::rt::event_record(ev_b_, cs_);
    if (strata::rt::stream_sync(cs_) != strata::rt::Ok) {
        err = std::string("dflash2 draft_block_eagle: ") + strata::rt::error_string(strata::rt::last_error());
        return false;
    }
    if (timing_) {
        float ms = 0;
        if (strata::rt::event_elapsed_time(&ms, ev_a_, ev_b_) == strata::rt::Ok) { ms_eagle_gpu += ms; ++eagle_rounds; }
    }
    const int n_out_rows = std::clamp(block_rows_ - n_prefix, 1, ndraft_);
    for (int d = 0; d < n_out_rows; ++d) {
        drafts[n_out] = ((volatile int32_t*) h_out_)[d];
        if (probs) probs[n_out] = ((volatile float*) h_out_)[16 + d];
        ++n_out;
    }
    for (int i = n_out; i < drafts_; ++i) { drafts[i] = 0; if (probs) probs[i] = 0.0f; }
    return true;
}

bool Dflash2Drafter::record_block_2branch(strata::rt::Stream cs, int n_prefix, bool use_eagle, std::string& err, bool rope) {
    using namespace kernels;
    try {
        static const bool causal = [] {
            const char* mode = std::getenv("STRATA_DF2_ATTN_MODE");
            return dflash2_causal_attention(mode ? mode : "", kGeometryName);
        }();
        const int B2 = 2 * block_rows_;
        const int m = std::clamp(block_rows_ - n_prefix, 1, ndraft_);
        const int m2 = 2 * m;
        if (rope) {
            df2_rope_table_inv(d_meta_ + kMetaBlkPos, block_rows_, rope_inv_, rt_blk_, cs);
            df2_rope_table_inv(d_meta_ + kMetaBlk2Pos, block_rows_, rope_inv_, rt_blk_ + block_rows_ * 128, cs);
        }
        embed_(d_meta_ + kMetaBlkTok, B2, h_, cs);
        if (use_eagle && has_eagle_proj_ && fn_save_ != nullptr && eagle_feat_ != nullptr) {
            df2_eagle_gather_quant(fn_save_, d_meta_ + kMetaSrcRow0, d_meta_ + kMetaNPrefix, N_, xqp_, xdp_, cs);
            gemm({"eagle_proj.weight"}, {eagle_feat_}, n_prefix, cs, xqp_, xdp_);
            df2_eagle_inject(h_, eagle_feat_, d_meta_ + kMetaNPrefix, N_, cs);
            df2_eagle_inject(h_ + (size_t) block_rows_ * (size_t) N_, eagle_feat_, d_meta_ + kMetaNPrefix, N_, cs);
        }
        df2_rms_quant(h_, f32("layers.0.input_layernorm.weight"), xn_, B2, N_, eps_, xqp_, xdp_, cs);
        for (int l = 0; l < L_; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            const float* base_a = f32(p + "attention_conv.base_kernel");
            const float* base_m = f32(p + "mlp_conv.base_kernel");
            const std::string akp = p + "attention_conv.kernel_projection.weight", mkp = p + "mlp_conv.kernel_projection.weight";
            const std::string qp = p + "self_attn.q_proj.weight", kp = p + "self_attn.k_proj.weight", vp = p + "self_attn.v_proj.weight";
            const std::string gp = p + "mlp.gate_proj.weight", up = p + "mlp.up_proj.weight";
            const std::string op = p + "self_attn.o_proj.weight";
            gemm({akp.c_str()}, {dyn_}, B2, cs, xqp_, xdp_);
            df2_conv_quant(xn_, dyn_, conv_stride(), base_a, B2, N_, group_, xqp_, xdp_, cs, kRows);
            gemm({qp.c_str(), kp.c_str(), vp.c_str()}, {q_, k_, v_}, B2, cs, xqp_, xdp_);
            df2_norm_rope_qk(q_, k_, f32(p + "self_attn.q_norm.weight"), f32(p + "self_attn.k_norm.weight"), rt_blk_, qn_, kblk_, B2, NH_, NKV_, eps_, cs);
            if (!use_eagle && has_eagle_proj_ && kdraft_[l] != nullptr) {
                const size_t dkv_b = (size_t) kRows * (size_t) NKV_ * (size_t) HD_ * sizeof(float);
                strata::rt::memcpy_async(kdraft_[l], kblk_, dkv_b, strata::rt::CopyDeviceToDevice, cs);
                strata::rt::memcpy_async(vdraft_[l], v_, dkv_b, strata::rt::CopyDeviceToDevice, cs);
            }
            const size_t sp_off = (size_t) l * (size_t) NKV_ * (size_t) max_long_keys_ * (size_t) HD_;
            df2_attention_bf16_sparse(qn_, static_cast<const uint16_t*>(kring_[l]), static_cast<const uint16_t*>(vring_[l]),
                                      (sparse_kv_on_ && ksparse_all_) ? (ksparse_all_ + sp_off) : nullptr,
                                      (sparse_kv_on_ && vsparse_all_) ? (vsparse_all_ + sp_off) : nullptr,
                                      (sparse_kv_on_ && ksparse_all_) ? max_long_keys_ : 0, nullptr,
                                      (sparse_kv_on_ && ksparse_all_) ? d_nlong_ : nullptr, local_keep_,
                                      use_eagle ? kdraft_[l] : nullptr, use_eagle ? vdraft_[l] : nullptr,
                                      use_eagle ? (d_meta_ + kMetaNDraftKv) : nullptr,
                                      kblk_, v_, d_meta_ + kMetaAnchorPos, kRing, window_, NH_, NKV_,
                                      part_, xqp_, xdp_, cs, tag_, d_meta_ + kMetaEpoch, causal, /*n_branches=*/2);
            gemm({op.c_str()}, {o_}, B2, cs, xqp_, xdp_);
            df2_conv_rms_quant(o_, dyn_ + conv_stride() / 2, conv_stride(), base_a + 2 * N_, h_, f32(p + "post_attention_layernorm.weight"), xn_, B2, N_, group_, eps_, xqp_, xdp_, cs, kRows);
            gemm({mkp.c_str()}, {dyn_}, B2, cs, xqp_, xdp_);
            df2_conv_quant(xn_, dyn_, conv_stride(), base_m, B2, N_, group_, xqp_, xdp_, cs, kRows);
            gemm({gp.c_str(), up.c_str()}, {gate_, up_}, B2, cs, xqp_, xdp_);
            df2_swiglu_quant(gate_, up_, B2, I_, xqp_, xdp_, cs);
            gemm({(p + "mlp.down_proj.weight").c_str()}, {mlp_}, B2, cs, xqp_, xdp_);
            const std::string next_gamma = l + 1 < L_ ? "layers." + std::to_string(l + 1) + ".input_layernorm.weight" : std::string("norm.weight");
            df2_conv_rms_quant(mlp_, dyn_ + conv_stride() / 2, conv_stride(), base_m + 2 * N_, h_, f32(next_gamma), l + 1 < L_ ? xn_ : fn_, B2, N_, group_, eps_, xqp_, xdp_, cs, kRows);
        }
        if (!use_eagle && has_eagle_proj_ && fn_save_ != nullptr)
            strata::rt::memcpy_async(fn_save_, fn_, (size_t) kRows * (size_t) N_ * sizeof(float), strata::rt::CopyDeviceToDevice, cs);
        df2_gather_2br_rows(fn_, n_prefix, m, N_, fn_2br_, cs);
        native_quantize_q8_1(fn_2br_, xq_, N_, m2, cs);
        df2_quant_rows(fn_2br_, N_, m2, xqp_, xdp_, cs);
        native_mmvq(head_type_, head_w_, xq_, logits_, N_, (int) n_dvocab_, m2, cs);
        df2_topk(logits_, (int) n_dvocab_, dvocab_, m, topscratch_, topval_, toptok_, cs);
        df2_topk(logits_ + (size_t) m * (size_t) n_dvocab_, (int) n_dvocab_, dvocab_, m, topscratch_,
                 topval_ + (size_t) m * 16u, toptok_ + (size_t) m * 16u, cs);
        gemm({"candidate_selector.hidden_projection.weight"}, {hsel_}, m2, cs, xqp_, xdp_);
        const auto& pred_t = find("candidate_selector.predecessor_codebook");
        const auto& succ_t = find("candidate_selector.successor_codebook");
        const bool cb_q4 = pred_t.dtype == "q4_0";
        float* d_lzt0 = nullptr;
        float* d_lzt1 = nullptr;
        if (tree_sink_) {
            d_lzt0 = reinterpret_cast<float*>(out_tok_ + 72);
            d_lzt1 = reinterpret_cast<float*>(out_tok_ + 72 + m);
            df2_logits_tail_sink(logits_, (int) n_dvocab_, topval_, m, d_lzt0, cs, reinterpret_cast<float*>(topscratch_));
            df2_logits_tail_sink(logits_ + (size_t) m * (size_t) n_dvocab_, (int) n_dvocab_, topval_ + (size_t) m * 16u,
                                 m, d_lzt1, cs, reinterpret_cast<float*>(topscratch_));
        }
        const int tree_budget = std::min<int>(16, std::min<int>(strata::spec::TreePlan16::kMaxT, strata::kernels::kWindowMaxT));
        df2_select_tree16(hsel_, topval_, toptok_,
                          reinterpret_cast<const uint16_t*>(blob_ + pred_t.off),
                          reinterpret_cast<const uint16_t*>(blob_ + succ_t.off),
                          rank_, m, tree_budget, d_meta_ + kMetaAnchorTok,
                          out_tok_ + 128, out_tok_ + 160, out_tok_ + 192,
                          reinterpret_cast<uint32_t*>(out_tok_ + 224),
                          reinterpret_cast<float*>(out_tok_ + 256),
                          cs, cb_q4, d_lzt0);
        df2_select_tree16(hsel_ + (size_t) m * (size_t) rank_, topval_ + (size_t) m * 16u, toptok_ + (size_t) m * 16u,
                          reinterpret_cast<const uint16_t*>(blob_ + pred_t.off),
                          reinterpret_cast<const uint16_t*>(blob_ + succ_t.off),
                          rank_, m, tree_budget, d_meta_ + kMetaAnchor2,
                          out_tok_ + 512, out_tok_ + 544, out_tok_ + 576,
                          reinterpret_cast<uint32_t*>(out_tok_ + 608),
                          reinterpret_cast<float*>(out_tok_ + 640),
                          cs, cb_q4, d_lzt1);
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    return true;
}

bool Dflash2Drafter::capture_2branch(int n_prefix, bool use_eagle, std::string& err) {
    strata::rt::GraphExec& slot = use_eagle ? exec_2br_eagle_[n_prefix] : exec_2br_[n_prefix];
    if (slot) return true;
    if (strata::rt::stream_begin_capture(cs_, strata::rt::CaptureModeThreadLocal) != strata::rt::Ok) { err = "dflash2: 2br begin capture"; return false; }
    kernels::copy_i32_from_mapped(d_meta_, m_meta_, kMetaWords, cs_);
    kernels::df2_rope_table_inv(d_meta_ + kMetaBlkPos, block_rows_, rope_inv_, rt_blk_, cs_);
    kernels::df2_rope_table_inv(d_meta_ + kMetaBlk2Pos, block_rows_, rope_inv_, rt_blk_ + block_rows_ * 128, cs_);
    const bool ok = record_block_2branch(cs_, n_prefix, use_eagle, err, false);
    strata::rt::Graph graph = nullptr;
    strata::rt::Error ce = strata::rt::stream_end_capture(cs_, &graph);
    if (!ok) { if (graph) strata::rt::graph_destroy(graph); return false; }
    if (ce == strata::rt::Ok) ce = strata::rt::graph_instantiate(&slot, graph, 0);
    if (graph) strata::rt::graph_destroy(graph);
    if (ce != strata::rt::Ok) { err = std::string("dflash2: 2br capture: ") + strata::rt::error_string(ce); return false; }
    if (strata::rt::graph_upload(slot, cs_) != strata::rt::Ok || strata::rt::stream_sync(cs_) != strata::rt::Ok) (void) strata::rt::last_error();
    return true;
}

bool Dflash2Drafter::draft_block_2branch(int64_t s0, const int32_t* pfx0, int64_t s1, const int32_t* pfx1, int n_prefix,
                                         strata::spec::TreePlan16& out0, strata::spec::TreePlan16& out1, std::string& err,
                                         bool refresh_sparse_kv, bool use_eagle, int src_row0, int n_draft_kv) {
    out0 = {}; out1 = {};
    if (!bound_ || block_rows_ != kRows || fn_2br_ == nullptr || !r9700_q4_draft_active()) { err = "dflash2: 2br not enabled"; return false; }
    if (!context_wait(err)) return false;
    if (pfx0 == nullptr || pfx1 == nullptr || n_prefix < 1 || n_prefix > 4) { err = "dflash2: invalid 2br prefix"; return false; }
    const bool eff_eagle = use_eagle && has_eagle_proj_ && fn_save_ != nullptr && eagle_feat_ != nullptr;
    const OnDevice on_device(device_);
    strata::rt::GraphExec& ex = eff_eagle ? exec_2br_eagle_[n_prefix] : exec_2br_[n_prefix];
    if (!prof_ && !ex) {
        for (int i = 0; i < block_rows_; ++i) { h_meta_[i] = 0; h_meta_[kMetaBlkPos + i] = (int32_t) (s0 + i); h_meta_[kMetaBlk2Pos + i] = (int32_t) (s1 + i); }
        h_meta_[kMetaNPrefix] = n_prefix; h_meta_[kMetaSrcRow0] = src_row0; h_meta_[kMetaNDraftKv] = n_draft_kv;
        if (!capture_2branch(n_prefix, eff_eagle, err)) return false;
    }
    const int64_t kv_len = (have_ctx_ > 0) ? std::min<int64_t>(std::min(s0, s1), have_ctx_) : std::min(s0, s1);
    for (int i = 0; i < block_rows_; ++i) { h_meta_[i] = 0; h_meta_[kMetaBlkPos + i] = (int32_t) (s0 + i); h_meta_[kMetaBlk2Pos + i] = (int32_t) (s1 + i); }
    h_meta_[kMetaAnchorTok] = pfx0[n_prefix - 1];
    h_meta_[kMetaAnchorPos] = (int32_t) kv_len;
    h_meta_[kMetaEpoch] = epoch_;
    h_meta_[kMetaNPrefix] = n_prefix;
    h_meta_[kMetaSrcRow0] = src_row0;
    h_meta_[kMetaNDraftKv] = std::clamp(n_draft_kv, 0, block_rows_);
    h_meta_[kMetaAnchor2] = pfx1[n_prefix - 1];
    for (int i = 0; i < n_prefix; ++i) { h_meta_[kMetaBlkTok + i] = pfx0[i]; h_meta_[kMetaBlkTok + block_rows_ + i] = pfx1[i]; }
    for (int i = n_prefix; i < block_rows_; ++i) { h_meta_[kMetaBlkTok + i] = mask_token_; h_meta_[kMetaBlkTok + block_rows_ + i] = mask_token_; }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (timing_) strata::rt::event_record(ev_a_, cs_);
    if (refresh_sparse_kv && sparse_kv_on_ && d_sparse_slots_ != nullptr && d_nlong_ != nullptr && ksparse_all_ != nullptr) {
        kernels::copy_i32_from_mapped(d_meta_ + kMetaAnchorPos, m_meta_ + kMetaAnchorPos, 1, cs_);
        kernels::df2_build_sparse_slots(qsa_sel_row_, qsa_sel_cap_, pos_to_slot_, kPosMapCap,
                                        d_meta_ + kMetaAnchorPos, local_keep_, max_long_keys_, long_stride_,
                                        d_sparse_slots_, d_nlong_, cs_);
        kernels::df2_gather_rope_sparse_kv(kpool_, vpool_, long_cap_, d_sparse_slots_, d_nlong_,
                                           d_meta_ + kMetaAnchorPos, local_keep_, max_long_keys_, rope_inv_,
                                           ksparse_all_, vsparse_all_, L_, NKV_, cs_);
    }
    if (prof_) {
        kernels::copy_i32_from_mapped(d_meta_, m_meta_, kMetaWords, cs_);
        if (!record_block_2branch(cs_, n_prefix, eff_eagle, err)) return false;
    } else if (strata::rt::graph_launch(ex, cs_) != strata::rt::Ok) {
        err = std::string("dflash2 draft_block_2branch: ") + strata::rt::error_string(strata::rt::last_error());
        return false;
    }
    if (timing_) strata::rt::event_record(ev_b_, cs_);
    if (strata::rt::stream_sync(cs_) != strata::rt::Ok) {
        err = std::string("dflash2 draft_block_2branch: ") + strata::rt::error_string(strata::rt::last_error());
        return false;
    }
    if (timing_) {
        float ms = 0;
        if (strata::rt::event_elapsed_time(&ms, ev_a_, ev_b_) == strata::rt::Ok) { ms_2br_gpu += ms; ++rounds_2br; }
    }
    auto read_tree = [&](int base_off, strata::spec::TreePlan16& dst) {
        const volatile int32_t* it = h_out_ + base_off;
        const volatile int32_t* ip = h_out_ + base_off + 32;
        const volatile int32_t* id = h_out_ + base_off + 64;
        const volatile uint32_t* ia = reinterpret_cast<const volatile uint32_t*>(h_out_ + base_off + 96);
        const volatile float* ir = reinterpret_cast<const volatile float*>(h_out_ + base_off + 128);
        const int lim = std::min<int>(16, strata::spec::TreePlan16::kMaxT);
        int cnt = 0;
        for (int u = 0; u < lim; ++u) {
            const float r = ir[u];
            if (u > 0 && r <= 1e-6f) break;
            dst.tok[u] = it[u]; dst.parent[u] = ip[u]; dst.depth[u] = id[u]; dst.anc_mask[u] = ia[u]; dst.reach[u] = r;
            ++cnt;
        }
        dst.T = cnt;
    };
    read_tree(128, out0);
    read_tree(512, out1);
    return true;
}

bool Dflash2Drafter::debug_rows(std::vector<float>& rows, std::string& err) {
    rows.resize((size_t) block_rows_ * (size_t) N_);
    if (strata::rt::memcpy(rows.data(), fn_, rows.size() * 4, strata::rt::CopyDeviceToHost) != strata::rt::Ok) { err = "dflash2: debug copy"; return false; }
    return true;
}

struct Dflash2Drafter::BatchSlotsWork {
    static constexpr int kMaxS = Dflash2Drafter::kMaxBatchSlots;
    static constexpr int kMaxCtx = kMaxS * Dflash2Drafter::kRows;
    static constexpr int kMaxBlk = kMaxS * Dflash2Drafter::kRows;
    static constexpr int kMaxHead = kMaxS * Dflash2Drafter::kDrafts;
    static constexpr int kMetaWords = 256;
    static constexpr int kOutStride = 16;

    int32_t* d_meta = nullptr;
    int32_t* h_meta = nullptr;
    int32_t* m_meta = nullptr;
    int32_t* h_out = nullptr;
    int32_t* out_tok = nullptr;
    float* out_prob = nullptr;

    float* taps = nullptr;
    float* rt_ctx = nullptr;
    float* rt_blk = nullptr;
    uint8_t* xqc = nullptr;
    float* xdc = nullptr;
    float* fcy = nullptr;
    float* kc = nullptr;
    float* vc = nullptr;

    float* h = nullptr;
    float* xn = nullptr;
    float* dyn = nullptr;
    float* q = nullptr;
    float* qn = nullptr;
    float* k = nullptr;
    float* v = nullptr;
    float* kblk = nullptr;
    float* o = nullptr;
    float* gate = nullptr;
    float* up = nullptr;
    float* mlp = nullptr;
    float* part = nullptr;
    float* fn = nullptr;
    float* fn_draft = nullptr;
    uint8_t* xqp = nullptr;
    float* xdp = nullptr;
    uint8_t* xq = nullptr;
    float* logits = nullptr;
    uint32_t* topscratch = nullptr;
    float* topval = nullptr;
    int32_t* toptok = nullptr;
    float* hsel = nullptr;

    struct GraphEntry {
        int n_slots = 0;
        int nd = 0;
        const Dflash2Drafter* slots[kMaxS] = {};
        strata::rt::GraphExec exec = nullptr;
    };
    std::vector<GraphEntry> graphs;
};

void Dflash2Drafter::free_batch_work() {
    if (!batch_work_) return;
    auto* bw = batch_work_;
    batch_work_ = nullptr;
    for (auto& ge : bw->graphs) {
        if (ge.exec) strata::rt::graph_exec_destroy(ge.exec);
    }
    auto fr = [](void* p) { if (p) strata::rt::free(p); };
    fr(bw->d_meta);
    if (bw->h_meta) strata::rt::free_host(bw->h_meta);
    if (bw->h_out) strata::rt::free_host(bw->h_out);
    fr(bw->taps); fr(bw->rt_ctx); fr(bw->rt_blk);
    fr(bw->xqc); fr(bw->xdc); fr(bw->fcy); fr(bw->kc); fr(bw->vc);
    fr(bw->h); fr(bw->xn); fr(bw->dyn); fr(bw->q); fr(bw->qn);
    fr(bw->k); fr(bw->v); fr(bw->kblk); fr(bw->o);
    fr(bw->gate); fr(bw->up); fr(bw->mlp); fr(bw->part); fr(bw->fn);
    fr(bw->fn_draft); fr(bw->xqp); fr(bw->xdp); fr(bw->xq);
    fr(bw->logits); fr(bw->topscratch); fr(bw->topval); fr(bw->toptok); fr(bw->hsel);
    delete bw;
}

bool Dflash2Drafter::ensure_batch_work(std::string& err) {
    if (batch_work_) return true;
    if (!bound_) { err = "dflash2: batch_work requires bound drafter"; return false; }
    const OnDevice on_device(device_);
    auto* bw = new BatchSlotsWork();
    auto dev = [&](auto** p, size_t n) {
        using T = std::remove_pointer_t<std::remove_reference_t<decltype(*p)>>;
        return strata::rt::malloc((void**) p, n * sizeof(T)) == strata::rt::Ok;
    };
    auto mapped = [&](size_t bytes, void** h, void** d) {
        return strata::rt::host_alloc(h, bytes, strata::rt::HostAllocMapped | strata::rt::HostAllocPortable) == strata::rt::Ok &&
               strata::rt::host_get_device_pointer(d, *h, 0) == strata::rt::Ok;
    };
    const size_t tap_n = taps_.size() * (size_t) N_;
    const size_t q_w = (size_t) NH_ * (size_t) HD_;
    const size_t kv_w = (size_t) NKV_ * (size_t) HD_;
    const size_t block_w = std::max({(size_t) N_, q_w, (size_t) I_});
    const size_t ctx_w = std::max(tap_n, (size_t) N_);
    const size_t part_n = (size_t) attn_chunks_ * (size_t) (NH_ / 4) * 32u * 130u;
    const size_t cs_w = (size_t) conv_stride();

    void* hm = nullptr; void* dm = nullptr;
    void* ho = nullptr; void* dout = nullptr;
    bool ok = dev(&bw->d_meta, BatchSlotsWork::kMetaWords) &&
              mapped((size_t) BatchSlotsWork::kMetaWords * sizeof(int32_t), &hm, &dm) &&
              mapped((size_t) BatchSlotsWork::kMaxS * 2u * BatchSlotsWork::kOutStride * sizeof(int32_t), &ho, &dout) &&
              dev(&bw->taps, (size_t) BatchSlotsWork::kMaxCtx * tap_n) &&
              dev(&bw->rt_ctx, (size_t) BatchSlotsWork::kMaxCtx * 128u) &&
              dev(&bw->rt_blk, (size_t) BatchSlotsWork::kMaxBlk * 128u) &&
              dev(&bw->xqc, (size_t) BatchSlotsWork::kMaxCtx * ctx_w + 4096u) &&
              dev(&bw->xdc, (size_t) BatchSlotsWork::kMaxCtx * (ctx_w / 32u) + 64u) &&
              dev(&bw->fcy, (size_t) BatchSlotsWork::kMaxCtx * (size_t) N_) &&
              dev(&bw->kc, (size_t) BatchSlotsWork::kMaxCtx * kv_w) &&
              dev(&bw->vc, (size_t) BatchSlotsWork::kMaxCtx * kv_w) &&
              dev(&bw->h, (size_t) BatchSlotsWork::kMaxBlk * (size_t) N_) &&
              dev(&bw->xn, (size_t) BatchSlotsWork::kMaxBlk * (size_t) N_) &&
              dev(&bw->dyn, (size_t) BatchSlotsWork::kMaxBlk * cs_w) &&
              dev(&bw->q, (size_t) BatchSlotsWork::kMaxBlk * q_w) &&
              dev(&bw->qn, (size_t) BatchSlotsWork::kMaxBlk * q_w) &&
              dev(&bw->k, (size_t) BatchSlotsWork::kMaxBlk * kv_w) &&
              dev(&bw->v, (size_t) BatchSlotsWork::kMaxBlk * kv_w) &&
              dev(&bw->kblk, (size_t) BatchSlotsWork::kMaxBlk * kv_w) &&
              dev(&bw->o, (size_t) BatchSlotsWork::kMaxBlk * q_w) &&
              dev(&bw->gate, (size_t) BatchSlotsWork::kMaxBlk * (size_t) I_) &&
              dev(&bw->up, (size_t) BatchSlotsWork::kMaxBlk * (size_t) I_) &&
              dev(&bw->mlp, (size_t) BatchSlotsWork::kMaxBlk * (size_t) N_) &&
              dev(&bw->part, part_n) &&
              dev(&bw->fn, (size_t) BatchSlotsWork::kMaxBlk * (size_t) N_) &&
              dev(&bw->fn_draft, (size_t) BatchSlotsWork::kMaxHead * (size_t) N_) &&
              dev(&bw->xqp, (size_t) BatchSlotsWork::kMaxBlk * block_w + 4096u) &&
              dev(&bw->xdp, (size_t) BatchSlotsWork::kMaxBlk * (block_w / 32u) + 64u) &&
              dev(&bw->xq, (size_t) BatchSlotsWork::kMaxHead * (size_t) (N_ / 32) * 36u) &&
              dev(&bw->logits, (size_t) BatchSlotsWork::kMaxHead * (size_t) n_dvocab_) &&
              dev(&bw->topscratch, (size_t) BatchSlotsWork::kMaxHead * (size_t) kernels::kDf2TopBlocks * (size_t) kernels::kDf2TopK * 2u) &&
              dev(&bw->topval, (size_t) BatchSlotsWork::kMaxHead * (size_t) kernels::kDf2TopK) &&
              dev(&bw->toptok, (size_t) BatchSlotsWork::kMaxHead * (size_t) kernels::kDf2TopK) &&
              dev(&bw->hsel, (size_t) BatchSlotsWork::kMaxHead * (size_t) rank_);
    if (!ok) {
        (void) strata::rt::last_error();
        batch_work_ = bw;
        free_batch_work();
        err = "dflash2: batch_slots workspace allocation failed";
        return false;
    }
    bw->h_meta = static_cast<int32_t*>(hm);
    bw->m_meta = static_cast<int32_t*>(dm);
    bw->h_out = static_cast<int32_t*>(ho);
    bw->out_tok = static_cast<int32_t*>(dout);
    bw->out_prob = reinterpret_cast<float*>(bw->out_tok + BatchSlotsWork::kMaxS * BatchSlotsWork::kOutStride);
    batch_work_ = bw;
    return true;
}

float* Dflash2Drafter::batch_taps(std::string& err) {
    if (!ensure_batch_work(err)) return nullptr;
    return batch_work_->taps;
}

bool Dflash2Drafter::can_draft_slots(const BatchSlotItem* items, int n_items) const {
    if (!bound_ || items == nullptr || n_items < 2 || n_items > kMaxBatchSlots) return false;
    for (int i = 0; i < n_items; ++i) {
        const Dflash2Drafter* s = items[i].slot;
        if (s == nullptr || !s->bound_ || s->device_ != device_ || s->ring_bf16_ != ring_bf16_ ||
            s->L_ != L_ || s->N_ != N_ || s->NH_ != NH_ || s->NKV_ != NKV_ || s->HD_ != HD_ ||
            s->I_ != I_ || s->tree_mode_ || s->sparse_kv_on_ || s->split_head_ || items[i].n_new < 1 ||
            items[i].out_drafts == nullptr) {
            return false;
        }
    }
    return true;
}

bool Dflash2Drafter::draft_slots(const BatchSlotItem* items, int n_items, int max_drafts, std::string& err) {
    if (!can_draft_slots(items, n_items)) { err = "dflash2: draft_slots preconditions not met"; return false; }
    if (!ensure_batch_work(err)) return false;
    const OnDevice on_device(device_);
    const Clock::time_point t0 = Clock::now();
    auto* bw = batch_work_;
    const int nd = std::clamp(max_drafts > 0 ? std::min(ndraft_, max_drafts) : ndraft_, 1, kDrafts);
    const size_t tap_n = taps_.size() * (size_t) N_;
    const size_t q_w = (size_t) NH_ * (size_t) HD_;
    const size_t kv_w = (size_t) NKV_ * (size_t) HD_;

    // 1. Drain any pending async context on each slot and flush wide (> kRows) commits first.
    int ctx_n[BatchSlotsWork::kMaxS] = {};
    int ctx_off[BatchSlotsWork::kMaxS] = {};
    int total_ctx = 0;
    for (int i = 0; i < n_items; ++i) {
        Dflash2Drafter* sl = items[i].slot;
        if (!sl->context_wait(err)) return false;
        if (items[i].n_new > kRows) {
            if (items[i].taps_dev == nullptr) { err = "dflash2: wide slot requires taps_dev"; return false; }
            if (!sl->context(items[i].taps_dev, items[i].n_new, items[i].pos0, err)) return false;
            ctx_n[i] = 0;
            ctx_off[i] = total_ctx;
        } else {
            ctx_n[i] = items[i].n_new;
            ctx_off[i] = total_ctx;
            if (!items[i].taps_in_batch) {
                if (items[i].taps_dev == nullptr) { err = "dflash2: slot missing taps_dev"; return false; }
                if (strata::rt::memcpy_async(bw->taps + (size_t) total_ctx * tap_n, items[i].taps_dev,
                                    (size_t) ctx_n[i] * tap_n * sizeof(float), strata::rt::CopyDeviceToDevice, cs_) != strata::rt::Ok) {
                    err = std::string("dflash2 draft_slots taps copy: ") + strata::rt::error_string(strata::rt::last_error());
                    return false;
                }
            }
            total_ctx += ctx_n[i];
        }
    }

    // 2. Populate mapped metadata buffer for both context and block passes.
    // Layout: [0..63] ctx_pos, [64..127] blk_pos, [128..191] blk_tok, [192..199] anchor_tok, [200..207] anchor_pos, [208..215] epoch
    int32_t* hm = bw->h_meta;
    for (int i = 0; i < n_items; ++i) {
        const Dflash2Drafter* sl = items[i].slot;
        for (int r = 0; r < ctx_n[i]; ++r) hm[ctx_off[i] + r] = (int32_t) (items[i].pos0 + r);
        const int64_t s_pos = items[i].pos0 + items[i].n_new;
        for (int r = 0; r < kRows; ++r) {
            hm[64 + i * kRows + r] = (int32_t) (s_pos + r);
            hm[128 + i * kRows + r] = (r == 0) ? items[i].anchor : mask_token_;
        }
        hm[192 + i] = items[i].anchor;
        hm[200 + i] = (int32_t) s_pos;
        hm[208 + i] = sl->epoch_;
    }
    for (int i = 0; i < n_items; ++i) {
        for (int j = 0; j < nd; ++j) ((volatile int32_t*) bw->h_out)[i * BatchSlotsWork::kOutStride + j] = -1;
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);

    static const bool causal = [] {
        const char* mode = std::getenv("STRATA_DF2_ATTN_MODE");
        return dflash2_causal_attention(mode ? mode : "", kGeometryName);
    }();
    static const bool use_graph = [] {
        const char* e = std::getenv("STRATA_BATCH_DF2_FUSED_GRAPH");
        return !(e != nullptr && e[0] == '0');
    }();

    // 3. Batched context pass (reads fc.weight and per-layer k_proj/v_proj ONCE across all active slots).
    if (total_ctx > 0) {
        using namespace kernels;
        try {
            copy_i32_from_mapped(bw->d_meta, bw->m_meta, BatchSlotsWork::kMetaWords, cs_);
            df2_rope_table_inv(bw->d_meta + 0, total_ctx, rope_inv_, bw->rt_ctx, cs_);
            df2_quant_rows(bw->taps, (int) tap_n, total_ctx, bw->xqc, bw->xdc, cs_);
            gemm({"fc.weight"}, {bw->fcy}, total_ctx, cs_, bw->xqc, bw->xdc, /*prefer_tc=*/true);
            df2_rms_quant(bw->fcy, f32("hidden_norm.weight"), nullptr, total_ctx, N_, eps_, bw->xqc, bw->xdc, cs_);
            for (int i = 0; i < n_items; ++i) {
                Dflash2Drafter* sl = items[i].slot;
                if (ctx_n[i] > 0 && sl->log_on_) {
                    strata::rt::memcpy_async(sl->h_logq_, bw->xqc + (size_t) ctx_off[i] * (size_t) N_,
                                    (size_t) ctx_n[i] * (size_t) N_, strata::rt::CopyDeviceToHost, cs_);
                    strata::rt::memcpy_async(sl->h_logd_, bw->xdc + (size_t) ctx_off[i] * (size_t) (N_ / 32),
                                    (size_t) ctx_n[i] * (size_t) (N_ / 32) * sizeof(float), strata::rt::CopyDeviceToHost, cs_);
                    sl->log_stage(items[i].pos0, ctx_n[i]);
                }
            }
            for (int l = 0; l < L_; ++l) {
                const std::string p = "layers." + std::to_string(l) + ".";
                const std::string kp = p + "self_attn.k_proj.weight", vp = p + "self_attn.v_proj.weight";
                const float* kn = f32(p + "self_attn.k_norm.weight");
                gemm({kp.c_str(), vp.c_str()}, {bw->kc, bw->vc}, total_ctx, cs_, bw->xqc, bw->xdc, /*prefer_tc=*/true);
                for (int i = 0; i < n_items; ++i) {
                    if (ctx_n[i] <= 0) continue;
                    Dflash2Drafter* sl = items[i].slot;
                    const size_t off = (size_t) ctx_off[i];
                    if (ring_bf16_) {
                        df2_kv_ring_bf16(bw->kc + off * kv_w, bw->vc + off * kv_w, kn,
                                         bw->d_meta + off, bw->rt_ctx + off * 128u,
                                         static_cast<uint16_t*>(sl->kring_[l]), static_cast<uint16_t*>(sl->vring_[l]),
                                         kRing, ctx_n[i], NKV_, eps_, cs_, sl->tag_, bw->d_meta + 208 + i);
                    } else {
                        df2_kv_ring(bw->kc + off * kv_w, bw->vc + off * kv_w, kn,
                                    bw->d_meta + off, bw->rt_ctx + off * 128u,
                                    static_cast<float*>(sl->kring_[l]), static_cast<float*>(sl->vring_[l]),
                                    kRing, ctx_n[i], NKV_, eps_, cs_, sl->tag_, bw->d_meta + 208 + i);
                    }
                }
            }
        } catch (const std::exception& e) {
            err = std::string("dflash2 draft_slots ctx: ") + e.what();
            return false;
        }
    }

    // 4. Batched Block + Head + TopK + Selector pass (captured per (slot_ptrs, nd) graph so steady-state c=2..8 pays 1 graph launch).
    auto record_batch_block = [&](strata::rt::Stream cs) -> bool {
        using namespace kernels;
        try {
            const int B_all = n_items * kRows;
            const int M_head = n_items * nd;
            copy_i32_from_mapped(bw->d_meta, bw->m_meta, BatchSlotsWork::kMetaWords, cs);
            df2_rope_table_inv(bw->d_meta + 64, B_all, rope_inv_, bw->rt_blk, cs);
            embed_(bw->d_meta + 128, B_all, bw->h, cs);
            df2_rms_quant(bw->h, f32("layers.0.input_layernorm.weight"), bw->xn, B_all, N_, eps_, bw->xqp, bw->xdp, cs);
            for (int l = 0; l < L_; ++l) {
                const std::string p = "layers." + std::to_string(l) + ".";
                const float* base_a = f32(p + "attention_conv.base_kernel");
                const float* base_m = f32(p + "mlp_conv.base_kernel");
                const std::string akp = p + "attention_conv.kernel_projection.weight";
                const std::string mkp = p + "mlp_conv.kernel_projection.weight";
                const std::string qp = p + "self_attn.q_proj.weight";
                const std::string kp = p + "self_attn.k_proj.weight";
                const std::string vp = p + "self_attn.v_proj.weight";
                const std::string op = p + "self_attn.o_proj.weight";
                const std::string gp = p + "mlp.gate_proj.weight";
                const std::string up = p + "mlp.up_proj.weight";
                const std::string dp = p + "mlp.down_proj.weight";

                gemm({akp.c_str()}, {bw->dyn}, B_all, cs, bw->xqp, bw->xdp);
                df2_conv_quant(bw->xn, bw->dyn, conv_stride(), base_a, B_all, N_, group_, bw->xqp, bw->xdp, cs, kRows);
                gemm({qp.c_str(), kp.c_str(), vp.c_str()}, {bw->q, bw->k, bw->v}, B_all, cs, bw->xqp, bw->xdp);
                df2_norm_rope_qk(bw->q, bw->k, f32(p + "self_attn.q_norm.weight"), f32(p + "self_attn.k_norm.weight"),
                                 bw->rt_blk, bw->qn, bw->kblk, B_all, NH_, NKV_, eps_, cs);
                for (int i = 0; i < n_items; ++i) {
                    const Dflash2Drafter* sl = items[i].slot;
                    const float* qn_i = bw->qn + (size_t) i * kRows * q_w;
                    const float* kblk_i = bw->kblk + (size_t) i * kRows * kv_w;
                    const float* v_i = bw->v + (size_t) i * kRows * kv_w;
                    uint8_t* xqp_i = bw->xqp + (size_t) i * kRows * q_w;
                    float* xdp_i = bw->xdp + (size_t) i * kRows * (q_w / 32u);
                    if (ring_bf16_) {
                        df2_attention_bf16(qn_i, static_cast<const uint16_t*>(sl->kring_[l]), static_cast<const uint16_t*>(sl->vring_[l]),
                                           kblk_i, v_i, bw->d_meta + 200 + i, kRing, window_, NH_, NKV_,
                                           bw->part, xqp_i, xdp_i, cs, sl->tag_, bw->d_meta + 208 + i, causal, attn_chunks_);
                    } else {
                        df2_attention(qn_i, static_cast<const float*>(sl->kring_[l]), static_cast<const float*>(sl->vring_[l]),
                                      kblk_i, v_i, bw->d_meta + 200 + i, kRing, window_, NH_, NKV_,
                                      bw->part, xqp_i, xdp_i, cs, sl->tag_, bw->d_meta + 208 + i, causal);
                    }
                }
                gemm({op.c_str()}, {bw->o}, B_all, cs, bw->xqp, bw->xdp);
                df2_conv_rms_quant(bw->o, bw->dyn + conv_stride() / 2, conv_stride(), base_a + 2 * N_, bw->h,
                                   f32(p + "post_attention_layernorm.weight"), bw->xn, B_all, N_, group_, eps_, bw->xqp, bw->xdp, cs, kRows);
                gemm({mkp.c_str()}, {bw->dyn}, B_all, cs, bw->xqp, bw->xdp);
                df2_conv_quant(bw->xn, bw->dyn, conv_stride(), base_m, B_all, N_, group_, bw->xqp, bw->xdp, cs, kRows);
                gemm({gp.c_str(), up.c_str()}, {bw->gate, bw->up}, B_all, cs, bw->xqp, bw->xdp);
                df2_swiglu_quant(bw->gate, bw->up, B_all, I_, bw->xqp, bw->xdp, cs);
                gemm({dp.c_str()}, {bw->mlp}, B_all, cs, bw->xqp, bw->xdp);
                const std::string next_gamma = l + 1 < L_ ? "layers." + std::to_string(l + 1) + ".input_layernorm.weight" : std::string("norm.weight");
                df2_conv_rms_quant(bw->mlp, bw->dyn + conv_stride() / 2, conv_stride(), base_m + 2 * N_, bw->h,
                                   f32(next_gamma), l + 1 < L_ ? bw->xn : bw->fn, B_all, N_, group_, eps_, bw->xqp, bw->xdp, cs, kRows);
            }
            if (strata::rt::memcpy2d_async(bw->fn_draft, (size_t) nd * (size_t) N_ * sizeof(float),
                                  bw->fn + (size_t) N_, (size_t) kRows * (size_t) N_ * sizeof(float),
                                  (size_t) nd * (size_t) N_ * sizeof(float), (size_t) n_items,
                                  strata::rt::CopyDeviceToDevice, cs) != strata::rt::Ok) {
                err = "dflash2: draft_slots gather copy failed";
                return false;
            }
            native_quantize_q8_1(bw->fn_draft, bw->xq, N_, M_head, cs);
            df2_quant_rows(bw->fn_draft, N_, M_head, bw->xqp, bw->xdp, cs);
            native_mmvq(head_type_, head_w_, bw->xq, bw->logits, N_, (int) n_dvocab_, M_head, cs);
            df2_topk(bw->logits, (int) n_dvocab_, dvocab_, M_head, bw->topscratch, bw->topval, bw->toptok, cs);
            gemm({"candidate_selector.hidden_projection.weight"}, {bw->hsel}, M_head, cs, bw->xqp, bw->xdp);
            const auto& pred_t = find("candidate_selector.predecessor_codebook");
            const auto& succ_t = find("candidate_selector.successor_codebook");
            const bool cb_q4 = pred_t.dtype == "q4_0";
            const auto* pred_cb = reinterpret_cast<const uint16_t*>(blob_ + pred_t.off);
            const auto* succ_cb = reinterpret_cast<const uint16_t*>(blob_ + succ_t.off);
            for (int i = 0; i < n_items; ++i) {
                df2_select(bw->hsel + (size_t) i * (size_t) nd * (size_t) rank_,
                           bw->topval + (size_t) i * (size_t) nd * (size_t) kernels::kDf2TopK,
                           bw->toptok + (size_t) i * (size_t) nd * (size_t) kernels::kDf2TopK,
                           pred_cb, succ_cb, rank_, nd, bw->d_meta + 192 + i,
                           bw->out_tok + (size_t) i * BatchSlotsWork::kOutStride,
                           bw->out_prob + (size_t) i * BatchSlotsWork::kOutStride,
                           cs, cb_q4, reinterpret_cast<float*>(bw->topscratch));
            }
        } catch (const std::exception& e) {
            err = std::string("dflash2 draft_slots block: ") + e.what();
            return false;
        }
        return true;
    };

    if (use_graph && !prof_) {
        strata::rt::GraphExec exec = nullptr;
        for (const auto& ge : bw->graphs) {
            if (ge.n_slots == n_items && ge.nd == nd) {
                bool same = true;
                for (int i = 0; i < n_items; ++i) {
                    if (ge.slots[i] != items[i].slot) { same = false; break; }
                }
                if (same) { exec = ge.exec; break; }
            }
        }
        if (exec == nullptr) {
            // Sync any prior context work on cs_ before beginning stream capture so graph capture sees a clean stream.
            if (total_ctx > 0 && strata::rt::stream_sync(cs_) != strata::rt::Ok) {
                err = std::string("dflash2 draft_slots pre-capture sync: ") + strata::rt::error_string(strata::rt::last_error());
                return false;
            }
            if (strata::rt::stream_begin_capture(cs_, strata::rt::CaptureModeThreadLocal) != strata::rt::Ok) {
                err = "dflash2 draft_slots: begin capture failed";
                return false;
            }
            const bool ok = record_batch_block(cs_);
            strata::rt::Graph graph = nullptr;
            strata::rt::Error ce = strata::rt::stream_end_capture(cs_, &graph);
            if (!ok) { if (graph) strata::rt::graph_destroy(graph); return false; }
            if (ce == strata::rt::Ok) ce = strata::rt::graph_instantiate(&exec, graph, 0);
            if (graph) strata::rt::graph_destroy(graph);
            if (ce != strata::rt::Ok) {
                err = std::string("dflash2 draft_slots capture: ") + strata::rt::error_string(ce);
                return false;
            }
            if (strata::rt::graph_upload(exec, cs_) != strata::rt::Ok || strata::rt::stream_sync(cs_) != strata::rt::Ok) (void) strata::rt::last_error();
            if (bw->graphs.size() >= 16) {
                if (bw->graphs.front().exec) strata::rt::graph_exec_destroy(bw->graphs.front().exec);
                bw->graphs.erase(bw->graphs.begin());
            }
            BatchSlotsWork::GraphEntry ge{};
            ge.n_slots = n_items;
            ge.nd = nd;
            for (int i = 0; i < n_items; ++i) ge.slots[i] = items[i].slot;
            ge.exec = exec;
            bw->graphs.push_back(ge);
        }
        if (strata::rt::graph_launch(exec, cs_) != strata::rt::Ok) {
            err = std::string("dflash2 draft_slots graph launch: ") + strata::rt::error_string(strata::rt::last_error());
            return false;
        }
    } else {
        if (!record_batch_block(cs_)) return false;
    }

    if (strata::rt::stream_sync(cs_) != strata::rt::Ok) {
        err = std::string("dflash2 draft_slots sync: ") + strata::rt::error_string(strata::rt::last_error());
        return false;
    }

    // 5. Flush per-slot ring logs, update slot metadata, and read picks from mapped output buffer.
    const double dt_ms = ms_since(t0);
    for (int i = 0; i < n_items; ++i) {
        Dflash2Drafter* sl = items[i].slot;
        if (ctx_n[i] > 0) sl->log_flush();
        const int64_t s_pos = items[i].pos0 + items[i].n_new;
        sl->have_ctx_ = std::max<int64_t>(sl->have_ctx_, s_pos);
        sl->ring_hi_ = std::max<int64_t>(sl->ring_hi_, s_pos);
        ++sl->rounds;
        for (int j = 0; j < kDrafts; ++j) {
            const bool made = j < nd;
            items[i].out_drafts[j] = made ? ((volatile int32_t*) bw->h_out)[i * BatchSlotsWork::kOutStride + j] : 0;
            if (items[i].out_probs) {
                const auto* hp = reinterpret_cast<const volatile float*>(bw->h_out + BatchSlotsWork::kMaxS * BatchSlotsWork::kOutStride);
                items[i].out_probs[j] = made ? hp[i * BatchSlotsWork::kOutStride + j] : 0.0f;
            }
        }
    }
    ms_batch_slots += dt_ms;
    ++batch_slot_rounds;
    return true;
}

}  // namespace strata::core
