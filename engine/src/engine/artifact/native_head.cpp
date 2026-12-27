#include "strata/platform/runtime.hpp"
#include "strata/ace/kernel_refs.hpp"
#include "strata/quant/host_blocks.hpp"
#include "strata/core/native_head.hpp"
#include "strata/core/p2p_safe.hpp"
#include "strata/core/kqp_amd.hpp"
#include "strata/core/env_flag.hpp"
#include "strata/core/spill_gate.hpp"
#include "strata/core/run_manifest.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/vhead_bitplane.hpp"
#include "strata/platform/memory.hpp"
#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <vector>

namespace strata::core {

namespace {
struct ScopedDev {
    int prev = -1;
    bool switched = false;
    explicit ScopedDev(int dev) {
        if (dev >= 0 && strata::rt::get_device(&prev) == strata::rt::Ok && prev != dev) {
            strata::rt::set_device(dev);
            switched = true;
        }
    }
    ~ScopedDev() { if (switched) (void) strata::rt::set_device(prev); }
};

void ck_cuda(strata::rt::Error e, const char* what) {
    if (e != strata::rt::Ok) throw std::runtime_error(std::string(what) + ": " + strata::rt::error_string(e));
}
}  // namespace

NativeHead::~NativeHead() {
    unload();
}

void NativeHead::unload() {
    if (bitplane_) { strata::kernels::vhead_bitplane_destroy(bitplane_); bitplane_ = nullptr; ++bitplane_gen_; }
    if (peer_device_ >= 0) {
        ScopedDev on1(peer_device_);
        if (ev_done_) strata::rt::event_destroy((strata::rt::Event) ev_done_);
        if (peer_stream_) strata::rt::stream_destroy((strata::rt::Stream) peer_stream_);
        if (peer_weights_) strata::rt::free(peer_weights_);
        if (peer_xq_) strata::rt::free(peer_xq_);
        if (peer_xil_) strata::rt::free(peer_xil_);
        if (peer_logits_) strata::rt::free(peer_logits_);
        if (peer_arg_scratch_) strata::rt::free(peer_arg_scratch_);
        if (peer_max_val_) strata::rt::free(peer_max_val_);
        if (peer_max_idx_) strata::rt::free(peer_max_idx_);
        if (peer_nf_) strata::rt::free(peer_nf_);
        (void) strata::rt::last_error();
    }
    if (device_ >= 0) {
        ScopedDev on0(device_);
        if (ev_in_) strata::rt::event_destroy((strata::rt::Event) ev_in_);
        if (max_val0_) strata::rt::free(max_val0_);
        if (max_idx0_) strata::rt::free(max_idx0_);
        if (max_val1_) strata::rt::free(max_val1_);
        if (max_idx1_) strata::rt::free(max_idx1_);
        if (nf1_) strata::rt::free(nf1_);
        if (weights_) strata::kernels::native_q6_k_unpack(weights_);
        if (weights_) strata::kernels::native_q8_0_sm60_release(weights_);
        if (scratch_) strata::rt::free(scratch_);
        if (host_) strata::rt::free_host(host_);   // the mapped-host fallback (weights_ is its device alias)
        else if (weights_) strata::rt::free(weights_);
        (void) strata::rt::last_error();
    } else {
        if (weights_) strata::kernels::native_q6_k_unpack(weights_);
        if (weights_) strata::kernels::native_q8_0_sm60_release(weights_);
        if (scratch_) strata::rt::free(scratch_);
        if (host_) strata::rt::free_host(host_);
        else if (weights_) strata::rt::free(weights_);
    }
    scratch_ = nullptr;
    weights_ = nullptr;
    host_ = nullptr;
    peer_device_ = -1;
    split_rows0_ = split_rows1_ = max_split_t_ = 0;
    peer_weights_ = peer_stream_ = ev_in_ = ev_done_ = nullptr;
    peer_xq_ = peer_xil_ = peer_arg_scratch_ = nullptr;
    peer_logits_ = max_val0_ = max_val1_ = peer_max_val_ = nullptr;
    max_idx0_ = max_idx1_ = peer_max_idx_ = nullptr;
    nf1_ = peer_nf_ = nullptr;
    bytes_ = 0;
    n_in_ = n_out_ = 0;
    type_ = -1;
    device_ = -1;
}

bool NativeHead::load(const std::vector<std::string>& shards, int64_t n_in, int64_t n_out, std::string& err,
                      int peer_device) {
    if (loaded()) { err = "native head is already loaded"; return false; }
    if (n_in <= 0 || n_out <= 0 || n_in > INT_MAX || n_out > INT_MAX || n_in % 256) {
        err = "native head requires positive int32 dimensions and whole 256-value rows";
        return false;
    }
    try {
        // The architecture is the metadata shard's; output.weight comes from whichever shard holds it (shard 2
        // of Unsloth's UD-Q4_K_XL, whose shard 1 holds no tensor).  GgufModel refuses a duplicate across shards.
        const strata::GgufModel model(shards);
        err = strata::check_engine_architecture(model.meta());
        if (!err.empty()) return false;
        size_t at = 0;
        const strata::TensorInfo* tensor = model.find("output.weight", &at);
        const strata::GgufFile& gguf = model.shard(at);
        if (!tensor || !strata::kernels::native_mmvq_supported((int) tensor->type) || tensor->shape.size() != 2 ||
            tensor->shape[0] != (uint64_t) n_in || tensor->shape[1] != (uint64_t) n_out) {
            err = "native head: expected a natively supported output.weight with the canonical head dimensions";
            return false;
        }
        const uint64_t bytes = strata::kernels::native_mmvq_weight_bytes((int) tensor->type, (int) n_in, (int) n_out);
        const uint64_t payload = gguf.file_size() - gguf.data_start();
        if (tensor->offset > payload || bytes > payload - tensor->offset) {
            err = "native head: truncated output.weight payload";
            return false;
        }
        void* weights = nullptr;
        void* scratch = nullptr;
        void* host = nullptr;
        int dev0 = -1;
        if (strata::rt::get_device(&dev0) != strata::rt::Ok) { (void) strata::rt::last_error(); dev0 = -1; }
        const bool ask_host = std::getenv("STRATA_HEAD_HOST") != nullptr;
        (void) peer_device;
        // SHORT OF VRAM: the head in mapped pinned host memory.  The head (about 0.4 GiB) is the one buffer a card that holds its sessions and weights but not this can
        // spill whole; every logits row then reads it over PCIe (about 18 ms per row at 28 GB/s), so decode is slower, but the start works.  Taken only when the
        // allocation in VRAM fails (or STRATA_HEAD_HOST=1 asks for it); the GEMV kernels read the same pointer either way.  Q5_K and the plain MMVQ types: the
        // repacked Q6_K / SM60 layouts rewrite the weights in place and stay in VRAM.
        strata::rt::Error status = ask_host ? strata::rt::ErrorMemory : strata::rt::malloc(&weights, bytes);
        bool discrete = false;
        { int d = 0; strata::rt::DeviceProps pr{}; if (strata::rt::get_device(&d) == strata::rt::Ok && strata::rt::get_device_properties(&pr, d) == strata::rt::Ok) discrete = strata::spill_allowed(strata::kSpillMetalBuild, pr.integrated != 0); else (void) strata::rt::last_error(); }
        if (status != strata::rt::Ok && discrete && std::getenv("STRATA_HEAD_HOST_OFF") == nullptr && !strata::kernels::native_q6_k_packed_enabled()) {
            (void) strata::rt::last_error();
            void* hp = nullptr;
            void* dp = nullptr;
            if (strata::rt::host_alloc(&hp, bytes, strata::rt::HostAllocMapped | strata::rt::HostAllocPortable) == strata::rt::Ok && strata::rt::host_get_device_pointer(&dp, hp, 0) == strata::rt::Ok) {
                std::memcpy(hp, gguf.tensor_data(*tensor), bytes);
                host = hp;
                weights = dp;
                status = strata::rt::Ok;
                std::fprintf(stderr, "strata generate: short of GPU memory: the output head (%llu MiB) stays in pinned host memory and is read over PCIe for every logits row: "
                                     "decode is slower%s", (unsigned long long) (bytes >> 20), "\n");
            } else {
                if (hp) strata::rt::free_host(hp);
                (void) strata::rt::last_error();
            }
        }
        if (status == strata::rt::Ok)
            status = strata::rt::malloc(&scratch, strata::kernels::native_q8_1_bytes((int) n_in, 1));
        strata::platform::advise_willneed(gguf.tensor_data(*tensor), bytes);
        if (status == strata::rt::Ok && host == nullptr)
            status = strata::rt::memcpy(weights, gguf.tensor_data(*tensor), bytes, strata::rt::CopyHostToDevice);
        if (status != strata::rt::Ok) {
            if (host) strata::rt::free_host(host);
            weights = host ? nullptr : weights;
            if (scratch) strata::rt::free(scratch);
            if (weights) strata::rt::free(weights);
            err = std::string("native head upload: ") + strata::rt::error_string(status);
            return false;
        }
        weights_ = weights;
        host_ = host;
        { int d = -1; if (strata::rt::get_device(&d) == strata::rt::Ok) device_ = d; }
        scratch_ = scratch;
        bytes_ = bytes;
        n_in_ = (int) n_in;
        n_out_ = (int) n_out;
        type_ = (int) tensor->type;
        if (type_ == 14 && strata::kernels::native_q6_k_packed_enabled())   // STRATA_Q6_PACKED=1
            strata::kernels::native_q6_k_pack(weights_, n_in_, n_out_, "output head");
        if (type_ == 8)   // STRATA_Q8_SM60=1 (a no-op otherwise); the MTP draft head reads the same matrix
            strata::kernels::native_q8_0_sm60_pack(weights_, n_in_, n_out_, "output head");
        if (host_ == nullptr && (type_ == 8 || type_ == 12 || type_ == 13 || type_ == 14) &&
            strata::kernels::vhead_bitplane_enabled() &&
            !(type_ == 14 && strata::kernels::native_q6_k_packed_enabled() && !strata::core::kqp_amd_active())) {
            size_t free_b = 0, total_b = 0;
            // Require >= 1.5 GiB VRAM headroom so small-VRAM cards keep their expert slots.
            if (strata::rt::memory_info(&free_b, &total_b) == strata::rt::Ok && free_b > (1536ull << 20)) {
                bitplane_ = strata::kernels::vhead_bitplane_create(type_, weights_, n_in_, n_out_);
                if (bitplane_ != nullptr) {
                    ++bitplane_gen_;
                    std::fprintf(stderr, "strata: exact bit-plane LM head enabled (%s, +%.1f MiB VRAM; STRATA_VHEAD_BITPLANE=0 disables)\n",
                                 strata::gguf_type_name((uint32_t) type_),
                                 (double) strata::kernels::vhead_bitplane_bytes(bitplane_) / (1024.0 * 1024.0));
                }
            } else {
                (void) strata::rt::last_error();
            }
        }
        if (strata::core::manifest::enabled()) {   // STRATA_MANIFEST: what the head holds and where
            namespace mf = strata::core::manifest;
            mf::instance().tensors("head", strata::gguf_type_name((uint32_t) type_), 1, bytes);
            mf::instance().path("head", "output.weight", true,
                                host_ != nullptr ? "held in mapped pinned host memory (short of VRAM or STRATA_HEAD_HOST)" : "held in VRAM",
                                std::string("type ") + strata::gguf_type_name((uint32_t) type_) +
                                    (type_ == 14 && strata::kernels::native_q6_k_packed_enabled() ? ", repacked (STRATA_Q6_PACKED)" : "") +
                                    (type_ == 8 && strata::core::env_flag_is_exact_1(std::getenv("STRATA_Q8_SM60")) ? ", repacked (STRATA_Q8_SM60)" : ""));
        }
        return true;
    } catch (const std::exception& error) {
        err = std::string("native head: ") + error.what();
        return false;
    }
}

bool NativeHead::to_host(std::string& err) {
    if (is_split() || weights_ == nullptr || host_ != nullptr || (type_ == 14 && strata::kernels::native_q6_k_packed_enabled()) || (type_ == 8 && strata::core::env_flag_is_exact_1(std::getenv("STRATA_Q8_SM60")))) return false;   // (repacked/split stays in VRAM)
    if (bitplane_) { strata::kernels::vhead_bitplane_destroy(bitplane_); bitplane_ = nullptr; ++bitplane_gen_; }
    { int d = 0; strata::rt::DeviceProps pr{}; if (strata::rt::get_device(&d) != strata::rt::Ok || strata::rt::get_device_properties(&pr, d) != strata::rt::Ok || !strata::spill_allowed(strata::kSpillMetalBuild, pr.integrated != 0)) { (void) strata::rt::last_error(); return false; } }   // (Q6_K / Q8_0 may be repacked in place: those stay)
    void* hp = nullptr;
    void* dp = nullptr;
    if (strata::rt::host_alloc(&hp, bytes_, strata::rt::HostAllocMapped | strata::rt::HostAllocPortable) != strata::rt::Ok) {
        (void) strata::rt::last_error();
        err = "native head: no pinned host memory for the head";
        return false;
    }
    if (strata::rt::host_get_device_pointer(&dp, hp, 0) != strata::rt::Ok || strata::rt::memcpy(hp, weights_, bytes_, strata::rt::CopyDeviceToHost) != strata::rt::Ok) {
        (void) strata::rt::last_error();
        strata::rt::free_host(hp);
        err = "native head: the head could not be moved to host memory";
        return false;
    }
    strata::rt::free(weights_);
    weights_ = dp;
    host_ = hp;
    return true;
}

bool NativeHead::run(const float* mixed, float* logits, void* stream, std::string& err) const {
    if (!loaded() || !mixed || !logits || !stream) {
        err = "native head requires loaded weights, device buffers and an explicit stream";
        return false;
    }
    try {
        if (is_split()) {
            auto cs0 = static_cast<strata::rt::Stream>(stream);
            auto ps = static_cast<strata::rt::Stream>(peer_stream_);
            strata::kernels::native_quantize_q8_1(mixed, scratch_, n_in_, 1, cs0);
            ck_cuda(strata::rt::event_record((strata::rt::Event) ev_in_, cs0), "native head ev_in");
            {
                ScopedDev on1(peer_device_);
                ck_cuda(strata::rt::stream_wait_event(ps, (strata::rt::Event) ev_in_, 0), "native head wait ev_in");
                ck_cuda(strata::rt::memcpy_peer_async(peer_xq_, peer_device_, scratch_, device_,
                                            (size_t) strata::kernels::native_q8_1_bytes(n_in_, 1), ps),
                        "native head push q8");
                strata::kernels::native_mmvq(type_, peer_weights_, peer_xq_, peer_logits_, n_in_, split_rows1_, 1, ps);
                ck_cuda(strata::rt::memcpy_peer_async(logits + split_rows0_, device_, peer_logits_, peer_device_,
                                            (size_t) split_rows1_ * sizeof(float), ps),
                        "native head pull logits");
                ck_cuda(strata::rt::event_record((strata::rt::Event) ev_done_, ps), "native head ev_done");
            }
            strata::kernels::native_mmvq(type_, weights_, scratch_, logits, n_in_, split_rows0_, 1, cs0);
            ck_cuda(strata::rt::stream_wait_event(cs0, (strata::rt::Event) ev_done_, 0), "native head wait ev_done");
            return true;
        }
        if (type_ == 13) {
            strata::kernels::native_q5_k_f32(weights_, mixed, scratch_, logits, n_in_, n_out_, 1, stream);
        } else {
            strata::kernels::native_quantize_q8_1(mixed, scratch_, n_in_, 1, stream);
            strata::kernels::native_mmvq(type_, weights_, scratch_, logits, n_in_, n_out_, 1, stream);
        }
    } catch (const std::exception& error) {
        err = std::string("native head launch: ") + error.what();
        return false;
    }
    const strata::rt::Error status = strata::rt::peek_error();
    if (status != strata::rt::Ok) {
        err = std::string("native head launch: ") + strata::rt::error_string(status);
        return false;
    }
    return true;
}

bool NativeHead::gather_rows(const int32_t* vocab_host, int64_t n_rows, int dst_dev, uint8_t* dst, std::string& err) const {
    if (!is_split() || vocab_host == nullptr || n_rows <= 0 || dst == nullptr) {
        err = "native head gather_rows: split head not active or invalid arguments";
        return false;
    }
    const size_t rb = row_bytes();
    std::vector<int32_t> id0, id1;
    std::vector<int64_t> pos0, pos1;
    id0.reserve((size_t) n_rows);
    id1.reserve((size_t) n_rows);
    pos0.reserve((size_t) n_rows);
    pos1.reserve((size_t) n_rows);
    for (int64_t i = 0; i < n_rows; ++i) {
        const int32_t id = vocab_host[i];
        if (id < 0 || id >= n_out_) {
            err = "native head gather_rows: vocabulary id out of range";
            return false;
        }
        if (id < split_rows0_) {
            id0.push_back(id);
            pos0.push_back(i);
        } else {
            id1.push_back(id - split_rows0_);
            pos1.push_back(i);
        }
    }
    auto gather_half = [&](int dev, const void* wsrc, const std::vector<int32_t>& ids, const std::vector<int64_t>& pos,
                           std::vector<uint8_t>& h_dst) -> bool {
        if (ids.empty()) return true;
        ScopedDev on_dev(dev);
        int32_t* dv = nullptr;
        uint8_t* tmp = nullptr;
        const size_t bytes = ids.size() * rb;
        if (strata::rt::malloc((void**) &dv, ids.size() * sizeof(int32_t)) != strata::rt::Ok ||
            strata::rt::malloc((void**) &tmp, bytes) != strata::rt::Ok) {
            if (dv) strata::rt::free(dv);
            if (tmp) strata::rt::free(tmp);
            (void) strata::rt::last_error();
            err = "native head gather_rows: device temporary allocation failed";
            return false;
        }
        std::vector<uint8_t> h_tmp(bytes);
        const bool ok = strata::rt::memcpy(dv, ids.data(), ids.size() * sizeof(int32_t), strata::rt::CopyHostToDevice) == strata::rt::Ok;
        if (ok) {
            strata::kernels::gather_rows((const uint8_t*) wsrc, (int64_t) rb, dv, (int64_t) ids.size(), tmp, nullptr);
        }
        const bool ok2 = ok && strata::rt::device_sync() == strata::rt::Ok &&
                           strata::rt::memcpy(h_tmp.data(), tmp, bytes, strata::rt::CopyDeviceToHost) == strata::rt::Ok;
        strata::rt::free(dv);
        strata::rt::free(tmp);
        if (!ok2) {
            (void) strata::rt::last_error();
            err = "native head gather_rows: device gather failed";
            return false;
        }
        for (size_t k = 0; k < ids.size(); ++k)
            std::memcpy(h_dst.data() + (size_t) pos[k] * rb, h_tmp.data() + k * rb, rb);
        return true;
    };
    std::vector<uint8_t> h_dst((size_t) n_rows * rb);
    if (!gather_half(device_, weights_, id0, pos0, h_dst)) return false;
    if (!gather_half(peer_device_, peer_weights_, id1, pos1, h_dst)) return false;
    ScopedDev on_dst(dst_dev);
    if (strata::rt::memcpy(dst, h_dst.data(), (size_t) n_rows * rb, strata::rt::CopyHostToDevice) != strata::rt::Ok) {
        (void) strata::rt::last_error();
        err = "native head gather_rows: destination upload failed";
        return false;
    }
    return true;
}

void NativeHead::run_verify_split(const void* xq, void* xil, float* head_logits_dev0, int h0, int HT, bool use_il,
                                  void* arg_scratch0, int32_t* m_out_row, uint32_t* m_nf_row, void* stream0) const {
    if (!is_split() || HT <= 0) throw std::runtime_error("run_verify_split: split head not active");
    auto cs0 = static_cast<strata::rt::Stream>(stream0);
    auto ps = static_cast<strata::rt::Stream>(peer_stream_);
    const size_t q8_bytes = (size_t) strata::kernels::native_q8_1_bytes(n_in_, HT);

    ck_cuda(strata::rt::event_record((strata::rt::Event) ev_in_, cs0), "split head ev_in");
    {
        ScopedDev on1(peer_device_);
        ck_cuda(strata::rt::stream_wait_event(ps, (strata::rt::Event) ev_in_, 0), "split head peer wait");
        ck_cuda(strata::rt::memcpy_async(peer_xq_, xq, q8_bytes, strata::rt::CopyDefault, ps), "split head peer xq");
        float* const pl = peer_logits_ + (size_t) h0 * (size_t) split_rows1_;
        const bool il1 = use_il && strata::kernels::native_mmvq_il_supported(type_, HT, split_rows1_);
        if (il1) {
            if (HT >= 2) strata::kernels::native_q8_1_interleave(peer_xq_, peer_xil_, n_in_, HT, ps);
            strata::kernels::native_mmvq_il(type_, peer_weights_, peer_xq_, peer_xil_, pl, n_in_, split_rows1_, HT, ps);
        } else {
            strata::kernels::native_mmvq(type_, peer_weights_, peer_xq_, pl, n_in_, split_rows1_, HT, ps);
        }
        strata::kernels::argmax_rows_val_idx(pl, HT, split_rows1_, split_rows0_, peer_arg_scratch_, peer_max_val_,
                                             peer_max_idx_, ps);
        if (m_nf_row != nullptr)
            strata::kernels::logits_nonfinite_rows(pl, HT, split_rows1_, peer_nf_, ps);
        ck_cuda(strata::rt::memcpy_async(max_val1_, peer_max_val_, (size_t) HT * sizeof(float), strata::rt::CopyDefault, ps),
                "split head max_val1");
        ck_cuda(strata::rt::memcpy_async(max_idx1_, peer_max_idx_, (size_t) HT * sizeof(int32_t), strata::rt::CopyDefault, ps),
                "split head max_idx1");
        if (m_nf_row != nullptr)
            ck_cuda(strata::rt::memcpy_async(nf1_, peer_nf_, (size_t) HT * strata::kernels::kNonfiniteBlocks * sizeof(uint32_t),
                                    strata::rt::CopyDefault, ps),
                    "split head nf1");
        ck_cuda(strata::rt::event_record((strata::rt::Event) ev_done_, ps), "split head ev_done");
    }

    float* const hl0 = head_logits_dev0 + (size_t) h0 * (size_t) split_rows0_;
    const bool il0 = use_il && strata::kernels::native_mmvq_il_supported(type_, HT, split_rows0_);
    if (il0) {
        if (HT >= 2) strata::kernels::native_q8_1_interleave(xq, xil, n_in_, HT, cs0);
        strata::kernels::native_mmvq_il(type_, weights_, xq, xil, hl0, n_in_, split_rows0_, HT, cs0);
    } else {
        strata::kernels::native_mmvq(type_, weights_, xq, hl0, n_in_, split_rows0_, HT, cs0);
    }
    strata::kernels::argmax_rows_val_idx(hl0, HT, split_rows0_, 0, arg_scratch0, max_val0_, max_idx0_, cs0);
    if (m_nf_row != nullptr)
        strata::kernels::logits_nonfinite_rows(hl0, HT, split_rows0_, m_nf_row, cs0);
    ck_cuda(strata::rt::stream_wait_event(cs0, (strata::rt::Event) ev_done_, 0), "split head join ev_done");
    strata::kernels::argmax_merge_halves(max_val0_, max_idx0_, max_val1_, max_idx1_, HT, m_out_row, cs0);
    if (m_nf_row != nullptr)
        strata::kernels::or_u32_rows(m_nf_row, nf1_, HT * strata::kernels::kNonfiniteBlocks, cs0);
}

void NativeHead::materialize_logits(float* head_logits_dev0, int T, void* stream0) const {
    if (!is_split() || head_logits_dev0 == nullptr || T <= 0 || T > max_split_t_) return;
    auto cs0 = static_cast<strata::rt::Stream>(stream0);
    for (int t = T - 1; t >= 1; --t) {
        strata::rt::memcpy_async(head_logits_dev0 + (size_t) t * (size_t) n_out_,
                        head_logits_dev0 + (size_t) t * (size_t) split_rows0_,
                        (size_t) split_rows0_ * sizeof(float), strata::rt::CopyDeviceToDevice, cs0);
    }
    for (int t = 0; t < T; ++t) {
        strata::rt::memcpy_async(head_logits_dev0 + (size_t) t * (size_t) n_out_ + (size_t) split_rows0_,
                        peer_logits_ + (size_t) t * (size_t) split_rows1_,
                        (size_t) split_rows1_ * sizeof(float), strata::rt::CopyDefault, cs0);
    }
}

// ================================ plan v0.3 P6: THE NATIVE EMBEDDING ================================

namespace {
const NativeEmbed* g_embed = nullptr;
}
void set_native_embed(const NativeEmbed* e) { g_embed = e; }
const NativeEmbed* native_embed() { return g_embed; }

NativeEmbed::~NativeEmbed() {
    if (host_) strata::rt::free_host(host_);
    else if (dev_) strata::rt::free(const_cast<void*>(dev_));   // the VRAM fallback below
}

bool NativeEmbed::load(const std::vector<std::string>& shards, int64_t n_embd, int64_t n_vocab, std::string& err) {
    try {
        const strata::GgufModel model(shards);
        // --embd-gguf's one-tensor file (tools/embd_bf16_pack.py) says "strata-embd": only its tensor is checked
        const strata::MetaValue* arch = model.meta().get("general.architecture");
        err = arch != nullptr && arch->s == "strata-embd" ? std::string() : strata::check_engine_architecture(model.meta());
        if (!err.empty()) { err = "native embedding: " + err; return false; }
        size_t at = 0;
        const strata::TensorInfo* t = model.find("token_embd.weight", &at);
        const strata::GgufFile& gguf = model.shard(at);
        if (!t || t->shape.size() != 2 || t->shape[0] != (uint64_t) n_embd || t->shape[1] != (uint64_t) n_vocab ||
            !strata::kernels::embed_type_supported((int) t->type) || n_embd % 256) {
            err = "native embedding: token_embd.weight is absent, of another shape, or of a type without a GPU "
                  "dequantizer";
            return false;
        }
        row_ = strata::kernels::iq_row_bytes((int) t->type, n_embd);
        bytes_ = (uint64_t) row_ * (uint64_t) n_vocab;
        // the table is copied out of the mapping below: a truncated shard must be an error, not a read past EOF
        if (!model.in_bounds(*t, at) || strata::tensor_payload_bytes(*t) != bytes_) {
            err = "native embedding: token_embd.weight's payload is truncated or not " + std::to_string(bytes_) +
                  " B (" + gguf.path() + ")";
            bytes_ = 0;
            return false;
        }
        strata::platform::advise_willneed(gguf.tensor_data(*t), bytes_);   // copied out of the mapping below
        // STRATA_EMBED_VRAM=1: the table in the current device's VRAM instead of mapped host memory. The same
        // bytes, read by the same gather kernels through dev_ (bitwise the same rows); what changes is where a
        // prompt's scattered row reads go: over a PCIe Gen2 x4 link they cost more than the table's size in VRAM
        // is worth. Taken only with the table plus 512 MiB free; otherwise, or when the upload fails, the mapped
        // placement below is used as before (and the fallback is said).
        if (const char* ev = std::getenv("STRATA_EMBED_VRAM"); ev != nullptr && ev[0] == '1') {
            size_t free_b = 0, total_b = 0;
            const bool have_free = strata::rt::memory_info(&free_b, &total_b) == strata::rt::Ok;
            void* d = nullptr;
            if (have_free && (uint64_t) free_b > bytes_ + ((uint64_t) 512 << 20) &&
                strata::rt::malloc(&d, bytes_) == strata::rt::Ok) {
                if (strata::rt::memcpy(d, gguf.tensor_data(*t), bytes_, strata::rt::CopyHostToDevice) == strata::rt::Ok) {
                    std::fprintf(stderr, "strata: native embedding: STRATA_EMBED_VRAM=1: %llu MiB placed in VRAM "
                                         "(%llu MiB were free)\n",
                                 (unsigned long long) (bytes_ >> 20), (unsigned long long) (free_b >> 20));
                    dev_ = d;   // host_ stays null: the destructor frees dev_
                    type_ = (int) t->type;
                    n_embd_ = n_embd;
                    n_vocab_ = n_vocab;
                    return true;
                }
                (void) strata::rt::free(d);
            }
            (void) strata::rt::last_error();
            std::fprintf(stderr, "strata: native embedding: STRATA_EMBED_VRAM=1 not taken (%llu MiB free, the table "
                                 "needs %llu MiB plus 512 MiB): kept in mapped host memory\n",
                         (unsigned long long) (have_free ? free_b >> 20 : 0), (unsigned long long) (bytes_ >> 20));
        }
        strata::rt::Error host_err = strata::rt::host_alloc(&host_, bytes_, strata::rt::HostAllocMapped | strata::rt::HostAllocPortable);
        if (host_err != strata::rt::Ok) {
            // Under WSL2 the driver's pinned/mapped host budget (~1 GiB) can be spent by the GPU contexts
            // themselves (three cards). The table is only gathered from, so keep it in the current device's VRAM
            // instead: it costs its size there and reads faster than over PCIe.
            strata::rt::last_error();
            host_ = nullptr;
            void* d = nullptr;
            if (strata::rt::malloc(&d, bytes_) != strata::rt::Ok ||
                strata::rt::memcpy(d, gguf.tensor_data(*t), bytes_, strata::rt::CopyHostToDevice) != strata::rt::Ok) {
                if (d) strata::rt::free(d);
                strata::rt::last_error();
                err = "native embedding: cannot pin " + std::to_string(bytes_ >> 20) + " MiB: " +
                      strata::rt::error_string(host_err) + ", nor place it in VRAM";
                return false;
            }
            std::fprintf(stderr, "strata: native embedding: cannot pin %llu MiB, kept in VRAM instead\n",
                         (unsigned long long) (bytes_ >> 20));
            dev_ = d;
        } else {
            std::memcpy(host_, gguf.tensor_data(*t), bytes_);
            void* d = nullptr;
            if (strata::rt::host_get_device_pointer(&d, host_, 0) != strata::rt::Ok) {
                err = "native embedding: no device alias for the mapped table";
                return false;
            }
            dev_ = d;
        }
        type_ = (int) t->type;
        n_embd_ = n_embd;
        n_vocab_ = n_vocab;
        return true;
    } catch (const std::exception& e) {
        err = std::string("native embedding: ") + e.what();
        return false;
    }
}

void NativeEmbed::gather_dev(const int32_t* tokens, int64_t n_tok, float* out, void* stream) const {
    strata::kernels::iq_embed_rows(type_, dev_, row_, tokens, n_tok, n_embd_, out, stream);
}

void NativeEmbed::gather_one(int64_t token, float* out, void* stream) const {
    strata::kernels::iq_dequant_f32(type_, (const uint8_t*) dev_ + (size_t) token * row_, n_embd_, out, stream);
}

}  // namespace strata::core
