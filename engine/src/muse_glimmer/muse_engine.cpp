// src/muse_glimmer/muse_engine.cpp - a CPU engine for Muse-Glimmer 1.5 (GGUF architecture `muse-glimmer`).
//
// The model is a dense transformer:
//   x = embd[token]
//   per layer:
//     h = rms_norm(x, attn_norm)
//     q,k,v = h @ [wq, wk, wv]^T; q/k per-head rms_norm with q_norm/k_norm, then interleaved RoPE
//     attn = causal/sliding-window attention(q, k_cache, v_cache) * sigmoid(h @ attn_gate^T)
//     x += rms_norm(attn @ attn_output^T, post_attention_norm)
//     f = silu(rms_norm(x, ffn_norm) @ ffn_gate^T) * (rms_norm(x, ffn_norm) @ ffn_up^T)
//     x += rms_norm(f @ ffn_down^T, post_ffw_norm)
//   logits = rms_norm(x, output_norm) @ output^T; logits *= logit_scale;
//   logits = softcap * tanh(logits / softcap)
//
// Weights are read in place from the GGUF mmap.  The Q4_K / Q6_K / Q8_0 rows use Strata's own CPU row
// kernels (the same ones the Hy4-Flash CPU path uses); the F32 norms and small vectors are copied at load.
#include "strata/muse_glimmer/engine.hpp"

#include "strata/artifact/dequant.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/hy4flash_gguf/cpu/own_rows.hpp"
#include "own/act_format.hpp"
#ifdef STRATA_MUSE_GPU
#include "strata/muse_glimmer/gpu_backend.hpp"
#if defined(STRATA_HAVE_DFLASH2)
#include "strata/core/dflash2.hpp"
#endif
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(STRATA_MUSE_GPU) && defined(STRATA_HAVE_DFLASH2)
#define STRATA_MUSE_HAS_DF2 1
#else
#define STRATA_MUSE_HAS_DF2 0
#endif

namespace strata::muse_glimmer {
namespace {

using Clock = std::chrono::steady_clock;

double ms_since(const Clock::time_point& t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

// ---------------------------------------------------------------------------------------------------------
// GGUF geometry / tensor helpers
// ---------------------------------------------------------------------------------------------------------
struct Mat {
    const uint8_t* data = nullptr;
    uint32_t type = 0;
    int64_t k = 0;   // input width (row length)
    int64_t n = 0;   // output rows
    size_t row_bytes = 0;
};

uint64_t meta_u64(const GgufFile& g, const std::string& key) {
    const MetaValue* v = g.get(key);
    if (!v) throw std::runtime_error("muse-glimmer: missing metadata " + key);
    return (uint64_t)v->num();
}

float meta_f32(const GgufFile& g, const std::string& key, float def, bool required = true) {
    const MetaValue* v = g.get(key);
    if (!v) {
        if (required) throw std::runtime_error("muse-glimmer: missing metadata " + key);
        return def;
    }
    return (float)v->num();
}

size_t row_bytes_for(uint32_t type, int64_t k) {
    switch (type) {
    case 0: return (size_t)k * 4;              // F32
    case 1: return (size_t)k * 2;              // F16
    case 8: return (size_t)(k / 32) * 34;      // Q8_0
    case 12: return (size_t)(k / 256) * 144;   // Q4_K
    case 14: return (size_t)(k / 256) * 210;   // Q6_K
    default: return 0;
    }
}

Mat load_mat(const GgufFile& g, const std::string& name, int64_t k, int64_t n) {
    const TensorInfo* t = g.find(name);
    if (!t) throw std::runtime_error("muse-glimmer: missing tensor " + name);
    if (t->shape.size() != 2 || (int64_t)t->shape[0] != k || (int64_t)t->shape[1] != n)
        throw std::runtime_error("muse-glimmer: tensor " + name + " has an unexpected shape");
    Mat m;
    m.data = g.tensor_data(*t);
    m.type = t->type;
    m.k = k;
    m.n = n;
    m.row_bytes = row_bytes_for(t->type, k);
    if (m.row_bytes == 0)
        throw std::runtime_error("muse-glimmer: tensor " + name + " uses an unsupported GGUF type " +
                                 t->type_name());
    if (!std::strcmp(t->type_name(), "F16"))
        throw std::runtime_error("muse-glimmer: F16 matrix " + name + " is not supported (convert to Q4_K/Q8_0/F32)");
    return m;
}

std::vector<float> load_vec(const GgufFile& g, const std::string& name, int64_t n) {
    const TensorInfo* t = g.find(name);
    if (!t) throw std::runtime_error("muse-glimmer: missing tensor " + name);
    if (t->shape.size() != 1 || (int64_t)t->shape[0] != n)
        throw std::runtime_error("muse-glimmer: tensor " + name + " has an unexpected shape");
    std::vector<float> out((size_t)n);
    const uint8_t* p = g.tensor_data(*t);
    if (t->type == 0) {
        std::memcpy(out.data(), p, (size_t)n * 4);
    } else if (t->type == 1) {
        dequantize_f16(p, out.data(), (int)n);
    } else {
        throw std::runtime_error("muse-glimmer: tensor " + name + " must be F32/F16");
    }
    return out;
}

void dequant_row(const Mat& m, int64_t row, float* out) {
    const uint8_t* p = m.data + (size_t)row * m.row_bytes;
    switch (m.type) {
    case 0:
        std::memcpy(out, p, (size_t)m.k * 4);
        return;
    case 8:
        for (int64_t b = 0; b < m.k / 32; ++b) dequantize_q8_0(p + (size_t)b * 34, out + b * 32);
        return;
    case 12:
        for (int64_t b = 0; b < m.k / 256; ++b) dequantize_q4_K(p + (size_t)b * 144, out + b * 256);
        return;
    case 14:
        for (int64_t b = 0; b < m.k / 256; ++b) dequantize_q6_K(p + (size_t)b * 210, out + b * 256);
        return;
    default:
        throw std::runtime_error("muse-glimmer: cannot dequantize this tensor type");
    }
}

// ---------------------------------------------------------------------------------------------------------
// Model
// ---------------------------------------------------------------------------------------------------------
struct Layer {
    std::vector<float> attn_norm, ffn_norm, post_attention_norm, post_ffw_norm;
    std::vector<float> q_norm, k_norm;
    Mat wq, wk, wv, wgate, wo;
    Mat ffn_gate, ffn_up, ffn_down;
    bool sliding = true;
    std::vector<float> k_cache, v_cache;   // [position][n_head_kv][head_dim]
};

class Engine {
public:
    /// `split_at` / `split_devs` go straight to GpuRunner::create: empty keeps one stage on device 0;
    /// otherwise each K in `split_at` is the first layer of the next stage and `split_devs` names one device
    /// per stage (a single device index for every stage runs the same code path, which is the bit-exact check).
    Engine(const std::string& path, int ctx, bool want_gpu = true, std::vector<int> split_at = {},
           std::vector<int> split_devs = {}, std::string peer_bin = {})
        : ctx_(ctx), split_at_(std::move(split_at)), split_devs_(std::move(split_devs)),
          peer_bin_(std::move(peer_bin)) {
        g_ = std::make_unique<GgufFile>(path);
        const MetaValue* arch = g_->get("general.architecture");
        if (!arch || arch->s != "muse-glimmer")
            throw std::runtime_error("muse-glimmer: file architecture is not 'muse-glimmer'");
        n_layers_ = (int)meta_u64(*g_, "muse-glimmer.block_count");
        n_embd_ = (int)meta_u64(*g_, "muse-glimmer.embedding_length");
        n_ff_ = (int)meta_u64(*g_, "muse-glimmer.feed_forward_length");
        n_head_ = (int)meta_u64(*g_, "muse-glimmer.attention.head_count");
        n_head_kv_ = (int)meta_u64(*g_, "muse-glimmer.attention.head_count_kv");
        head_dim_ = (int)meta_u64(*g_, "muse-glimmer.attention.key_length");
        rope_base_ = meta_f32(*g_, "muse-glimmer.rope.freq_base", 500000.0f);
        rms_eps_ = meta_f32(*g_, "muse-glimmer.attention.layer_norm_rms_epsilon", 1e-5f);
        softcap_ = meta_f32(*g_, "muse-glimmer.final_logit_softcapping", 0.0f, false);
        logit_scale_ = meta_f32(*g_, "muse-glimmer.logit_scale", 1.0f, false);
        swa_ = (int)meta_u64(*g_, "muse-glimmer.attention.sliding_window");
        if (n_embd_ % 256 != 0 || n_ff_ % 256 != 0 || head_dim_ <= 0 || n_head_ <= 0 || n_head_kv_ <= 0 ||
            n_head_ % n_head_kv_ != 0 || head_dim_ % 2 != 0)
            throw std::runtime_error("muse-glimmer: unsupported geometry in GGUF metadata");

        const TensorInfo* emb = g_->find("token_embd.weight");
        if (!emb) throw std::runtime_error("muse-glimmer: missing token_embd.weight");
        if (emb->shape.size() != 2 || (int64_t)emb->shape[0] != n_embd_)
            throw std::runtime_error("muse-glimmer: token_embd.weight has an unexpected shape");
        n_vocab_ = (int64_t)emb->shape[1];
        token_embd_ = load_mat(*g_, "token_embd.weight", n_embd_, n_vocab_);
        output_ = load_mat(*g_, "output.weight", n_embd_, n_vocab_);
        output_norm_ = load_vec(*g_, "output_norm.weight", n_embd_);

        const std::vector<bool> pattern = read_pattern();
        if ((int)pattern.size() != n_layers_)
            throw std::runtime_error("muse-glimmer: sliding_window_pattern length does not match block_count");

        layers_.resize((size_t)n_layers_);
        for (int l = 0; l < n_layers_; ++l) {
            Layer& L = layers_[(size_t)l];
            const std::string p = "blk." + std::to_string(l) + ".";
            L.attn_norm = load_vec(*g_, p + "attn_norm.weight", n_embd_);
            L.ffn_norm = load_vec(*g_, p + "ffn_norm.weight", n_embd_);
            L.post_attention_norm = load_vec(*g_, p + "post_attention_norm.weight", n_embd_);
            L.post_ffw_norm = load_vec(*g_, p + "post_ffw_norm.weight", n_embd_);
            L.q_norm = load_vec(*g_, p + "attn_q_norm.weight", head_dim_);
            L.k_norm = load_vec(*g_, p + "attn_k_norm.weight", head_dim_);
            L.wq = load_mat(*g_, p + "attn_q.weight", n_embd_, (int64_t)n_head_ * head_dim_);
            L.wk = load_mat(*g_, p + "attn_k.weight", n_embd_, (int64_t)n_head_kv_ * head_dim_);
            L.wv = load_mat(*g_, p + "attn_v.weight", n_embd_, (int64_t)n_head_kv_ * head_dim_);
            L.wgate = load_mat(*g_, p + "attn_gate.weight", n_embd_, (int64_t)n_head_ * head_dim_);
            L.wo = load_mat(*g_, p + "attn_output.weight", (int64_t)n_head_ * head_dim_, n_embd_);
            L.ffn_gate = load_mat(*g_, p + "ffn_gate.weight", n_embd_, n_ff_);
            L.ffn_up = load_mat(*g_, p + "ffn_up.weight", n_embd_, n_ff_);
            L.ffn_down = load_mat(*g_, p + "ffn_down.weight", n_ff_, n_embd_);
            L.sliding = pattern[(size_t)l];
        }

        const int max_batch = 32;
        auto alloc = [max_batch](size_t per_row, int extra = 0) {
            return std::vector<float>((size_t)max_batch * per_row + (size_t)extra, 0.0f);
        };
        x_ = alloc((size_t)n_embd_);
        h_ = alloc((size_t)n_embd_);
        h2_ = alloc((size_t)n_embd_);
        o_ = alloc((size_t)n_embd_);
        fd_ = alloc((size_t)n_embd_);
        q_ = alloc((size_t)n_head_ * head_dim_);
        k_ = alloc((size_t)n_head_kv_ * head_dim_);
        v_ = alloc((size_t)n_head_kv_ * head_dim_);
        attn_ = alloc((size_t)n_head_ * head_dim_);
        gate_ = alloc((size_t)n_head_ * head_dim_);
        fg_ = alloc((size_t)n_ff_);
        fu_ = alloc((size_t)n_ff_);
        ffn_ = alloc((size_t)n_ff_);
        final_h_.resize((size_t)n_embd_);
        logits_.resize((size_t)n_vocab_);
        scores_.resize((size_t)std::max(1, ctx_));

#ifdef STRATA_MUSE_GPU
        if (want_gpu) {
            ModelView mv;
            mv.n_layers = n_layers_;
            mv.n_embd = n_embd_;
            mv.n_ff = n_ff_;
            mv.n_head = n_head_;
            mv.n_head_kv = n_head_kv_;
            mv.head_dim = head_dim_;
            mv.ctx = ctx_;
            mv.swa = swa_;
            mv.rope_base = rope_base_;
            mv.rms_eps = rms_eps_;
            mv.softcap = softcap_;
            mv.logit_scale = logit_scale_;
            mv.n_vocab = n_vocab_;
            mv.token_embd = view_of(token_embd_);
            mv.output = view_of(output_);
            mv.output_norm = output_norm_.data();
            std::vector<LayerView> lv((size_t)n_layers_);
            for (int l = 0; l < n_layers_; ++l) {
                const Layer& L = layers_[(size_t)l];
                LayerView& V = lv[(size_t)l];
                V.attn_norm = L.attn_norm.data();
                V.ffn_norm = L.ffn_norm.data();
                V.post_attention_norm = L.post_attention_norm.data();
                V.post_ffw_norm = L.post_ffw_norm.data();
                V.q_norm = L.q_norm.data();
                V.k_norm = L.k_norm.data();
                V.wq = view_of(L.wq);
                V.wk = view_of(L.wk);
                V.wv = view_of(L.wv);
                V.wgate = view_of(L.wgate);
                V.wo = view_of(L.wo);
                V.ffn_gate = view_of(L.ffn_gate);
                V.ffn_up = view_of(L.ffn_up);
                V.ffn_down = view_of(L.ffn_down);
                V.sliding = L.sliding;
            }
            mv.layers = lv.data();
            std::string err;
            gpu_ = GpuRunner::create(mv, &err, split_at_, split_devs_, peer_bin_, path);
            if (gpu_) {
                device_desc_ = "gpu (" + gpu_->device_name() + ")";
            } else if (!peer_bin_.empty()) {
                throw std::runtime_error("muse-glimmer: stage peer unavailable: " + err);
            } else {
                std::fprintf(stderr, "strata-muse: GPU backend unavailable (%s); using CPU\n", err.c_str());
                device_desc_ = "cpu";
            }
        } else {
            device_desc_ = "cpu";
        }
#else
        (void)want_gpu;
        device_desc_ = "cpu";
#endif
    }

    const std::string& device() const { return device_desc_; }
    int ctx() const { return ctx_; }
    int n_layers() const { return n_layers_; }
    int n_embd() const { return n_embd_; }
    int64_t n_vocab() const { return n_vocab_; }
    int head_dim() const { return head_dim_; }
    int n_head() const { return n_head_; }
    int n_head_kv() const { return n_head_kv_; }
    const std::vector<float>& logits() const {
#ifdef STRATA_MUSE_GPU
        if (gpu_) return gpu_->logits();
#endif
        return logits_;
    }

    void reset() {
#ifdef STRATA_MUSE_GPU
        if (gpu_) gpu_->reset();
#if defined(STRATA_HAVE_DFLASH2)
        if (df2_) df2_->reset();
        spec_rounds_ = spec_drafted_ = spec_accepted_ = 0;
        spec_draft_ms_ = spec_verify_ms_ = 0;
#endif
#endif
        for (auto& L : layers_) {
            L.k_cache.clear();
            L.v_cache.clear();
        }
    }

#if defined(STRATA_MUSE_GPU) && defined(STRATA_HAVE_DFLASH2)
    bool draft_active() const { return draft_on_; }
    int draft_max() const { return draft_max_; }
    void set_draft_conf(float p) { draft_conf_ = p; }
    double draft_conf() const { return draft_conf_; }
    bool enable_draft(const std::string& pack, int max_drafts, std::string& err);
    bool prompt_context(const int32_t* ids, int n, int pos, bool last, std::string& err);
    int draft_round(int n_new, int64_t pos0, int32_t anchor, int32_t* drafts, float* probs, std::string& err);
    bool verify_window(const int32_t* window, int nt, int pos, int32_t* out, std::string& err);
    void note_window(const int32_t* toks, int n, int pos);
    void spec_record(int drafted, int accepted, double draft_ms, double verify_ms) {
        ++spec_rounds_;
        spec_drafted_ += drafted;
        spec_accepted_ += accepted;
        spec_draft_ms_ += draft_ms;
        spec_verify_ms_ += verify_ms;
    }
    long long spec_rounds() const { return spec_rounds_; }
    long long spec_drafted() const { return spec_drafted_; }
    long long spec_accepted() const { return spec_accepted_; }
    double spec_draft_ms() const { return spec_draft_ms_; }
    double spec_verify_ms() const { return spec_verify_ms_; }
#endif

    /// Process `nt` tokens at positions [pos, pos+nt).  Leaves logits for the last token in `logits_`
    /// when `want_logits` is true.
    void forward(const int32_t* tokens, int nt, int pos, bool want_logits) {
        if (nt <= 0) return;
        if (pos < 0 || pos + nt > ctx_)
            throw std::runtime_error("muse-glimmer: position exceeds context (" + std::to_string(ctx_) + ")");
        if (nt > 32) throw std::runtime_error("muse-glimmer: internal batch limit is 32");
        for (int t = 0; t < nt; ++t) {
            if (tokens[t] < 0 || tokens[t] >= n_vocab_)
                throw std::runtime_error("muse-glimmer: token id outside vocabulary");
        }
#ifdef STRATA_MUSE_GPU
        if (gpu_) {
            gpu_->forward(tokens, nt, pos, want_logits);
            return;
        }
#endif

        for (int t = 0; t < nt; ++t) {
            if (tokens[t] < 0 || tokens[t] >= n_vocab_)
                throw std::runtime_error("muse-glimmer: token id outside vocabulary");
            float* xr = x_.data() + (size_t)t * n_embd_;
            dequant_row(token_embd_, tokens[t], xr);
            rmsnorm_weightless(xr, n_embd_, rms_eps_);
        }

        const int q_dim = n_head_ * head_dim_;
        const int kv_dim = n_head_kv_ * head_dim_;
        const int group = n_head_ / n_head_kv_;

        for (int l = 0; l < n_layers_; ++l) {
            Layer& L = layers_[(size_t)l];
            for (int t = 0; t < nt; ++t) rmsnorm(x_.data() + (size_t)t * n_embd_, L.attn_norm.data(), n_embd_, rms_eps_, h_.data() + (size_t)t * n_embd_);

            matmul(L.wq, h_.data(), nt, q_.data());
            matmul(L.wk, h_.data(), nt, k_.data());
            matmul(L.wv, h_.data(), nt, v_.data());

            const size_t need = (size_t)(pos + nt) * (size_t)kv_dim;
            if (L.k_cache.size() < need) { L.k_cache.resize(need); L.v_cache.resize(need); }

            for (int t = 0; t < nt; ++t) {
                const int p = pos + t;
                float* qt = q_.data() + (size_t)t * q_dim;
                for (int hd = 0; hd < n_head_; ++hd) {
                    float* qh = qt + (size_t)hd * head_dim_;
                    rmsnorm_head(qh, L.q_norm.data(), head_dim_, rms_eps_);
                    if (L.sliding) rope(qh, p, head_dim_);
                }
                const float* kt = k_.data() + (size_t)t * kv_dim;
                const float* vt = v_.data() + (size_t)t * kv_dim;
                float* kc = L.k_cache.data() + (size_t)p * kv_dim;
                float* vc = L.v_cache.data() + (size_t)p * kv_dim;
                for (int hd = 0; hd < n_head_kv_; ++hd) {
                    const float* kh = kt + (size_t)hd * head_dim_;
                    float* dst = kc + (size_t)hd * head_dim_;
                    std::memcpy(dst, kh, (size_t)head_dim_ * 4);
                    rmsnorm_head(dst, L.k_norm.data(), head_dim_, rms_eps_);
                    if (L.sliding) rope(dst, p, head_dim_);
                    std::memcpy(vc + (size_t)hd * head_dim_, vt + (size_t)hd * head_dim_, (size_t)head_dim_ * 4);
                }
            }

            // attention: parallel over (token in batch, query head)
            float* attn = attn_.data();
#pragma omp parallel for schedule(static) if (nt * n_head_ >= 4)
            for (int job = 0; job < nt * n_head_; ++job) {
                const int t = job / n_head_;
                const int qh = job % n_head_;
                const int p = pos + t;
                const int kvh = qh / group;
                const float* qv = q_.data() + (size_t)t * q_dim + (size_t)qh * head_dim_;
                const float* kc = L.k_cache.data();
                const float* vc = L.v_cache.data();
                const int min_pos = (L.sliding && swa_ > 0) ? std::max(0, p - swa_ + 1) : 0;
                const int n_keys = p - min_pos + 1;
                thread_local std::vector<float> sc;
                if ((int)sc.size() < n_keys) sc.resize((size_t)n_keys);
                const float scale = 1.0f / std::sqrt((float)head_dim_);
                float mx = -std::numeric_limits<float>::infinity();
                for (int j = 0; j < n_keys; ++j) {
                    const int kp = min_pos + j;
                    const float* kj = kc + (size_t)kp * kv_dim + (size_t)kvh * head_dim_;
                    float dot = 0.0f;
                    for (int d = 0; d < head_dim_; ++d) dot += qv[d] * kj[d];
                    const float s = dot * scale;
                    sc[(size_t)j] = s;
                    if (s > mx) mx = s;
                }
                float sum = 0.0f;
                for (int j = 0; j < n_keys; ++j) {
                    const float e = std::exp(sc[(size_t)j] - mx);
                    sc[(size_t)j] = e;
                    sum += e;
                }
                const float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
                float* out = attn + (size_t)t * q_dim + (size_t)qh * head_dim_;
                std::memset(out, 0, (size_t)head_dim_ * 4);
                for (int j = 0; j < n_keys; ++j) {
                    const float w = sc[(size_t)j] * inv;
                    if (w == 0.0f) continue;
                    const int kp = min_pos + j;
                    const float* vj = vc + (size_t)kp * kv_dim + (size_t)kvh * head_dim_;
                    for (int d = 0; d < head_dim_; ++d) out[d] += w * vj[d];
                }
            }

            matmul(L.wgate, h_.data(), nt, gate_.data());
            for (int i = 0; i < nt * q_dim; ++i) {
                const float g = 1.0f / (1.0f + std::exp(-gate_[(size_t)i]));
                attn[(size_t)i] *= g;
            }
            matmul(L.wo, attn, nt, o_.data());
            for (int t = 0; t < nt; ++t) {
                float* xr = x_.data() + (size_t)t * n_embd_;
                float* orow = o_.data() + (size_t)t * n_embd_;
                rmsnorm(orow, L.post_attention_norm.data(), n_embd_, 1e-8f, orow);
                for (int i = 0; i < n_embd_; ++i) xr[i] += orow[i];
            }

            for (int t = 0; t < nt; ++t)
                rmsnorm(x_.data() + (size_t)t * n_embd_, L.ffn_norm.data(), n_embd_, rms_eps_, h2_.data() + (size_t)t * n_embd_);
            matmul(L.ffn_gate, h2_.data(), nt, fg_.data());
            matmul(L.ffn_up, h2_.data(), nt, fu_.data());
            for (int i = 0; i < nt * n_ff_; ++i) {
                const float g = fg_[(size_t)i];
                const float silu = g / (1.0f + std::exp(-g));
                ffn_[(size_t)i] = silu * fu_[(size_t)i];
            }
            matmul(L.ffn_down, ffn_.data(), nt, fd_.data());
            for (int t = 0; t < nt; ++t) {
                float* xr = x_.data() + (size_t)t * n_embd_;
                float* frow = fd_.data() + (size_t)t * n_embd_;
                rmsnorm(frow, L.post_ffw_norm.data(), n_embd_, 1e-8f, frow);
                for (int i = 0; i < n_embd_; ++i) xr[i] += frow[i];
            }
        }

        if (want_logits) {
            const float* last = x_.data() + (size_t)(nt - 1) * n_embd_;
            rmsnorm(last, output_norm_.data(), n_embd_, rms_eps_, final_h_.data());
            matmul(output_, final_h_.data(), 1, logits_.data());
            for (int64_t i = 0; i < n_vocab_; ++i) {
                float v = logits_[(size_t)i] * logit_scale_;
                if (softcap_ > 0.0f) v = softcap_ * std::tanh(v / softcap_);
                logits_[(size_t)i] = v;
            }
        }
    }

private:
    std::vector<bool> read_pattern() const {
        const MetaValue* p = g_->get("muse-glimmer.attention.sliding_window_pattern");
        if (!p) throw std::runtime_error("muse-glimmer: missing sliding_window_pattern");
        std::vector<bool> out;
        if (p->count > 0 && p->items.empty()) throw std::runtime_error("muse-glimmer: empty sliding_window_pattern");
        for (const auto& it : p->items) out.push_back(it.u != 0);
        return out;
    }

    static void rmsnorm_weightless(float* x, int n, float eps) {
        float ss = 0.0f;
        for (int i = 0; i < n; ++i) ss += x[i] * x[i];
        const float inv = 1.0f / std::sqrt(ss / (float)n + eps);
        for (int i = 0; i < n; ++i) x[i] *= inv;
    }

    static void rmsnorm(const float* x, const float* w, int n, float eps, float* out) {
        float ss = 0.0f;
        for (int i = 0; i < n; ++i) ss += x[i] * x[i];
        const float inv = 1.0f / std::sqrt(ss / (float)n + eps);
        for (int i = 0; i < n; ++i) out[i] = x[i] * inv * w[i];
    }

    static void rmsnorm_head(float* x, const float* w, int n, float eps) {
        float ss = 0.0f;
        for (int i = 0; i < n; ++i) ss += x[i] * x[i];
        const float inv = 1.0f / std::sqrt(ss / (float)n + eps);
        for (int i = 0; i < n; ++i) x[i] = x[i] * inv * w[i];
    }

    void rope(float* x, int pos, int n) const {
        for (int i = 0; i < n; i += 2) {
            const float theta = std::pow(rope_base_, -(float)i / (float)n);
            const float a = (float)pos * theta;
            const float c = std::cos(a), s = std::sin(a);
            const float x0 = x[i], x1 = x[i + 1];
            x[i] = x0 * c - x1 * s;
            x[i + 1] = x0 * s + x1 * c;
        }
    }

    void matmul(const Mat& m, const float* X, int nt, float* Y) {
        const int64_t K = m.k, N = m.n;
        const bool quant_rows = (m.type == 8 || m.type == 12 || m.type == 14);
        if (quant_rows) {
            const auto& kr = hy4_flash::cpu::own_rows::best();
            auto qfn = kr.quant;
            auto dfn = kr.for_type((int)m.type);
            if (!qfn || !dfn) throw std::runtime_error("muse-glimmer: no CPU row kernel for this weight type");
            const size_t ab_row = hy4_flash::own::act_row_bytes(K);
            if (act_.size() < (size_t)nt * ab_row) act_.resize((size_t)nt * ab_row);
            std::vector<const void*> aptrs((size_t)nt);
            std::vector<float*> optrs((size_t)nt);
            for (int t = 0; t < nt; ++t) {
                uint8_t* dst = act_.data() + (size_t)t * ab_row;
                qfn(X + (size_t)t * K, K, dst);
                aptrs[(size_t)t] = dst;
                optrs[(size_t)t] = Y + (size_t)t * N;
            }
            #pragma omp parallel
            {
                int T = 1, id = 0;
#ifdef _OPENMP
                T = omp_get_num_threads();
                id = omp_get_thread_num();
#endif
                const int64_t r0 = N * id / T, r1 = N * (id + 1) / T;
                if (r0 < r1) dfn(m.data, m.row_bytes, K, aptrs.data(), nt, (int)r0, (int)r1, optrs.data());
            }
            return;
        }
        if (m.type == 0) {
            const float* W = reinterpret_cast<const float*>(m.data);
#pragma omp parallel for schedule(static)
            for (int64_t r = 0; r < N; ++r) {
                const float* wr = W + (size_t)r * K;
                for (int t = 0; t < nt; ++t) {
                    const float* xr = X + (size_t)t * K;
                    float acc = 0.0f;
                    for (int64_t i = 0; i < K; ++i) acc += wr[i] * xr[i];
                    Y[(size_t)t * N + r] = acc;
                }
            }
            return;
        }
        throw std::runtime_error("muse-glimmer: matmul with unsupported weight type");
    }

#ifdef STRATA_MUSE_GPU
    static MatView view_of(const Mat& m) {
        MatView v;
        v.data = m.data;
        v.type = m.type;
        v.k = m.k;
        v.n = m.n;
        v.row_bytes = m.row_bytes;
        return v;
    }
#endif

    std::unique_ptr<GgufFile> g_;
#ifdef STRATA_MUSE_GPU
    std::unique_ptr<GpuRunner> gpu_;
    std::vector<int> split_at_, split_devs_;
    std::string peer_bin_;
#if defined(STRATA_HAVE_DFLASH2)
    std::unique_ptr<strata::core::Dflash2Drafter> df2_;
    bool draft_on_ = false;
    int draft_max_ = 0;
    double draft_conf_ = 0.5;
    long long spec_rounds_ = 0, spec_drafted_ = 0, spec_accepted_ = 0;
    double spec_draft_ms_ = 0, spec_verify_ms_ = 0;
#endif
#endif
    std::string device_desc_ = "cpu";
    int ctx_ = 4096;
    int n_layers_ = 0, n_embd_ = 0, n_ff_ = 0, n_head_ = 0, n_head_kv_ = 0, head_dim_ = 0, swa_ = 2048;
    float rope_base_ = 500000.0f, rms_eps_ = 1e-5f, softcap_ = 0.0f, logit_scale_ = 1.0f;
    int64_t n_vocab_ = 0;
    Mat token_embd_, output_;
    std::vector<float> output_norm_;
    std::vector<Layer> layers_;
    std::vector<float> x_, h_, h2_, o_, fd_, q_, k_, v_, attn_, gate_, fg_, fu_, ffn_, final_h_, logits_, scores_;
    std::vector<uint8_t> act_;
};

#if defined(STRATA_MUSE_GPU) && defined(STRATA_HAVE_DFLASH2)
bool Engine::enable_draft(const std::string& pack, int max_drafts, std::string& err) {
    if (!gpu_) { err = "GPU backend unavailable"; return false; }
    const char* mode = std::getenv("STRATA_DF2_ATTN_MODE");
    if (mode == nullptr || mode[0] == '\0') {
#ifdef _WIN32
        _putenv_s("STRATA_DF2_ATTN_MODE", "noncausal");
#else
        setenv("STRATA_DF2_ATTN_MODE", "noncausal", 1);
#endif
    }
    auto d = std::make_unique<strata::core::Dflash2Drafter>();
    if (!d->load(pack, 0, err)) return false;
    int md = d->max_drafts();
    if (max_drafts > 0 && max_drafts < md) md = max_drafts;
    else if (max_drafts <= 0) md = std::min(md, 8);
    d->set_max_drafts(md);
    const std::vector<int> tl = d->tap_layers();
    if (!gpu_->set_taps(tl.data(), (int)tl.size(), &err)) return false;
    strata::core::Dflash2Drafter::EmbedFn embed = [this](const int32_t* toks, int n, float* out, cudaStream_t cs) {
        gpu_->embed_dev(toks, n, out, (void*)cs);
    };
    if (!d->bind_raw(embed, gpu_->output_weights_device(), gpu_->output_weight_type(), n_vocab_, {}, err))
        return false;
    if (!gpu_->prepare_draft(&err)) return false;   // a stage runner can load what the drafter reads here
    if (!d->prepare(gpu_->taps_device(), err)) return false;
    df2_ = std::move(d);
    draft_max_ = md;
    draft_on_ = true;
    return true;
}

bool Engine::prompt_context(const int32_t* ids, int n, int pos, bool last, std::string& err) {
    if (!draft_on_) return true;
    const float* taps = gpu_->taps_device();
    const int nctx = last ? n - 1 : n;
    if (nctx > 0) {
        gpu_->sync();
        if (!df2_->context(taps, nctx, pos, err)) return false;
    }
    if (last && n > 0) gpu_->copy_taps_row(0, n - 1);
    if (n > 0) df2_->note_rows(ids, n, pos);
    return true;
}

int Engine::draft_round(int n_new, int64_t pos0, int32_t anchor, int32_t* drafts, float* probs, std::string& err) {
    int32_t d[16] = {};
    float pr[16] = {};
    const int rows = std::min(draft_max_, 15);
    gpu_->sync();
    if (!df2_->draft(gpu_->taps_device(), n_new, pos0, anchor, d, pr, err)) return -1;
    for (int i = 0; i < rows; ++i) {
        drafts[i] = d[i];
        if (probs) probs[i] = pr[i];
    }
    return rows;
}

bool Engine::verify_window(const int32_t* window, int nt, int pos, int32_t* out, std::string& err) {
    try {
        gpu_->verify(window, nt, pos, out, false);
    } catch (const std::exception& ex) {
        err = ex.what();
        return false;
    }
    return true;
}

void Engine::note_window(const int32_t* toks, int n, int pos) {
    if (draft_on_ && n > 0) df2_->note_rows(toks, n, pos);
}
#endif

// ---------------------------------------------------------------------------------------------------------
// Sampling
// ---------------------------------------------------------------------------------------------------------
struct Sampling {
    float temperature = 0.0f;
    float top_p = 1.0f;
    float min_p = 0.0f;
    int top_k = 0;
    float penalty_repeat = 1.0f, penalty_freq = 0.0f, penalty_present = 0.0f;
    int penalty_last_n = 64;
    uint64_t seed = 0;
    bool ignore_eos = false;
};

int sample_token(const std::vector<float>& logits, const std::vector<int32_t>& history, const Sampling& s,
                 std::mt19937_64& rng) {
    const int n = (int)logits.size();
    if (s.temperature <= 0.0f) {
        int best = 0;
        float bv = logits[0];
        for (int i = 1; i < n; ++i)
            if (logits[(size_t)i] > bv) { bv = logits[(size_t)i]; best = i; }
        return best;
    }
    static thread_local std::vector<float> work;
    work.assign(logits.begin(), logits.end());
    if (s.penalty_repeat != 1.0f || s.penalty_freq != 0.0f || s.penalty_present != 0.0f) {
        const int from = std::max(0, (int)history.size() - std::max(0, s.penalty_last_n));
        std::vector<int> counts((size_t)n, 0);
        for (int i = from; i < (int)history.size(); ++i) {
            const int t = history[(size_t)i];
            if (t >= 0 && t < n) ++counts[(size_t)t];
        }
        for (int i = 0; i < n; ++i) {
            const int c = counts[(size_t)i];
            if (!c) continue;
            if (s.penalty_present != 0.0f) work[(size_t)i] -= s.penalty_present;
            if (s.penalty_freq != 0.0f) work[(size_t)i] -= s.penalty_freq * (float)c;
            if (s.penalty_repeat != 1.0f) work[(size_t)i] = work[(size_t)i] > 0.0f ? work[(size_t)i] / s.penalty_repeat
                                                                                     : work[(size_t)i] * s.penalty_repeat;
        }
    }
    const float inv_t = 1.0f / s.temperature;
    float mx = -std::numeric_limits<float>::infinity();
    for (int i = 0; i < n; ++i) {
        work[(size_t)i] *= inv_t;
        if (work[(size_t)i] > mx) mx = work[(size_t)i];
    }
    std::vector<float> probs((size_t)n);
    double total = 0.0;
    for (int i = 0; i < n; ++i) {
        const float e = std::exp(work[(size_t)i] - mx);
        probs[(size_t)i] = e;
        total += e;
    }
    if (total <= 0.0) return 0;
    std::vector<int> idx;
    idx.reserve((size_t)std::min<int>(n, 4096));
    if (s.top_k > 0 && s.top_k < n) {
        idx.resize((size_t)n);
        for (int i = 0; i < n; ++i) idx[(size_t)i] = i;
        std::nth_element(idx.begin(), idx.begin() + s.top_k, idx.end(), [&](int a, int b) {
            return work[(size_t)a] > work[(size_t)b];
        });
        idx.resize((size_t)s.top_k);
    } else {
        idx.resize((size_t)n);
        for (int i = 0; i < n; ++i) idx[(size_t)i] = i;
    }
    std::sort(idx.begin(), idx.end(), [&](int a, int b) { return work[(size_t)a] > work[(size_t)b]; });
    const float maxp = probs[(size_t)idx[0]] / (float)total;
    std::vector<int> keep;
    keep.reserve(idx.size());
    double cum = 0.0;
    for (int id : idx) {
        const float p = probs[(size_t)id] / (float)total;
        if (s.min_p > 0.0f && p < s.min_p * maxp) break;
        keep.push_back(id);
        cum += p;
        if (s.top_p < 1.0f && cum >= s.top_p) break;
    }
    if (keep.empty()) keep.push_back(idx[0]);
    double mass = 0.0;
    for (int id : keep) mass += probs[(size_t)id] / total;
    std::uniform_real_distribution<double> u(0.0, 1.0);
    double r = u(rng) * mass;
    for (int id : keep) {
        r -= probs[(size_t)id] / total;
        if (r <= 0.0) return id;
    }
    return keep.back();
}

std::vector<int32_t> parse_ids(const std::string& s, bool& ok) {
    std::vector<int32_t> ids;
    ok = true;
    size_t i = 0;
    while (i < s.size()) {
        size_t c = s.find(',', i);
        std::string part = s.substr(i, c == std::string::npos ? std::string::npos : c - i);
        if (!part.empty()) {
            char* end = nullptr;
            long v = std::strtol(part.c_str(), &end, 10);
            if (!end || *end != '\0' || v < 0) { ok = false; return ids; }
            ids.push_back((int32_t)v);
        }
        if (c == std::string::npos) break;
        i = c + 1;
    }
    return ids;
}

std::vector<std::string> split_fields(const std::string& line) {
    std::vector<std::string> f;
    for (size_t i = 0; i < line.size();) {
        while (i < line.size() && line[i] == ' ') ++i;
        size_t s = i;
        while (i < line.size() && line[i] != ' ') ++i;
        if (i > s) f.push_back(line.substr(s, i - s));
    }
    return f;
}

#if STRATA_MUSE_HAS_DF2
// Greedy decode with DFlash2 block drafts.  `first` was sampled from the logits of the last prompt row and
// is emitted first; `pos` is the position where `first` is fed (prompt length).  `emit` returns true to keep
// generating and handles EOS / length / cancel.  The drafter's context rows for the prompt were committed by
// prompt_context(), with the last prompt row left in the taps base for the first draft round.
//
// Each round drafts up to draft_max() tokens from the anchor; the confidence product of the selector's
// pick truncates the verify window where it falls below draft_conf().  A round whose drafts keep failing
// (a prompt where the drafter has no signal, e.g. arbitrary token ids) falls back to plain one-token
// decode after a few rounds instead of paying the draft cost for every token.
inline int32_t greedy_argmax(const std::vector<float>& lg) {
    int32_t best = 0;
    float bv = lg.empty() ? 0.0f : lg[0];
    for (size_t i = 1; i < lg.size(); ++i) {
        if (lg[(size_t)i] > bv) { bv = lg[(size_t)i]; best = (int32_t)i; }
    }
    return best;
}

template <class Emit>
bool spec_decode(Engine& e, int32_t first, int pos, int max_out, Emit&& emit, std::string& err) {
    // STRATA_MUSE_SPEC_TRACE=1 prints one line per speculative round: the draft confidences, the
    // proposed tokens and the target's own argmax for the same positions.  It is the only way to
    // tell "the drafter proposes noise" from "the drafter is right but one position off".
    static const bool trace = []() {
        const char* v = std::getenv("STRATA_MUSE_SPEC_TRACE");
        return v != nullptr && v[0] != '0';
    }();
    int produced = 0;
    if (!emit(first)) return true;
    ++produced;
    int32_t anchor = first;
    int p = pos;
    int pend_n = 1;
    int64_t pend_pos0 = (int64_t)pos - 1;
    const int maxd = e.draft_max();
    const double conf = e.draft_conf();
    int32_t drafts[16] = {}, outv[16] = {}, window[16] = {};
    float pr[16] = {};
    long long rounds = 0, accepted_sum = 0;
    bool fallback = false;
    while (produced < max_out) {
        if (fallback) {
            while (produced < max_out) {
                if (p + 1 > e.ctx()) return true;
                e.forward(&anchor, 1, p, true);
                const int32_t nx = greedy_argmax(e.logits());
                if (!emit(nx)) return true;
                ++produced;
                anchor = nx;
                ++p;
            }
            return true;
        }
        if (p >= e.ctx()) break;
        if ((rounds >= 2 && accepted_sum == 0) || (rounds >= 6 && accepted_sum * 2 < rounds)) {
            fallback = true;
            continue;
        }
        const int remaining = max_out - produced;
        const int room = e.ctx() - p;
        int T = std::min(std::min(1 + maxd, room), remaining);
        if (T <= 0) break;
        if (T == 1) {
            if (!e.verify_window(&anchor, 1, p, outv, err)) return false;
            if (!emit(outv[0])) return true;
            ++produced;
            if (produced >= max_out) return true;
            e.note_window(&anchor, 1, p);
            anchor = outv[0];
            pend_n = 1;
            pend_pos0 = p;
            ++p;
            ++rounds;
            continue;
        }
        const auto td0 = Clock::now();
        const int nd = e.draft_round(pend_n, pend_pos0, anchor, drafts, pr, err);
        const double draft_ms = ms_since(td0);
        if (nd < 0) return false;
        if (nd + 1 < T) T = nd + 1;
        if (conf > 0.0) {
            double chain = 1.0;
            int lim = 1;
            while (lim < T && (chain *= (double) pr[lim - 1]) >= conf) ++lim;
            T = lim;
        }
        if (T == 1) {
            const auto tv0 = Clock::now();
            if (!e.verify_window(&anchor, 1, p, outv, err)) return false;
            const double verify_ms = ms_since(tv0);
            if (trace) {
                std::fprintf(stderr,
                             "R pos=%d anchor=%d maxd=%d nd=%d acc=0 draft_ms=%.1f verify_ms=%.1f | conf0=%.4f | | | %d\n",
                             p, (int)anchor, maxd, nd, draft_ms, verify_ms, nd > 0 ? (double)pr[0] : 0.0, (int)outv[0]);
                std::fflush(stderr);
            }
            e.spec_record(0, 0, draft_ms, verify_ms);
            if (!emit(outv[0])) return true;
            ++produced;
            ++rounds;
            if (produced >= max_out) return true;
            e.note_window(&anchor, 1, p);
            anchor = outv[0];
            pend_n = 1;
            pend_pos0 = p;
            ++p;
            continue;
        }
        window[0] = anchor;
        for (int i = 0; i < T - 1; ++i) window[i + 1] = drafts[i];
        const auto tv0 = Clock::now();
        if (!e.verify_window(window, T, p, outv, err)) return false;
        const double verify_ms = ms_since(tv0);
        int a = 0;
        while (a < T - 1 && window[a + 1] == outv[a]) ++a;
        if (trace) {
            std::fprintf(stderr,
                         "R pos=%d anchor=%d maxd=%d nd=%d acc=%d draft_ms=%.1f verify_ms=%.1f | ", p, (int)anchor,
                         maxd, T - 1, a, draft_ms, verify_ms);
            for (int i = 0; i < T - 1 && i < 8; ++i) std::fprintf(stderr, "%.4f ", (double)pr[i]);
            std::fprintf(stderr, "| ");
            for (int i = 0; i < T - 1 && i < 8; ++i) std::fprintf(stderr, "%d ", (int)window[i + 1]);
            std::fprintf(stderr, "| | ");
            for (int i = 0; i < T && i < 8; ++i) std::fprintf(stderr, "%d ", (int)outv[i]);
            std::fprintf(stderr, "\n");
            std::fflush(stderr);
        }
        e.spec_record(T - 1, a, draft_ms, verify_ms);
        ++rounds;
        accepted_sum += a;
        for (int i = 0; i <= a; ++i) {
            if (!emit(outv[i])) return true;
            ++produced;
            if (produced >= max_out) return true;
        }
        e.note_window(window, a + 1, p);
        const int p_next = p + a + 1;
        if (produced >= max_out || p_next >= e.ctx()) break;
        anchor = outv[a];
        pend_n = a + 1;
        pend_pos0 = p;
        p = p_next;
    }
    return true;
}

void report_spec_stats(const Engine& e, const char* tag) {
    const char* env = std::getenv("STRATA_MUSE_SPEC_STATS");
    if (env == nullptr || env[0] == '0') return;
    const long long r = e.spec_rounds(), dr = e.spec_drafted(), ac = e.spec_accepted();
    std::fprintf(stderr, "strata-muse spec%s: rounds %lld drafts %lld accepted %lld (%.1f%%) draft %.1f ms verify %.1f ms\n",
                 tag, r, dr, ac, dr > 0 ? 100.0 * (double)ac / (double)dr : 0.0, e.spec_draft_ms(),
                 e.spec_verify_ms());
}
#endif

// ---------------------------------------------------------------------------------------------------------
// serve mode (serve/server.py protocol)
// ---------------------------------------------------------------------------------------------------------
int serve(Engine& e) {
    struct Reader {
        std::mutex m;
        std::condition_variable cv;
        std::deque<std::string> q;
        std::atomic<bool> eof{false};
        std::atomic<bool> stop{false};
        std::atomic<bool> quit{false};
        void run() {
            std::string line;
            while (std::getline(std::cin, line)) {
                while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
                if (line == "STOP") { stop.store(true); cv.notify_all(); continue; }
                if (line == "QUIT") { quit.store(true); cv.notify_all(); break; }
                {
                    std::lock_guard<std::mutex> lk(m);
                    q.push_back(line);
                }
                cv.notify_all();
            }
            eof.store(true);
            cv.notify_all();
        }
        bool next(std::string& out) {
            std::unique_lock<std::mutex> lk(m);
            cv.wait(lk, [&] { return !q.empty() || eof.load() || quit.load(); });
            if (quit.load() || q.empty()) return false;
            out = std::move(q.front());
            q.pop_front();
            return true;
        }
    } rd;
    std::thread reader([&] { rd.run(); });
    std::printf("READY %d stop\n", e.ctx());
    std::fflush(stdout);

    std::mt19937_64 rng(1234567);
    std::string line;
    while (rd.next(line)) {
        if (line == "STOP" || line == "QUIT" || line.empty()) continue;
        if (line.rfind("GEN ", 0) != 0) {
            std::printf("ERR expected: GEN <max_new> [key=value ...] <id,id,...>\n");
            std::fflush(stdout);
            continue;
        }
        const auto f = split_fields(line);
        if (f.size() < 3) {
            std::printf("ERR bad GEN line\n");
            std::fflush(stdout);
            continue;
        }
        int max_new = std::atoi(f[1].c_str());
        if (max_new < 1) {
            std::printf("ERR max_new must be at least 1\n");
            std::fflush(stdout);
            continue;
        }
        Sampling s;
        s.seed = 0;
        for (size_t i = 2; i + 1 < f.size(); ++i) {
            size_t eq = f[i].find('=');
            if (eq == std::string::npos) continue;
            const std::string k = f[i].substr(0, eq), v = f[i].substr(eq + 1);
            if (k == "temperature") s.temperature = (float)std::atof(v.c_str());
            else if (k == "top_p") s.top_p = (float)std::atof(v.c_str());
            else if (k == "top_k") s.top_k = std::atoi(v.c_str());
            else if (k == "min_p") s.min_p = (float)std::atof(v.c_str());
            else if (k == "seed") s.seed = std::strtoull(v.c_str(), nullptr, 10);
            else if (k == "penalty_repeat") s.penalty_repeat = (float)std::atof(v.c_str());
            else if (k == "penalty_freq") s.penalty_freq = (float)std::atof(v.c_str());
            else if (k == "penalty_present") s.penalty_present = (float)std::atof(v.c_str());
            else if (k == "penalty_last_n") s.penalty_last_n = std::atoi(v.c_str());
            else if (k == "ignore_eos") s.ignore_eos = std::atoi(v.c_str()) != 0;
        }
        if (s.top_p <= 0.0f || s.top_p > 1.0f) s.top_p = 1.0f;
        bool ok = false;
        std::vector<int32_t> ids = parse_ids(f.back(), ok);
        if (!ok || ids.empty()) {
            std::printf("ERR GEN had no valid ids\n");
            std::fflush(stdout);
            continue;
        }
        if ((int)ids.size() + max_new > e.ctx()) {
            std::printf("ERR prompt (%zu tokens) + max_new (%d) exceeds context (%d)\n", ids.size(), max_new, e.ctx());
            std::fflush(stdout);
            continue;
        }
        rd.stop.store(false);
        if (s.seed == 0) s.seed = 0x9e3779b97f4a7c15ULL ^ (uint64_t)Clock::now().time_since_epoch().count();
        rng.seed(s.seed);

        e.reset();
#if STRATA_MUSE_HAS_DF2
        const bool spec_req = e.draft_active() && s.temperature <= 0.0f;
#else
        const bool spec_req = false;
#endif
        const auto t0 = Clock::now();
        int pos = 0;
        const int chunk = 32;
        bool cancel = false;
        while (pos < (int)ids.size()) {
            const int n = std::min(chunk, (int)ids.size() - pos);
            const bool last = pos + n == (int)ids.size();
            try {
                e.forward(ids.data() + pos, n, pos, last);
#if STRATA_MUSE_HAS_DF2
                if (spec_req) {
                    std::string derr;
                    if (!e.prompt_context(ids.data() + pos, n, pos, last, derr))
                        throw std::runtime_error(derr);
                }
#else
                (void)spec_req;
#endif
            } catch (const std::exception& ex) {
                std::printf("ERR %s\n", ex.what());
                std::fflush(stdout);
                cancel = true;
                break;
            }
            pos += n;
            if (rd.stop.load()) { cancel = true; break; }
        }
        if (cancel) {
            if (rd.stop.load()) {
                std::printf("DONE 0 %zu %.1f 0.0 cancel 0 0 0 0 0 0 0 0.0 %zu 0\n", ids.size(), ms_since(t0), ids.size());
                std::fflush(stdout);
            }
            continue;
        }
        const double prompt_ms = ms_since(t0);
        std::printf("PP %zu %zu %.1f %.1f\n", ids.size(), ids.size(), prompt_ms,
                    prompt_ms > 0 ? 1000.0 * (double)ids.size() / prompt_ms : 0.0);
        std::fflush(stdout);

        std::vector<int32_t> history = ids;
        const int eos1 = 200001, eos2 = 200008;
        long long produced = 0;
        std::string finish = "length";
        const auto d0 = Clock::now();
        int next = sample_token(e.logits(), history, s, rng);
#if STRATA_MUSE_HAS_DF2
        if (spec_req) {
            auto emit = [&](int32_t tok) -> bool {
                std::printf("T %d\n", tok);
                std::fflush(stdout);
                ++produced;
                history.push_back(tok);
                if (!s.ignore_eos && (tok == eos1 || tok == eos2)) { finish = "stop"; return false; }
                if (produced >= max_new) { finish = "length"; return false; }
                if (rd.stop.load()) { finish = "cancel"; return false; }
                return true;
            };
            std::string derr;
            bool ok = true;
            try {
                ok = spec_decode(e, next, pos, max_new, emit, derr);
            } catch (const std::exception& ex) {
                derr = ex.what();
                ok = false;
            }
            if (!ok) {
                std::printf("ERR %s\n", derr.c_str());
                std::fflush(stdout);
                continue;
            }
        } else
#endif
        {
            for (;;) {
                std::printf("T %d\n", next);
                std::fflush(stdout);
                ++produced;
                history.push_back(next);
                if (!s.ignore_eos && (next == eos1 || next == eos2)) { finish = "stop"; break; }
                if (produced >= max_new) { finish = "length"; break; }
                if (rd.stop.load()) { finish = "cancel"; break; }
                if (pos + 1 > e.ctx()) { finish = "length"; break; }
                e.forward(&next, 1, pos, true);
                ++pos;
                next = sample_token(e.logits(), history, s, rng);
            }
        }
        const double decode_ms = ms_since(d0);
        std::printf("DONE %lld %zu %.1f %.1f %s 0 0 0 0 0 0 0 0.0 %zu 0\n", produced, ids.size(), prompt_ms,
                    decode_ms, finish.c_str(), ids.size());
        std::fflush(stdout);
#if STRATA_MUSE_HAS_DF2
        if (spec_req) report_spec_stats(e, " serve");
#endif
    }
    reader.detach();
    return 0;
}

// ---------------------------------------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------------------------------------
const char* flag_value(int argc, char** argv, const char* name) {
    for (int i = 1; i + 1 < argc; ++i)
        if (std::strcmp(argv[i], name) == 0) return argv[i + 1];
    return nullptr;
}

bool has_flag(int argc, char** argv, const char* name) {
    for (int i = 1; i < argc; ++i)
        if (std::strcmp(argv[i], name) == 0) return true;
    return false;
}

// Worker process for a cross-backend layer split (spawned by PeerRunner): loads only layers
// [layer-begin, layer-end) on this process's GPU backend and serves hidden rows / taps over the POSIX
// shared-memory region named by --shm until the parent sends the quit command.
#ifdef STRATA_MUSE_GPU
int run_stage_server_cli(int argc, char** argv) {
    const char* path = flag_value(argc, argv, "--model");
    if (!path) path = flag_value(argc, argv, "--native");
    const char* shm = flag_value(argc, argv, "--shm");
    if (!path || !shm) {
        std::fprintf(stderr, "strata-muse: --stage-server needs --model PATH --shm NAME\n");
        return 2;
    }
    int lb = 0, le = 0, ctx = 32768;
    if (const char* v = flag_value(argc, argv, "--layer-begin")) lb = std::atoi(v);
    if (const char* v = flag_value(argc, argv, "--layer-end")) le = std::atoi(v);
    for (const char* fl : {"--context", "--max-context", "--ctx", "--max-ctx"})
        if (const char* v = flag_value(argc, argv, fl)) ctx = std::max(64, std::atoi(v));
    GgufFile g(path);
    const MetaValue* arch = g.get("general.architecture");
    if (!arch || arch->s != "muse-glimmer")
        throw std::runtime_error("muse-glimmer: stage server: file architecture is not 'muse-glimmer'");
    const int n_layers = (int)meta_u64(g, "muse-glimmer.block_count");
    const int n_embd = (int)meta_u64(g, "muse-glimmer.embedding_length");
    const int n_ff = (int)meta_u64(g, "muse-glimmer.feed_forward_length");
    const int n_head = (int)meta_u64(g, "muse-glimmer.attention.head_count");
    const int n_head_kv = (int)meta_u64(g, "muse-glimmer.attention.head_count_kv");
    const int head_dim = (int)meta_u64(g, "muse-glimmer.attention.key_length");
    const float rope_base = meta_f32(g, "muse-glimmer.rope.freq_base", 500000.0f);
    const float rms_eps = meta_f32(g, "muse-glimmer.attention.layer_norm_rms_epsilon", 1e-5f);
    const float softcap = meta_f32(g, "muse-glimmer.final_logit_softcapping", 0.0f, false);
    const float logit_scale = meta_f32(g, "muse-glimmer.logit_scale", 1.0f, false);
    const int swa = (int)meta_u64(g, "muse-glimmer.attention.sliding_window");
    if (lb < 0 || le <= lb || le > n_layers)
        throw std::runtime_error("muse-glimmer: stage server layer range out of bounds");
    const MetaValue* p = g.get("muse-glimmer.attention.sliding_window_pattern");
    if (!p) throw std::runtime_error("muse-glimmer: missing sliding_window_pattern");
    std::vector<bool> pattern;
    for (const auto& it : p->items) pattern.push_back(it.u != 0);
    if ((int)pattern.size() != n_layers)
        throw std::runtime_error("muse-glimmer: sliding_window_pattern length does not match block_count");

    struct StageLayerHold {
        std::vector<float> attn_norm, ffn_norm, post_attention_norm, post_ffw_norm, q_norm, k_norm;
        Mat wq, wk, wv, wgate, wo, ffn_gate, ffn_up, ffn_down;
    };
    std::vector<StageLayerHold> hold((size_t)n_layers);
    std::vector<LayerView> lv((size_t)n_layers);
    auto view_mat = [](const Mat& m) {
        MatView v;
        v.data = m.data;
        v.type = m.type;
        v.k = m.k;
        v.n = m.n;
        v.row_bytes = m.row_bytes;
        return v;
    };
    for (int l = lb; l < le; ++l) {
        StageLayerHold& H = hold[(size_t)l];
        const std::string pre = "blk." + std::to_string(l) + ".";
        H.attn_norm = load_vec(g, pre + "attn_norm.weight", n_embd);
        H.ffn_norm = load_vec(g, pre + "ffn_norm.weight", n_embd);
        H.post_attention_norm = load_vec(g, pre + "post_attention_norm.weight", n_embd);
        H.post_ffw_norm = load_vec(g, pre + "post_ffw_norm.weight", n_embd);
        H.q_norm = load_vec(g, pre + "attn_q_norm.weight", head_dim);
        H.k_norm = load_vec(g, pre + "attn_k_norm.weight", head_dim);
        H.wq = load_mat(g, pre + "attn_q.weight", n_embd, (int64_t)n_head * head_dim);
        H.wk = load_mat(g, pre + "attn_k.weight", n_embd, (int64_t)n_head_kv * head_dim);
        H.wv = load_mat(g, pre + "attn_v.weight", n_embd, (int64_t)n_head_kv * head_dim);
        H.wgate = load_mat(g, pre + "attn_gate.weight", n_embd, (int64_t)n_head * head_dim);
        H.wo = load_mat(g, pre + "attn_output.weight", (int64_t)n_head * head_dim, n_embd);
        H.ffn_gate = load_mat(g, pre + "ffn_gate.weight", n_embd, n_ff);
        H.ffn_up = load_mat(g, pre + "ffn_up.weight", n_embd, n_ff);
        H.ffn_down = load_mat(g, pre + "ffn_down.weight", n_ff, n_embd);
        LayerView& V = lv[(size_t)l];
        V.attn_norm = H.attn_norm.data();
        V.ffn_norm = H.ffn_norm.data();
        V.post_attention_norm = H.post_attention_norm.data();
        V.post_ffw_norm = H.post_ffw_norm.data();
        V.q_norm = H.q_norm.data();
        V.k_norm = H.k_norm.data();
        V.wq = view_mat(H.wq);
        V.wk = view_mat(H.wk);
        V.wv = view_mat(H.wv);
        V.wgate = view_mat(H.wgate);
        V.wo = view_mat(H.wo);
        V.ffn_gate = view_mat(H.ffn_gate);
        V.ffn_up = view_mat(H.ffn_up);
        V.ffn_down = view_mat(H.ffn_down);
        V.sliding = pattern[(size_t)l];
    }
    ModelView mv;
    mv.n_layers = n_layers;
    mv.n_embd = n_embd;
    mv.n_ff = n_ff;
    mv.n_head = n_head;
    mv.n_head_kv = n_head_kv;
    mv.head_dim = head_dim;
    mv.ctx = ctx;
    mv.swa = swa;
    mv.rope_base = rope_base;
    mv.rms_eps = rms_eps;
    mv.softcap = softcap;
    mv.logit_scale = logit_scale;
    const TensorInfo* emb = g.find("token_embd.weight");
    mv.n_vocab = (emb && emb->shape.size() == 2) ? (int64_t)emb->shape[1] : 0;
    mv.layers = lv.data();
    return GpuRunner::run_stage_server(mv, lb, le, ctx, shm);
}
#else
int run_stage_server_cli(int argc, char** argv) {
    (void)argc; (void)argv;
    std::fprintf(stderr, "strata-muse: --stage-server needs a GPU build\n");
    return 2;
}
#endif

int run_cli(int argc, char** argv) {
    if (has_flag(argc, argv, "--stage-server")) return run_stage_server_cli(argc, argv);
    const char* path = flag_value(argc, argv, "--native");
    if (!path) path = flag_value(argc, argv, "--model");
    if (!path) {
        std::fprintf(stderr, "strata-muse: --model / --native PATH is required\n");
        return 2;
    }
    int ctx = 4096;
    for (const char* fl : {"--context", "--max-context", "--ctx", "--max-ctx"})
        if (const char* v = flag_value(argc, argv, fl)) ctx = std::max(64, std::atoi(v));
    if (const char* v = flag_value(argc, argv, "--threads")) {
        (void)v;
#if defined(_OPENMP)
        omp_set_num_threads(std::max(1, std::atoi(v)));
#endif
    }

    bool use_gpu = true;
    if (has_flag(argc, argv, "--cpu") || has_flag(argc, argv, "--no-gpu") || has_flag(argc, argv, "--no-hip"))
        use_gpu = false;
#ifdef STRATA_MUSE_GPU
    if (!use_gpu && (flag_value(argc, argv, "--layer-split") || flag_value(argc, argv, "--split-device"))) {
        std::fprintf(stderr, "strata-muse: --layer-split / --split-device need the GPU backend\n");
        return 2;
    }
#endif
    if (const char* v = flag_value(argc, argv, "--device")) {
        const std::string d(v);
        if (d == "cpu") use_gpu = false;
        else if (d == "gpu" || d == "cuda" || d == "hip" || d == "rocm" || d == "auto") use_gpu = true;
        else {
            std::fprintf(stderr, "strata-muse: unknown --device '%s' (use auto, gpu or cpu)\n", v);
            return 2;
        }
    }
    if (const char* v = flag_value(argc, argv, "--gpu")) use_gpu = std::atoi(v) != 0;

    std::string draft_pack;
    if (const char* v = flag_value(argc, argv, "--draft-model")) draft_pack = v;
    if (const char* v = flag_value(argc, argv, "--draft")) {
        const std::string d(v);
        if (d == "dflash2" || d == "df2") {
            // enabled; --draft-model supplies the pack
        } else if (d == "none" || d == "off" || d == "0") {
            draft_pack.clear();
        } else {
            std::fprintf(stderr, "strata-muse: --draft takes dflash2 or none\n");
            return 2;
        }
    }
    int draft_max = 0;
    if (const char* v = flag_value(argc, argv, "--draft-max")) draft_max = std::atoi(v);
    float draft_conf = -1.0f;
    if (const char* v = flag_value(argc, argv, "--draft-conf")) draft_conf = (float)std::atof(v);

    // Layer split across devices (Qwen4's mechanism): each K is the FIRST layer of the next stage.
    // --split-device names one device per stage, stage 0 included; with no list every later stage takes its
    // own card and a single K runs both stages on CUDA0, which doubles as the bit-exact split check.
    // --stage-peer PATH runs the suffix layers in a peer process built for the other GPU backend (mixed
    // CUDA+HIP): local embed + layers [0, K) + head + drafter, peer layers [K, n_layers) over shared memory.
    std::vector<int> split_at, split_devs;
    std::string peer_bin;
    if (const char* v = flag_value(argc, argv, "--stage-peer")) peer_bin = v;
#ifdef STRATA_MUSE_GPU
    const int gpu_dev_count = GpuRunner::device_count();
#else
    const int gpu_dev_count = 0;
#endif
    if (const char* v = flag_value(argc, argv, "--layer-split")) {
        std::stringstream ss(v);
        std::string item;
        while (std::getline(ss, item, ',')) {
            if (item.empty()) continue;
            split_at.push_back(std::atoi(item.c_str()));
        }
    }
    if (const char* v = flag_value(argc, argv, "--split-device")) {
        std::stringstream ss(v);
        std::string item;
        while (std::getline(ss, item, ',')) {
            if (item.empty()) continue;
            split_devs.push_back(std::atoi(item.c_str()));
        }
    }
    if (!split_at.empty() && split_devs.empty() && peer_bin.empty()) {
        // No device list: a single K keeps both stages on CUDA0 (the bit-exact split check); more Ks take
        // one card per later stage, stage 0 on CUDA0.
        split_devs.push_back(0);
        if (split_at.size() == 1)
            split_devs.push_back(0);
        else
            for (int d = 1; d < gpu_dev_count && split_devs.size() < split_at.size() + 1; ++d)
                split_devs.push_back(d);
    }
    if (!peer_bin.empty()) {
        bool ok = split_at.size() == 1 && split_at[0] >= 1 && split_devs.empty();
#ifdef STRATA_MUSE_GPU
        if (!use_gpu) {
            std::fprintf(stderr, "strata-muse: --stage-peer needs the GPU backend\n");
            return 2;
        }
#else
        ok = false;
#endif
        if (!ok) {
            std::fprintf(stderr,
                         "strata-muse: --stage-peer BIN needs exactly one --layer-split K (local layers "
                         "0..K-1, peer process layers K..n_layers-1) and no --split-device\n");
            return 2;
        }
    } else {
        bool ok = true;
        if (!split_at.empty()) {
            ok = split_devs.size() == split_at.size() + 1;
            for (size_t i = 0; ok && i < split_at.size(); ++i)
                ok = split_at[i] >= 2 && (i == 0 || split_at[i] > split_at[i - 1]);
            for (size_t i = 0; ok && i < split_devs.size(); ++i) ok = split_devs[i] >= 0;
        } else {
            ok = split_devs.empty();
        }
        if (!ok) {
            const char* ls = flag_value(argc, argv, "--layer-split");
            const char* ds = flag_value(argc, argv, "--split-device");
            std::fprintf(stderr,
                         "strata-muse: --layer-split K[,K2..] needs one device per stage in --split-device (or "
                         "none: one K runs both stages on CUDA0). K is the FIRST layer of each later stage, "
                         "rising from 2 (got \"%s\" / \"%s\")\n",
                         ls ? ls : "", ds ? ds : "");
            return 2;
        }
    }

    Engine e(path, ctx, use_gpu, split_at, split_devs, peer_bin);
    if (!draft_pack.empty()) {
#if STRATA_MUSE_HAS_DF2
        if (!use_gpu) {
            std::fprintf(stderr, "strata-muse: --draft-model needs the GPU backend\n");
            return 2;
        }
        std::string derr;
        const auto td0 = Clock::now();
        if (!e.enable_draft(draft_pack, draft_max, derr)) {
            std::fprintf(stderr, "strata-muse: cannot load draft pack %s: %s\n", draft_pack.c_str(), derr.c_str());
            return 2;
        }
        if (draft_conf >= 0.0f) e.set_draft_conf(std::clamp((double)draft_conf, 0.0, 1.0));
        std::fprintf(stderr, "strata-muse: dflash2 draft loaded in %.1f ms (max drafts %d, conf %.2f)\n", ms_since(td0),
                     e.draft_max(), e.draft_conf());
#else
        std::fprintf(stderr, "strata-muse: --draft-model is not available in this build\n");
        return 2;
#endif
    }
    if (has_flag(argc, argv, "--serve")) return serve(e);

    const char* tok_arg = flag_value(argc, argv, "--tokens");
    if (!tok_arg) {
        std::fprintf(stderr,
                     "strata-muse: Muse-Glimmer 1.5 is loaded (device %s, ctx %d, %d layers, dense, vocab %lld)\n",
                     e.device().c_str(), e.ctx(), e.n_layers(), (long long)e.n_vocab());
        std::fprintf(stderr, "usage: strata-muse --model FILE [--serve | --tokens IDS [--n N] ...] [--device auto|gpu|cpu]\n"
                             "                   [--draft dflash2 --draft-model PACK [--draft-max N] [--draft-conf P]]\n"
                             "                   [--layer-split K[,K2..] [--split-device D0,D1,..]]\n"
                             "                   [--stage-peer STRATA_MUSE_BIN --layer-split K]  (cross-backend layers K..)\n");
        return 0;
    }
    bool ok = false;
    std::vector<int32_t> ids = parse_ids(tok_arg, ok);
    if (!ok || ids.empty()) {
        std::fprintf(stderr, "strata-muse: --tokens needs comma-separated ids\n");
        return 2;
    }
    int n = 16;
    if (const char* v = flag_value(argc, argv, "--n")) n = std::atoi(v);
    if (const char* v = flag_value(argc, argv, "--max-new")) n = std::atoi(v);
    Sampling s;
    if (const char* v = flag_value(argc, argv, "--temperature")) s.temperature = (float)std::atof(v);
    if (const char* v = flag_value(argc, argv, "--top-p")) s.top_p = (float)std::atof(v);
    if (const char* v = flag_value(argc, argv, "--top-k")) s.top_k = std::atoi(v);
    if (const char* v = flag_value(argc, argv, "--min-p")) s.min_p = (float)std::atof(v);
    if (const char* v = flag_value(argc, argv, "--seed")) s.seed = std::strtoull(v, nullptr, 10);
    if (has_flag(argc, argv, "--ignore-eos")) s.ignore_eos = true;
    if ((int)ids.size() + n > e.ctx()) {
        std::fprintf(stderr, "strata-muse: prompt + n exceeds context (%d)\n", e.ctx());
        return 2;
    }
    std::mt19937_64 rng(s.seed ? s.seed : 1234567);
    e.reset();
#if STRATA_MUSE_HAS_DF2
    const bool spec_req = e.draft_active() && s.temperature <= 0.0f;
#else
    const bool spec_req = false;
#endif
    const auto t0 = Clock::now();
    const int chunk = 32;
    int pos = 0;
    while (pos < (int)ids.size()) {
        const int m = std::min(chunk, (int)ids.size() - pos);
        const bool last = pos + m == (int)ids.size();
        e.forward(ids.data() + pos, m, pos, last);
#if STRATA_MUSE_HAS_DF2
        if (spec_req) {
            std::string derr;
            if (!e.prompt_context(ids.data() + pos, m, pos, last, derr)) {
                std::fprintf(stderr, "strata-muse: draft context: %s\n", derr.c_str());
                return 2;
            }
        }
#else
        (void)spec_req;
#endif
        pos += m;
    }
    const double prompt_ms = ms_since(t0);
    if (const char* lf = flag_value(argc, argv, "--dump-logits")) {
        std::ofstream out(lf, std::ios::binary);
        out.write(reinterpret_cast<const char*>(e.logits().data()), (std::streamsize)(e.logits().size() * 4));
        if (!out) {
            std::fprintf(stderr, "strata-muse: cannot write %s\n", lf);
            return 2;
        }
    }
    std::fprintf(stderr, "strata-muse: prompt %zu tokens in %.1f ms (%.1f tok/s)\n", ids.size(), prompt_ms,
                 prompt_ms > 0 ? 1000.0 * (double)ids.size() / prompt_ms : 0.0);
    std::vector<int32_t> history = ids;
    const auto d0 = Clock::now();
    long long produced = 0;
    int next = sample_token(e.logits(), history, s, rng);
    std::vector<int32_t> out_ids;
#if STRATA_MUSE_HAS_DF2
    if (spec_req) {
        auto emit = [&](int32_t tok) -> bool {
            std::printf("T %d\n", tok);
            out_ids.push_back(tok);
            ++produced;
            history.push_back(tok);
            if (!s.ignore_eos && (tok == 200001 || tok == 200008)) return false;
            if (produced >= n) return false;
            return true;
        };
        std::string derr;
        if (!spec_decode(e, next, pos, n, emit, derr)) {
            std::fprintf(stderr, "strata-muse: draft decode: %s\n", derr.c_str());
            return 2;
        }
    } else
#endif
    {
        for (;;) {
            std::printf("T %d\n", next);
            out_ids.push_back(next);
            ++produced;
            history.push_back(next);
            if (!s.ignore_eos && (next == 200001 || next == 200008)) break;
            if (produced >= n) break;
            if (pos + 1 > e.ctx()) break;
            e.forward(&next, 1, pos, true);
            ++pos;
            next = sample_token(e.logits(), history, s, rng);
        }
    }
    const double decode_ms = ms_since(d0);
    std::printf("DONE %lld %zu %.1f %.1f %s 0 0 0 0 0 0 0 0.0 %zu 0\n", produced, ids.size(), prompt_ms, decode_ms,
                produced >= n ? "length" : "stop", ids.size());
    std::fflush(stdout);
#if STRATA_MUSE_HAS_DF2
    if (spec_req) report_spec_stats(e, "");
#endif
    return 0;
}

}  // namespace

int run(int argc, char** argv) {
    try {
        return run_cli(argc, argv);
    } catch (const std::exception& ex) {
        if (has_flag(argc, argv, "--serve")) {
            std::printf("ERR %s\n", ex.what());
            std::fflush(stdout);
        }
        std::fprintf(stderr, "strata-muse: %s\n", ex.what());
        return 2;
    }
}

}  // namespace strata::muse_glimmer
