// strata/muse_glimmer/gpu_backend.hpp - the GPU backend of the Muse-Glimmer 1.5 engine.
//
// The CPU engine builds a ModelView (plain pointers into the GGUF mmap and the F32 norm vectors) and asks
// GpuRunner::create() for a device runner.  The runner copies the weights to VRAM once and runs the whole
// forward pass with its own GPU kernels (muse_gpu.cu) (Q4_K/Q6_K/Q8_0/F32 row matmul, RMSNorm, RoPE,
// sliding-window attention, SwiGLU, softcap).  The same .cu source compiles as CUDA for NVIDIA cards and as
// HIP for AMD cards through the standard GPU engine build.  No llama.cpp or rocBLAS dependency.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strata::muse_glimmer {

struct MatView {
    const uint8_t* data = nullptr;
    uint32_t type = 0;
    int64_t k = 0;   // input width (row length)
    int64_t n = 0;   // output rows
    size_t row_bytes = 0;
};

struct LayerView {
    const float* attn_norm = nullptr;
    const float* ffn_norm = nullptr;
    const float* post_attention_norm = nullptr;
    const float* post_ffw_norm = nullptr;
    const float* q_norm = nullptr;
    const float* k_norm = nullptr;
    MatView wq, wk, wv, wgate, wo;
    MatView ffn_gate, ffn_up, ffn_down;
    bool sliding = true;
};

struct ModelView {
    int n_layers = 0, n_embd = 0, n_ff = 0, n_head = 0, n_head_kv = 0, head_dim = 0;
    int ctx = 0, swa = 2048;
    float rope_base = 500000.0f, rms_eps = 1e-5f, softcap = 0.0f, logit_scale = 1.0f;
    int64_t n_vocab = 0;
    MatView token_embd, output;
    const float* output_norm = nullptr;
    const LayerView* layers = nullptr;
};

class GpuRunner {
public:
    /// True when this binary was compiled with a GPU backend.
    static bool compiled();
    /// True when a GPU device is present and a trivial kernel runs on it.  `why` gets a reason on failure.
    static bool available(std::string* why);
    /// Creates the device runner and uploads the weights.  Returns null and sets `err` on any failure.
    static std::unique_ptr<GpuRunner> create(const ModelView& view, std::string* err);

    virtual ~GpuRunner() = default;
    virtual void reset() = 0;
    virtual void forward(const int32_t* tokens, int nt, int pos, bool want_logits) = 0;
    virtual const std::vector<float>& logits() const = 0;
    virtual const std::string& device_name() const = 0;
};

}  // namespace strata::muse_glimmer
