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
    /// `split_at` holds the first layer of every stage after the first (strictly rising, in
    /// (0, n_layers)); empty keeps one stage on device 0.  `split_devs` gives one device per stage
    /// (stage 0 included); empty puts stage 0 on device 0 and each later stage on devices 1, 2, ...
    /// When `peer_bin` is not empty, `split_at` holds one K and the suffix [K, n_layers) runs in a
    /// peer process (`peer_bin --stage-server ...`, built for the other GPU backend) through
    /// shared memory: the local process keeps embed + layers [0, K) + head + drafter.  `peer_model`
    /// is the model path handed to that process.
    static std::unique_ptr<GpuRunner> create(const ModelView& view, std::string* err,
                                             const std::vector<int>& split_at = {},
                                             const std::vector<int>& split_devs = {},
                                             const std::string& peer_bin = {},
                                             const std::string& peer_model = {});
    /// A bare layer range on one device without embedding or head (the stage peer's worker).
    static std::unique_ptr<GpuRunner> create_stage(const ModelView& view, std::string* err,
                                                   int layer_begin, int layer_end, int device = 0);
    /// Runs the stage-server loop for layers [layer_begin, layer_end) over shared memory `shm_name`.
    static int run_stage_server(const ModelView& view, int layer_begin, int layer_end, int context,
                                const std::string& shm_name);
    /// Number of visible GPU devices of this build's backend.
    static int device_count();

    virtual ~GpuRunner() = default;
    virtual void reset() = 0;
    virtual void forward(const int32_t* tokens, int nt, int pos, bool want_logits) = 0;
    /// Runs the forward pass like forward(), then the output head for every row and writes each row's
    /// argmax token id to `out_tokens[0..nt)`.  When `want_logits` is true, logits() gets the last row.
    virtual void verify(const int32_t* tokens, int nt, int pos, int32_t* out_tokens, bool want_logits) = 0;
    /// Fixed device buffer [max_rows][n_taps * n_embd] filled at the layer outputs named by `layers`
    /// (the order of `layers` is the tap order).  Call once before any forward; null/0 disables taps.
    virtual bool set_taps(const int* layers, int n, std::string* err) {
        (void)layers; (void)n;
        if (err) *err = "muse-gpu: taps unsupported";
        return false;
    }
    virtual const float* taps_device() const { return nullptr; }
    /// Copies one row of the fixed taps buffer to another row (device to device).
    virtual void copy_taps_row(int dst_row, int src_row) { (void)dst_row; (void)src_row; }
    /// Device copy of the output-head weights and their GGUF type (for the DFlash drafter).
    virtual const void* output_weights_device() const = 0;
    virtual int output_weight_type() const = 0;
    /// Embedding lookup from a device token-id array on `stream` (a cudaStream_t / hipStream_t).
    virtual void embed_dev(const int32_t* tokens_dev, int n, float* out, void* stream) = 0;
    /// Waits for the runner's work stream to finish.
    virtual void sync() = 0;
    /// Device the DFlash drafter runs on (last stage on a split) and the head/embedding it reads there.
    virtual int draft_device() const { return 0; }
    virtual bool prepare_draft(std::string* err) { (void)err; return true; }
    virtual const std::vector<float>& logits() const = 0;
    virtual const std::string& device_name() const = 0;
};

}  // namespace strata::muse_glimmer
