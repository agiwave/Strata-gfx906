// strata/muse_glimmer/stage_ipc.hpp - shared-memory protocol for a cross-backend Muse stage peer.
//
// One Muse process runs the prefix layers [0, K) with the embedding and output head (and the DFlash2
// drafter); a second Muse process, built for the other GPU backend, runs the suffix layers [K, n_layers)
// on its own device.  The two processes exchange the hidden rows and captured taps through one POSIX
// shared-memory region and atomic sequence counters, the same process-level pattern the Qwen4 mixed
// CUDA+HIP path uses (a single process cannot link both GPU runtimes; two processes can).
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace strata::muse_glimmer {
namespace stage_ipc {

inline constexpr uint32_t kMagic = 0x4553554Du;   // "MUSE"
inline constexpr uint32_t kVersion = 1u;
inline constexpr int kMaxBatch = 32;
inline constexpr int kMaxTaps = 8;
inline constexpr int kMaxError = 512;
inline constexpr int kMaxDevName = 128;

enum Command : int32_t {
    kCmdNone = 0,
    kCmdLayers = 1,
    kCmdSetTaps = 2,
    kCmdReset = 3,
    kCmdQuit = 4,
};

struct Header {
    uint32_t magic;
    uint32_t version;
    std::atomic<uint32_t> cmd_seq;
    std::atomic<uint32_t> done_seq;
    std::atomic<int32_t> cmd;
    std::atomic<int32_t> status;   // 0 ok, negative error (text in error[])
    std::atomic<int32_t> ready;    // 0 loading, 1 ready, -1 load failed
    int32_t n_layers, n_embd, n_ff, n_head, n_head_kv, head_dim, context;
    int32_t layer_begin, layer_end;
    int32_t n_taps;
    int32_t tap_layers[kMaxTaps];
    int32_t req_nt, req_pos, req_sdot;
    char error[kMaxError];
    char dev_name[kMaxDevName];
};

inline size_t align64(size_t x) { return (x + 63u) & ~(size_t)63u; }
inline size_t hidden_offset() { return align64(sizeof(Header)); }
inline size_t hidden_bytes(int n_embd) { return align64((size_t)kMaxBatch * (size_t)n_embd * sizeof(float)); }
inline size_t taps_offset(int n_embd) { return hidden_offset() + hidden_bytes(n_embd); }
inline size_t taps_bytes(int n_embd) {
    return align64((size_t)kMaxBatch * (size_t)kMaxTaps * (size_t)n_embd * sizeof(float));
}
inline size_t shm_bytes(int n_embd) { return taps_offset(n_embd) + taps_bytes(n_embd); }

inline float* hidden_ptr(Header* h) {
    return reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(h) + hidden_offset());
}
inline float* taps_ptr(Header* h, int n_embd) {
    return reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(h) + taps_offset(n_embd));
}

}  // namespace stage_ipc
}  // namespace strata::muse_glimmer
