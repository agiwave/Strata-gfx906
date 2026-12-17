// include/strata/core/peer_helper_ipc.hpp - local shared-memory protocol between the CUDA engine
// (hot device) and a HIP/HIP peer helper process (cold experts and PLE table).
//
// No sockets or network: both processes map the same POSIX shared-memory region and exchange
// requests/results through fixed buffers and atomic sequence counters.  The helper owns the HIP
// context, the cold expert blobs in MI50 VRAM and the PLE table in MI50 VRAM; the CUDA process owns
// the hot expert cache, the dense weights and the GPU 0 compute path.
#pragma once

#include <atomic>
#include <cstdint>

namespace strata::core::peer {

inline constexpr uint32_t kMagic = 0x39303647u;   // "G609"
inline constexpr int kMaxLayers = 64;
inline constexpr int kMaxExperts = 512;
inline constexpr int kMaxTok = 32;
inline constexpr int kMaxK = 10;
inline constexpr int kMaxEntries = kMaxTok * kMaxK;
inline constexpr int kMaxH = 4096;
inline constexpr int kPleHeads = 16;
inline constexpr int kPleHeadDim = 256;   // holds q4_lite's 128 and the larger canonical model's 160/256
inline constexpr int kPleRowBytes = 160;  // largest supported PLE row (the IQ4_NL q4_lite row is 72)
inline constexpr int kMaxError = 256;

enum Command : int32_t {
    kCmdOpen = 1,
    kCmdExperts = 2,
    kCmdPleF32 = 3,
    kCmdPleRaw = 4,
    kCmdQuit = 5,
};

struct Shm {
    uint32_t magic;
    std::atomic<uint32_t> cmd_seq;
    std::atomic<uint32_t> done_seq;
    std::atomic<int32_t> cmd;
    std::atomic<int32_t> status;   // 0 ok, negative error (text in error[])
    std::atomic<int32_t> ready;    // helper finished loading
    std::atomic<int32_t> stop;
    char error[kMaxError];
    uint64_t last_us_host, last_us_h2d, last_us_submit, last_us_gpu, last_us_kernel, last_us_d2h;

    // OPEN
    int32_t layers, experts, n_embd, n_ff, k, ple_table_rows, ple_head_dim, ple_row_bytes;
    int32_t ple_format;   // 1 = IQ4_NL
    uint8_t claimed[(size_t) kMaxLayers * kMaxExperts];

    // EXPERT request / result
    int32_t layer, n_tok, ple_n_tokens;
    int32_t x_q8_ready;   // 1: x_q8 holds the q8_1 rows of x (the helper skips its quantizer)
    uint8_t allowed[kMaxEntries];
    int32_t ids[kMaxEntries];
    float x[(size_t) kMaxTok * kMaxH];
    uint8_t x_q8[(size_t) kMaxTok * (kMaxH / 32) * 36];
    uint8_t owned[kMaxEntries];
    float out[(size_t) kMaxEntries * kMaxH];

    // PLE request / result
    uint32_t ple_rows[kMaxTok * kPleHeads];
    float ple_out[(size_t) kMaxTok * kPleHeads * kPleHeadDim];
    uint8_t ple_raw[(size_t) kMaxTok * kPleHeads * kPleRowBytes];
};

} // namespace strata::core::peer
