// include/strata/core/peer_helper.hpp - client side of the local hot-device + peer HIP device policy (cold experts and PLE table).
#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace strata::core::peer {

/// True when the helper binary has been configured (STRATA_HIP_HELPER_BIN).
bool enabled();

/// Spawns (if needed) and opens the helper process through POSIX shared memory, loads the claimed
/// cold expert blobs and the PLE table into the helper's VRAM, and installs the PLE table hooks.
bool open(int layers, int experts, int n_embd, int n_ff, int k,
          const std::vector<std::pair<int32_t, int32_t>>& pairs, std::string& err);
void close();
bool active();

/// Runs one layer's owned expert entries on the helper's HIP device.  `out_rows` receives
/// n_tok*k rows of n_embd floats for the entries whose `owned` flag is set.
bool run_experts(int layer, int n_tok, int k, int n_embd, const float* x, const int32_t* ids,
                 const uint8_t* allowed, uint8_t* owned, float* out_rows, std::string& err);

/// Asynchronous pipeline: submit_experts() stages the activation and publishes the request
/// without waiting for the helper; wait_experts() waits for its completion and copies the
/// owned rows into the buffers passed to submit_experts().  This lets the host overlap the
/// helper's H2D/kernel/D2H round trip with the hot device's experts and the CPU pool's work.
/// With STRATA_HIP_ASYNC=0 submit_experts() waits immediately (the old synchronous behavior).
bool submit_experts(int layer, int n_tok, int k, int n_embd, const float* x, const int32_t* ids,
                     const uint8_t* allowed, uint8_t* owned, float* out_rows, std::string& err);
bool wait_experts(std::string& err);

/// PLE table hooks (IQ4_NL row 72 bytes, q4_lite geometry).
bool ple_gather(const uint32_t* rows, size_t n_tokens, float* out, uint64_t table_rows, std::string& err);
bool ple_gather_raw(const uint32_t* rows, size_t n_tokens, uint8_t* out, uint64_t table_rows);

} // namespace strata::core::peer
