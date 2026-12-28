// QSA prompt attention entry points (strata::kernels).
//
// The legacy CUDA tensor-core (m16n8) and RDNA WMMA prompt-attention kernels that used to live here were device
// specializations and are removed; every one of their launchers called unsupported_kernel (nullptr) and their host
// gates already rejected every call (qsa_prompt_attn_batch returned false for n_q > 0, matrix_cores_* returned false).
// Keeping the exact contract below routes prompt QSA attention through the caller's generic QSA decode/batch kernel.

#include "strata/kernels/qsa_prompt_attn.hpp"

namespace strata::kernels {

bool qsa_prompt_attn_batch(const float*, const QsaAttnPools&, const int32_t*, const int32_t*,
                           int64_t, const QsaShapes&, float*, int64_t n_q, void*) {
    return n_q <= 0;
}

bool qsa_prompt_attn_batch_gated(const float*, const QsaAttnPools&, const int32_t*, const int32_t*,
                                 int64_t, const QsaShapes&, const float*, uint16_t*, int64_t, int64_t,
                                 void*, bool*) {
    return false;
}

bool qsa_hip_wmma_active() { return false; }

bool qsa_decode_attn_split(const float*, const QsaAttnPools&, const int32_t*, const int32_t*,
                           int64_t, const QsaShapes&, float*, uint64_t, float*, int64_t, void*) {
    return false;
}

bool qsa_decode_attn_split_gated_q8(const float*, const QsaAttnPools&, const int32_t*, const int32_t*,
                                    int64_t, const QsaShapes&, float*, uint64_t, const float*, void*, int64_t, void*) {
    return false;
}

void qsa_prompt_attn_set_imma(int on) {
    static int imma_override = -1;
    imma_override = on < 0 ? -1 : (on ? 1 : 0);
    (void) imma_override;
}

bool qsa_prompt_attn_matrix_cores_requested() { return false; }
bool qsa_prompt_attn_matrix_cores_gfx12() { return false; }

}  // namespace strata::kernels
