// src/blocks/ple/block.cpp - 见 include/strata/blocks/ple/block.hpp。
#include "strata/blocks/ple/block.hpp"

#include "strata/core/layer.hpp"
#include "strata/kernels/gr.hpp"
#include "strata/kernels/native_ple_postops.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/platform/runtime.hpp"
#include "strata/prefill/kernels.hpp"

#include <algorithm>
#include <exception>

namespace strata::blocks {

bool ple_decode_token(const PleDecodeArgs& args, bool& pending_ffn, std::string& err) {
    const strata::core::PleRun* ple = args.ple;
    if (ple == nullptr || !ple->ready() || !args.has_hook) return true;
    const core::ModelGeometry& g = args.geometry;
    const core::BlockBuffers& bb = args.buffers;
    void* stream = args.stream;
    if (pending_ffn) {
        const strata::kernels::GrShapes gs0{g.n_embd, g.hc, g.hc_lr};
        strata::kernels::gr_write(bb.R, bb.block_out, bb.inject2, gs0, bb.R, stream);
        pending_ffn = false;
    }
    strata::kernels::PleOut po;
    // 只导出递推需要的 normalized 视图，避免与块内部 workspace 的旧诊断视图别名重叠。
    po.normalized = (float*) ((uint8_t*) ple->scratch + strata::kernels::ple_block_scratch_bytes());
    po.result = bb.R;
    try {
        strata::kernels::ple_block(ple->emb_dev, bb.R, ple->hist, ple->w, po, ple->scratch, stream);
    } catch (const std::exception& error) {
        err = std::string("block_layer_pre PLE: ") + error.what();
        return false;
    }
    strata::kernels::ple_history_advance(ple->hist, po.normalized, stream);
    if (strata::rt::peek_error() != strata::rt::Ok) {
        err = "block_layer_pre: the PLE history shift failed";
        return false;
    }
    return true;
}

bool ple_prefill_batch(strata::prefill::Gemm& gemm, uint8_t* region, const strata::kernels::PleWeights& pw,
                       const float* emb_base, float* r_base, float* hist, int64_t rows, int64_t step, bool low_part,
                       int64_t n_embd, int64_t r_stride, void* stream, std::string& err, const char* where) {
    constexpr int64_t HD = strata::kernels::NG_HC_DIM;
    for (int64_t s0 = 0; s0 < rows; s0 += step) {
        const int64_t nb = std::min(step, rows - s0);
        uint8_t* q = region;
        auto carve_f = [&](size_t n) {
            float* p = (float*) q;
            q += (n * 4 + 255) & ~(size_t) 255;
            return p;
        };
        float* key = carve_f((size_t) nb * HD);
        float* qn = carve_f((size_t) nb * HD);
        float* gated = carve_f((size_t) nb * HD);
        float* val = carve_f((size_t) nb * n_embd);
        float* gate = carve_f((size_t) nb * 4);
        uint16_t* e16 = (uint16_t*) carve_f((size_t) nb * n_embd / 2);
        uint16_t* e16_lo = low_part ? (uint16_t*) carve_f((size_t) nb * n_embd / 2) : nullptr;
        const float* emb = emb_base + s0 * n_embd;
        if (pw.key_bf16 != nullptr) {
            strata::prefill::to_bf16(emb, e16, nb * n_embd, stream, e16_lo);
            gemm.bf16(e16, pw.key_bf16, key, nb, HD, n_embd);
            if (e16_lo) gemm.bf16(e16_lo, pw.key_bf16, key, nb, HD, n_embd, 0, 1.0f);
        } else {
            strata::prefill::to_f16(emb, e16, nb * n_embd, stream);
            gemm.native(e16, pw.key_native_type, pw.key_native_data, key, nb, HD, n_embd);
            strata::prefill::to_bf16(emb, e16, nb * n_embd, stream, e16_lo);
        }
        gemm.bf16(e16, pw.value_bf16, val, nb, n_embd, n_embd);
        if (e16_lo) gemm.bf16(e16_lo, pw.value_bf16, val, nb, n_embd, n_embd, 0, 1.0f);
        try {
            strata::kernels::native_ple_postops_batch(key, r_base + s0 * r_stride, val, hist, pw, qn, gated, gate,
                                                      (int) nb, stream);
        } catch (const std::exception& e) {
            err = std::string(where) + ": " + e.what();
            return false;
        }
    }
    return true;
}

}  // namespace strata::blocks
