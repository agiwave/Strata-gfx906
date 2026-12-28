#include "block.hpp"

#include "../gemm/projection.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/platform/runtime.hpp"
#include "strata/prefill/kernels.hpp"

#include <cstdint>
#include <string>

namespace strata::feed_forward_module {
using namespace strata::gemm;

namespace {
// 缺失权重时的诊断名（模块不持有 LayerView，无法拼出 blk.<layer>. 前缀全名）。
constexpr const char* kNameGate = "ffn_gate.weight";
constexpr const char* kNameUp = "ffn_up.weight";
constexpr const char* kNameDown = "ffn_down.weight";
}  // namespace

bool dense_ffn_prefill(const DenseFfnArgs& args) {
    const strata::rt::Stream cs = (strata::rt::Stream) args.stream;
    if (!args.wg || !args.wu || !args.wd) {
        *args.err = std::string(!args.wg ? kNameGate : (!args.wu ? kNameUp : kNameDown)) + " is missing";
        return false;
    }
    const uint16_t* x_bf16 = args.proj_x_bf16 ? args.mixed_bf : nullptr;
    if (!native_proj(args.gemm, args.wg, args.mixed_h, args.gate, args.T, kNameGate, *args.err, 0, 0, x_bf16))
        return false;
    if (!native_proj(args.gemm, args.wu, args.mixed_h, args.up, args.T, kNameUp, *args.err, 0, 0, x_bf16))
        return false;
    bool h_bf16 = false;
    if (args.allow_h16_bf16)
        strata::prefill::swiglu_pair(args.gate, args.up, args.h16, args.T, cs, &h_bf16);
    else
        strata::prefill::swiglu_pair(args.gate, args.up, args.h16, args.T, cs);
    if (!native_proj(args.gemm, args.wd, args.h16, args.out, args.T, kNameDown, *args.err, 0, 0,
                     h_bf16 ? args.h16 : nullptr))
        return false;
    return true;
}

bool dense_ffn_decode(const DenseFfnDecodeArgs& args, std::string& err) {
    const core::ModelGeometry& g = args.geometry;
    const int64_t n_embd = g.n_embd;
    const int64_t n_ff = g.n_ff;
    void* stream = args.stream;
    if (!args.wg || !args.wu || !args.wd) {
        err = std::string(!args.wg ? kNameGate : (!args.wu ? kNameUp : kNameDown)) + " is missing";
        return false;
    }
    if (!args.wg->native_data || !args.wu->native_data || !args.wd->native_data) {
        err = "dense FFN decode requires native GGUF projection weights (ffn_gate/up/down); "
              "quantized projection path is not yet implemented";
        return false;
    }
    // x 量化一次（q8_1），gate/up 共享。
    strata::kernels::native_quantize_q8_1(args.x, args.x_q8_1, (int) n_embd, 1, stream);
    // gate / up 投影。
    strata::kernels::native_mmvq(args.wg->native_type, args.wg->native_data, args.x_q8_1, args.gate,
                                 (int) n_embd, (int) n_ff, 1, stream);
    strata::kernels::native_mmvq(args.wu->native_type, args.wu->native_data, args.x_q8_1, args.up, (int) n_embd,
                                 (int) n_ff, 1, stream);
    // SwiGLU + q8_1 量化（down 投影输入）。
    strata::kernels::native_swiglu_quantize_q8_1(args.gate, args.up, args.swiglu_q8_1, (int) n_ff, 1, stream);
    // down 投影。
    strata::kernels::native_mmvq(args.wd->native_type, args.wd->native_data, args.swiglu_q8_1, args.out,
                                 (int) n_ff, (int) n_embd, 1, stream);
    return true;
}

}  // namespace strata::feed_forward_module