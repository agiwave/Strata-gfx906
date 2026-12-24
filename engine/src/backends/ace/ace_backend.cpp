// src/backends/ace/ace_backend.cpp - AgierCompute 计算后端适配层（Strata 侧）。
//
// 零拷贝互操作：Strata 的原生流与设备指针通过 ACE 的 wrap_native API 包装，
// 不复制数据、不额外同步、不改变任何缓冲区的生命周期，可与 graph capture 共存。
#include "strata/ace/ace_backend.hpp"

#ifdef STRATA_WITH_ACE

#include "ace.h"
#include "ace_runtime.h"
/* 直接复用 agierCompute 已通过 Qwen4_Kernel_Test 的 23 个 ACE_KERNEL，
 * 不在 Strata 侧重写内核实现。 */
#include "ace_qwen4_kernels.h"
#include "strata/kernels/native_mmvq.hpp"

#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

extern "C" {
ace_kernel_t strata_ace_get_gdn_step_norm_multi(void);
ace_kernel_t strata_ace_get_mmvq_q8_0_q8_1(void);
}

namespace strata::ace {
namespace {

struct Context {
    std::mutex mu;
    ace_device_t dev = nullptr;
    bool init_done = false;
    bool init_ok = false;
    std::string error;
    std::unordered_map<void*, ace_stream_t> streams;
    std::unordered_map<void*, ace_buffer_t> buffers;

    bool ensure_device() {
        if (init_done) return init_ok;
        init_done = true;
        // ACE 默认从可执行文件旁加载 libace_be_*；Strata 的构建目录不同，
        // 未显式指定时指向编译期记录的 ACE 库目录，做到与 cuda/hip 后端一样开箱即用。
        if (!std::getenv("ACE_BACKEND_DIR") && STRATA_ACE_BACKEND_DIR[0])
            setenv("ACE_BACKEND_DIR", STRATA_ACE_BACKEND_DIR, 0);
        /* 统一网关按相同后端类型绑定 ACE 设备 */
        if (!std::getenv("ACE_GATEWAY_DEVICE") && STRATA_ACE_BACKEND_DEFAULT[0])
            setenv("ACE_GATEWAY_DEVICE", STRATA_ACE_BACKEND_DEFAULT, 0);
        const char* env = std::getenv("STRATA_ACE_BACKEND");
        std::string want = env && *env ? env : STRATA_ACE_BACKEND_DEFAULT;
        ace_device_type_t type = ACE_DEVICE_HIP;
        if (want == "cuda") type = ACE_DEVICE_CUDA;
        else if (want == "hip") type = ACE_DEVICE_HIP;
        else if (want != "auto") { error = std::string("unknown STRATA_ACE_BACKEND=") + want; return false; }
        int count = 0;
        ace_error_t e = ace_device_count(type, &count);
        if (e != ACE_OK || count < 1) {
            // auto: try the other GPU backend
            if (want == "auto") {
                type = (type == ACE_DEVICE_HIP) ? ACE_DEVICE_CUDA : ACE_DEVICE_HIP;
                e = ace_device_count(type, &count);
            }
            if (e != ACE_OK || count < 1) {
                error = std::string("ace_device_count failed: ") + ace_error_string(e);
                return false;
            }
        }
        e = ace_device_get(type, 0, &dev);
        if (e != ACE_OK) { error = std::string("ace_device_get failed: ") + ace_error_string(e); return false; }
        /* 绑定统一启动网关的 ACE 设备上下文（与 Strata 使用同一 GPU 后端） */
        if (!ace_gateway_device()) {
            error = "ace_gateway_device failed";
            return false;
        }
        init_ok = true;
        return true;
    }

    ace_stream_t wrap_stream(void* native) {
        std::lock_guard<std::mutex> lock(mu);
        if (!ensure_device()) return nullptr;
        auto it = streams.find(native);
        if (it != streams.end()) return it->second;
        ace_stream_t s = nullptr;
        ace_error_t e = ace_stream_wrap_native(dev, native, &s);
        if (e != ACE_OK) { error = std::string("ace_stream_wrap_native: ") + ace_error_string(e); return nullptr; }
        streams[native] = s;
        return s;
    }

    ace_buffer_t wrap_buffer(void* native) {
        std::lock_guard<std::mutex> lock(mu);
        if (!ensure_device()) return nullptr;
        auto it = buffers.find(native);
        if (it != buffers.end()) return it->second;
        ace_buffer_t b = nullptr;
        ace_error_t e = ace_buffer_wrap_native(dev, native, 0, &b);
        if (e != ACE_OK) { error = std::string("ace_buffer_wrap_native: ") + ace_error_string(e); return nullptr; }
        buffers[native] = b;
        return b;
    }
};

Context& context() {
    static Context c;
    return c;
}

bool runtime_enabled() {
    const char* e = std::getenv("STRATA_ACE");
    return e && e[0] == '1';
}

bool ops_contain(const char* op) {
    const char* e = std::getenv("STRATA_ACE_OPS");
    if (!e || !*e || std::strcmp(e, "all") == 0) return true;
    std::string list(e), token(op);
    size_t pos = 0;
    while (pos <= list.size()) {
        size_t comma = list.find(',', pos);
        std::string part = list.substr(pos, comma == std::string::npos ? comma : comma - pos);
        if (part == token || part == "all") return true;
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    return false;
}

} // namespace

bool enabled() {
#ifdef STRATA_WITH_ACE
    return runtime_enabled() && context().ensure_device();
#else
    return false;
#endif
}

bool op_enabled(const char* op) { return enabled() && ops_contain(op); }
bool init() { return context().ensure_device(); }
const char* last_error() { return context().error.c_str(); }
void gateway_stats(unsigned long long* launches,
                   unsigned long long* ace_kernels,
                   unsigned long long* native_kernels) {
    ace_gateway_stats(launches, ace_kernels, native_kernels);
}

const void* qwen4_kernel(const char* name) {
    if (!name) return nullptr;
    /* 公共头 ace_qwen4_kernels.h 中经 Qwen4_Kernel_Test 验证的内核，
     * 按名称直接取用其 ACE_KERNEL 句柄（零重写）。 */
#define ACE_Q4_KERNEL_ENTRY(n) { #n, (const void*)_ace_get_##n() }
    static const struct { const char* name; const void* kernel; } table[] = {
        ACE_Q4_KERNEL_ENTRY(q4_rmsnorm),
        ACE_Q4_KERNEL_ENTRY(q4_rope),
        ACE_Q4_KERNEL_ENTRY(q4_swiglu),
        ACE_Q4_KERNEL_ENTRY(q4_gemv_q8),
        ACE_Q4_KERNEL_ENTRY(q4_attention_gqa_i8),
        ACE_Q4_KERNEL_ENTRY(q4_mixed_cast),
        ACE_Q4_KERNEL_ENTRY(q4_warp_reduce),
        ACE_Q4_KERNEL_ENTRY(q4_quant_i8),
        ACE_Q4_KERNEL_ENTRY(q4_add),
        ACE_Q4_KERNEL_ENTRY(q4_kv_append),
        ACE_Q4_KERNEL_ENTRY(q4_gemv_q8_vec),
        ACE_Q4_KERNEL_ENTRY(q4_vec_dot_i8),
        ACE_Q4_KERNEL_ENTRY(q4_vec_half2_unpack),
        ACE_Q4_KERNEL_ENTRY(q4_gemv_q8_4rows),
        ACE_Q4_KERNEL_ENTRY(q4_moe_gate_up_i8),
        ACE_Q4_KERNEL_ENTRY(q4_gemv_gguf_4rows),
        ACE_Q4_KERNEL_ENTRY(q4_gemv_q8p_4rows),
        ACE_Q4_KERNEL_ENTRY(q4_attention_flash_split),
        ACE_Q4_KERNEL_ENTRY(q4_attention_flash_tile),
        ACE_Q4_KERNEL_ENTRY(q4_attention_flash_half64),
        ACE_Q4_KERNEL_ENTRY(q4_attention_flash_half128),
        ACE_Q4_KERNEL_ENTRY(q4_attention_combine),
        ACE_Q4_KERNEL_ENTRY(q4_gdn_step),
    };
#undef ACE_Q4_KERNEL_ENTRY
    for (const auto& e : table) {
        if (std::strcmp(e.name, name) == 0) return e.kernel;
    }
    return nullptr;
}

bool gdn_step_norm_multi(float* state, const float* h, int conv_channels, const float* gate,
                         const float* beta, const float* z, const float* gamma, float eps,
                         float* y, int h_k, int h_v, int n_tok, const int32_t* n_keep,
                         void* stream, int t_out_begin, void* xq_out) {
    if (!op_enabled("gdn")) return false;
    const int S = 128;
    if (h_k <= 0 || h_v % h_k || conv_channels != 2 * S * h_k + S * h_v ||
        n_tok < 1 || n_tok > 8 || n_keep != nullptr || t_out_begin >= n_tok || xq_out != nullptr ||
        !state || !h || !gate || !beta || !z || !gamma || !y || !stream) {
        return false;
    }
    Context& ctx = context();
    ace_stream_t ast = ctx.wrap_stream(stream);
    if (!ast) return false;
    ace_buffer_t b_state = ctx.wrap_buffer(state);
    ace_buffer_t b_h = ctx.wrap_buffer(const_cast<float*>(h));
    ace_buffer_t b_gate = ctx.wrap_buffer(const_cast<float*>(gate));
    ace_buffer_t b_beta = ctx.wrap_buffer(const_cast<float*>(beta));
    ace_buffer_t b_z = ctx.wrap_buffer(const_cast<float*>(z));
    ace_buffer_t b_gamma = ctx.wrap_buffer(const_cast<float*>(gamma));
    ace_buffer_t b_y = ctx.wrap_buffer(y);
    if (!b_state || !b_h || !b_gate || !b_beta || !b_z || !b_gamma || !b_y) return false;

    /* 参数顺序与网关登记一致：与 Strata 原生内核前 14 个参数逐位对齐 */
    void* args[] = {b_state, b_h, &conv_channels, b_gate, b_beta, b_z, b_gamma,
                    &eps, b_y, &h_k, &h_v, &n_tok, nullptr, &t_out_begin};
    int sizes[] = {0, 0, sizeof(conv_channels), 0, 0, 0, 0,
                   sizeof(eps), 0, sizeof(h_k), sizeof(h_v), sizeof(n_tok), 0, sizeof(t_out_begin)};
    ace_launch_config_t cfg{};
    cfg.grid[0] = (size_t)h_v; cfg.grid[1] = 1; cfg.grid[2] = 1;
    cfg.block[0] = S; cfg.block[1] = 4; cfg.block[2] = 1;
    cfg.dtype2 = ACE_DTYPE_AUTO;

    ace_error_t e = ace_kernel_launch_async(ctx.dev, strata_ace_get_gdn_step_norm_multi(),
                                            ACE_DTYPE_FLOAT32, &cfg, args, sizes, 14, ast);
    if (e != ACE_OK) { ctx.error = std::string("gdn launch: ") + ace_error_string(e); return false; }
    return true;
}

bool native_mmvq(int ggml_type, const void* weights, const void* x_q8_1, float* y,
                 int n_in, int n_out, int ncols, void* stream) {
    if (!op_enabled("gemv")) return false;
    // Q8_0=8；仅 GGUF 块布局，不与 Strata 的 packed/in-place 重排冲突
    if (ggml_type != 8 || !weights || !x_q8_1 || !y || !stream ||
        n_in <= 0 || (n_in % 32) || n_out <= 0 || ncols < 1 || ncols > 8) return false;
    if (kernels::native_q8_0_is_inplace(weights)) return false;
    const int8_t* qs = nullptr;
    const void* d_half = nullptr;
    int pi = 0, po = 0;
    if (kernels::native_q8_0_packed_lookup(weights, &qs, &d_half, &pi, &po)) return false;

    Context& ctx = context();
    ace_stream_t ast = ctx.wrap_stream(stream);
    ace_buffer_t bw = ctx.wrap_buffer(const_cast<void*>(weights));
    ace_buffer_t bx = ctx.wrap_buffer(const_cast<void*>(x_q8_1));
    ace_buffer_t by = ctx.wrap_buffer(y);
    if (!ast || !bw || !bx || !by) return false;

    void* args[] = {bw, bx, by, &n_in, &n_out, &ncols};
    int sizes[] = {0, 0, 0, sizeof(n_in), sizeof(n_out), sizeof(ncols)};
    ace_launch_config_t cfg{};
    cfg.grid[0] = (size_t)n_out; cfg.grid[1] = 1; cfg.grid[2] = 1;
    cfg.block[0] = 64; cfg.block[1] = 1; cfg.block[2] = 1;
    cfg.dtype2 = ACE_DTYPE_AUTO;

    ace_error_t e = ace_kernel_launch_async(ctx.dev, strata_ace_get_mmvq_q8_0_q8_1(),
                                            ACE_DTYPE_FLOAT32, &cfg, args, sizes, 6, ast);
    if (e != ACE_OK) { ctx.error = std::string("gemv launch: ") + ace_error_string(e); return false; }
    return true;
}

} // namespace strata::ace

#else // !STRATA_WITH_ACE

namespace strata::ace {
bool enabled() { return false; }
bool op_enabled(const char*) { return false; }
bool init() { return false; }
const char* last_error() { return "ACE backend not compiled in (STRATA_ENABLE_ACE=OFF)"; }
void gateway_stats(unsigned long long* launches,
                   unsigned long long* ace_kernels,
                   unsigned long long* native_kernels) {
    if (launches) *launches = 0;
    if (ace_kernels) *ace_kernels = 0;
    if (native_kernels) *native_kernels = 0;
}
bool gdn_step_norm_multi(float*, const float*, int, const float*, const float*, const float*,
                         const float*, float, float*, int, int, int, const int32_t*, void*, int, void*) { return false; }
bool native_mmvq(int, const void*, const void*, float*, int, int, int, void*) { return false; }
const void* qwen4_kernel(const char*) { return nullptr; }
} // namespace strata::ace

#endif
