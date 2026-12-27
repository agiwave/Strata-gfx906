// src/modules/gemm/kernels/ops/ace_prefill_gemm.cpp - Strata 预填充 GEMM / 本地量化权重反量化的 ACE 宿主实现。
//
// 计算全部在 ACE 内核（ace_kernels_gemm.c 的 ace_prefill_gemm、ace_kernels_quant.c 的
// ace_dequant_flat_h16）里完成；本文件只负责缓冲区、流与参数调度。
#include "strata/prefill/gemm.hpp"
#include "strata/platform/runtime.hpp"
#include "strata/ace/kernel_refs.hpp"
#include "strata/kernels/dequant_bf16.hpp"
#include "strata/core/arch_defaults.hpp"
#include "strata/quant/host_blocks.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::kernels {

namespace {
struct DqGeom { int block_elems; int block_bytes; };
bool dq_geom(int ty, DqGeom& g) {
    switch (ty) {
        case 8: g = {256, 272}; return true;   // Q8_0 (8×34B)
        case 12: g = {256, 144}; return true;  // Q4_K
        case 13: g = {256, 176}; return true;  // Q5_K
        case 14: g = {256, 210}; return true;  // Q6_K
        case 23: g = {256, 136}; return true;  // IQ4_XS
        default: return false;
    }
}
bool dq_supported(int ty) { DqGeom g; return dq_geom(ty, g); }

void launch_dequant_flat(int ty, const void* blocks, int64_t groups, uint16_t* out, void* stream) {
    if (groups <= 0) return;
    ::strata::rt::launch_kernel(
        ::strata::ace::kref(::strata::ace::ace_kref_dequant_flat_kernel_v0<__half>),
        ::strata::rt::Dim3((unsigned) groups, 1, 1), ::strata::rt::Dim3(32, 1, 1), 0,
        (::strata::rt::Stream) stream, ty, blocks, (__half*) out, (const float*) nullptr);
}

}  // namespace

bool dequant_bf16_supported(int ggml_type) noexcept { return dq_supported(ggml_type); }

void dequant_bf16(int ggml_type, const void* blocks, int64_t row0, int64_t rows, int64_t cols, uint16_t* out,
                  void* stream) {
    // ACE 反量化内核输出 FP16；BF16 路径在宿主侧未使用（密集权重走 dequant_f16 / native）。
    (void) ggml_type; (void) blocks; (void) row0; (void) rows; (void) cols; (void) out; (void) stream;
}

void dequant_f16(int ggml_type, const void* blocks, int64_t row0, int64_t rows, int64_t cols, uint16_t* out,
                 void* stream) {
    DqGeom g{};
    if (!dq_geom(ggml_type, g) || cols % g.block_elems != 0 || rows <= 0 || cols <= 0) {
        std::fprintf(stderr, "dequant_f16: unsupported type %d or shape %lld x %lld\n", ggml_type,
                     (long long) rows, (long long) cols);
        return;
    }
    const int64_t bpr = cols / g.block_elems;
    const size_t row_bytes = (size_t) bpr * g.block_bytes;
    const uint8_t* p = (const uint8_t*) blocks + (size_t) row0 * row_bytes;
    launch_dequant_flat(ggml_type, p, rows * bpr, out, stream);
}

bool dequant_f16_ld(int ggml_type, const void* blocks, int64_t row0, int64_t rows, int64_t cols, int64_t ld,
                    uint16_t* out, void* stream) {
    if (ld != cols) return false;
    DqGeom g{};
    if (!dq_geom(ggml_type, g) || cols % g.block_elems != 0 || rows <= 0 || cols <= 0) return false;
    dequant_f16(ggml_type, blocks, row0, rows, cols, out, stream);
    return true;
}

void dequant_f32(int ggml_type, const void* blocks, int64_t row0, int64_t rows, int64_t cols, float* out,
                 void* stream) {
    (void) ggml_type; (void) blocks; (void) row0; (void) rows; (void) cols; (void) out; (void) stream;
}

void dequant_set_wide(int mode) { (void) mode; }
void dequant_set_fast(int mode) { (void) mode; }
uint64_t dequant_fast_launches() noexcept { return 0; }

}  // namespace strata::kernels

namespace strata::prefill {

namespace {
bool g_f16_range_on = false;

void launch_prefill_gemm(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K,
                         int64_t ldx, int64_t ldy, float beta, int flags, void* stream) {
    if (T <= 0 || N <= 0 || K <= 0) return;
    if (ldx <= 0) ldx = K;
    if (ldy <= 0) ldy = N;
    const bool f16_kernel = ((flags & 3) == 3) && ((K & 15) == 0);
    const void* desc = ::strata::ace::detail::lookup_cached(f16_kernel ? "ace_prefill_gemm_f16" : "ace_prefill_gemm", "");
    if (!desc) {
        ::strata::rt::set_error(ACE_ERROR_NOT_SUPPORTED);
        std::fprintf(stderr, "prefill gemm: ACE 内核 %s 未注册\n", f16_kernel ? "ace_prefill_gemm_f16" : "ace_prefill_gemm");
        return;
    }
    const unsigned gx = (unsigned) ((N + 63) / 64);
    const unsigned gy = (unsigned) ((T + 127) / 128);
    ::strata::rt::launch_kernel(desc, ::strata::rt::Dim3(gx, gy, 1), ::strata::rt::Dim3(16, 16, 1), 0,
                                (::strata::rt::Stream) stream, X, W, Y, ldx, ldy, T, N, K, beta, flags);
}

void launch_f16_with_stream(void* stream, const uint16_t* X, const uint16_t* W, float* Y,
                            int64_t T, int64_t N, int64_t K, int64_t ldy, float beta) {
    launch_prefill_gemm(X, W, Y, T, N, K, K, ldy > 0 ? ldy : N, beta, 3, stream);
}
}  // namespace

Gemm::~Gemm() {
    if (external_) return;
    if (scratch_) { (void) ::strata::rt::free(scratch_); scratch_ = nullptr; }
}

bool Gemm::init(void* stream, int64_t scratch_elems, std::string& err) {
    stream_ = stream;
    scratch_elems_ = scratch_elems > 0 ? scratch_elems : 0;
    if (scratch_elems_ > 0) {
        if (::strata::rt::malloc((void**) &scratch_, (size_t) scratch_elems_ * sizeof(uint16_t)) != ::strata::rt::Ok) {
            err = "prefill gemm: cannot allocate dequant scratch";
            return false;
        }
    }
    external_ = false;
    return true;
}

bool Gemm::init_external(void* stream, uint16_t* scratch, int64_t scratch_elems, void* workspace, size_t ws_bytes,
                         std::string& err) {
    (void) workspace; (void) ws_bytes;
    stream_ = stream;
    scratch_ = scratch;
    scratch_elems_ = scratch_elems;
    external_ = true;
    return true;
}

void Gemm::rebind(uint16_t* scratch, int64_t scratch_elems, void* workspace, size_t ws_bytes) {
    (void) workspace; (void) ws_bytes;
    scratch_ = scratch;
    scratch_elems_ = scratch_elems;
    external_ = true;
}

void Gemm::set_stream(void* stream, void* side_override) {
    stream_ = stream;
    side_stream_override_ = side_override;
}

bool Gemm::set_dequant_side(uint16_t* scratch2, std::string& err) {
    (void) scratch2;
    err = "prefill gemm: STRATA_DEQUANT_SIDE side scratch is not used by the ACE GEMM";
    return false;
}

void* Gemm::ensure_handle_nows() { return stream_; }

bool Gemm::bf16_converts_x() const { return f16_io_; }

bool Gemm::bf16_hcd_exact(const uint16_t* X, int64_t ldx, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K) {
    (void) X; (void) ldx; (void) W; (void) Y; (void) T; (void) N; (void) K;
    return false;
}

void Gemm::bf16(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
                float beta, int64_t ldx, bool x_f16) {
    if (ldy <= 0) ldy = N;
    if (ldx <= 0) ldx = K;
    const int xf = (x_f16 || f16_io_) ? 1 : 0;
    // prompt_f16 (STRATA_HIP_PROMPT_F16): X is the FP16 image; convert the BF16 weight to FP16 in the
    // dequant scratch and take the packed FP16 GEMM (ace_prefill_gemm_f16) instead of the scalar mixed path.
    if (f16_io_ && xf == 1 && scratch_ != nullptr && N > 0 && K > 0 && scratch_elems_ >= N * K) {
        const long long elems = N * K;
        const void* cvt = ::strata::ace::detail::lookup_cached("ace_bf16_to_f16", "");
        if (cvt != nullptr) {
            ::strata::rt::launch_kernel(cvt, ::strata::rt::Dim3((unsigned) ((elems + 255) / 256), 1, 1),
                                        ::strata::rt::Dim3(256, 1, 1), 0, (::strata::rt::Stream) stream_,
                                        W, scratch_, elems);
            launch_prefill_gemm(X, scratch_, Y, T, N, K, ldx, ldy, beta, 3, stream_);
            return;
        }
    }
    launch_prefill_gemm(X, W, Y, T, N, K, ldx, ldy, beta, xf, stream_);
}

void Gemm::f16(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
               float beta) {
    if (ldy <= 0) ldy = N;
    launch_prefill_gemm(X, W, Y, T, N, K, K, ldy, beta, 3, stream_);
}

void Gemm::f16_impl(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
                    float beta, bool from_native) {
    (void) from_native;
    f16(X, W, Y, T, N, K, ldy, beta);
}

void Gemm::f16_inplace(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy) {
    f16(X, W, Y, T, N, K, ldy, 0.0f);
}

void Gemm::native(const uint16_t* X, int ggml_type, const void* W_blocks, float* Y, int64_t T, int64_t N, int64_t K,
                  int64_t ldy, float beta, int64_t ldx, const uint16_t* X_bf16) {
    if (ldy <= 0) ldy = N;
    if (ldx <= 0) ldx = K;
    if (!scratch_ || scratch_elems_ <= 0) {
        std::fprintf(stderr, "prefill gemm: native() without dequant scratch\n");
        return;
    }
    if (scratch_elems_ < K) {
        std::fprintf(stderr, "prefill gemm: dequant scratch too small for K=%lld\n", (long long) K);
        return;
    }
    const int64_t rows_per_pass = scratch_elems_ / K;
    const uint16_t* xptr = X_bf16 ? X_bf16 : X;
    /* f16_io_（STRATA_HIP_PROMPT_F16）：本阶段的 16 位激活统一是 FP16 位型，X_bf16 指向的也是
     * FP16 图像而非 BF16；此时必须把 x_f16 标志置 1，否则 GEMM 会把 FP16 位型当 BF16 解码，
     * 激活被放大成 1e10 量级并在后续归一化/门控中产生 NaN。 */
    const int xf = (X_bf16 && !f16_io_) ? 0 : 1;
    int64_t n0 = 0;
    while (n0 < N) {
        const int64_t n = std::min(N - n0, rows_per_pass);
        strata::kernels::dequant_f16(ggml_type, W_blocks, n0, n, K, scratch_, stream_);
        launch_prefill_gemm(xptr, scratch_, Y + n0, T, n, K, ldx, ldy, beta, xf | 2, stream_);
        n0 += n;
    }
}

bool Gemm::bf16_cat2(const uint16_t* X, const uint16_t* W1, const uint16_t* W2, float* Y,
                     int64_t T, int64_t N1, int64_t N2, int64_t K) {
    (void) X; (void) W1; (void) W2; (void) Y; (void) T; (void) N1; (void) N2; (void) K;
    return false;
}

bool Gemm::native_bf16_cat2(const uint16_t* X_bf16, int t1, const void* W1, int t2, const void* W2, float* Y,
                            int64_t T, int64_t N1, int64_t N2, int64_t K) {
    (void) X_bf16; (void) t1; (void) W1; (void) t2; (void) W2; (void) Y; (void) T; (void) N1; (void) N2; (void) K;
    return false;
}

bool Gemm::native_bf16_cat_rsh(const uint16_t* X_bf16, const uint16_t* W_route, int t_g, const void* W_gate,
                               int t_u, const void* W_up, const uint16_t* W_sg, float* Y,
                               int64_t T, int64_t N_route, int64_t N_ff, int64_t N_sg_pad, int64_t K) {
    (void) X_bf16; (void) W_route; (void) t_g; (void) W_gate; (void) t_u; (void) W_up; (void) W_sg;
    (void) Y; (void) T; (void) N_route; (void) N_ff; (void) N_sg_pad; (void) K;
    return false;
}

bool Gemm::bf16_out(const uint16_t* X, const uint16_t* W, uint16_t* Y_bf16, int64_t T, int64_t N, int64_t K) {
    (void) X; (void) W; (void) Y_bf16; (void) T; (void) N; (void) K;
    return false;
}

bool Gemm::native_bf16_out(const uint16_t* X_bf16, int ggml_type, const void* W_blocks, uint16_t* Y_bf16,
                           int64_t T, int64_t N, int64_t K) {
    (void) X_bf16; (void) ggml_type; (void) W_blocks; (void) Y_bf16; (void) T; (void) N; (void) K;
    return false;
}

bool Gemm::w16_bf16_cached(const void* p1, const void* p2, const void* p3) const {
    (void) p1; (void) p2; (void) p3;
    return false;
}

bool Gemm::bf16_mxfp8_prequant(const uint8_t* X_fp8, const uint8_t* X_sf, const uint16_t* W, float* Y,
                               int64_t T, int64_t N, int64_t K, int64_t ldy, float beta) {
    (void) X_fp8; (void) X_sf; (void) W; (void) Y; (void) T; (void) N; (void) K; (void) ldy; (void) beta;
    return false;
}

bool Gemm::native_mmq(const uint16_t* X, int ggml_type, const void* W_blocks, float* Y, int64_t T, int64_t N,
                      int64_t K, int64_t ldy) {
    (void) X; (void) ggml_type; (void) W_blocks; (void) Y; (void) T; (void) N; (void) K; (void) ldy;
    return false;
}

const uint16_t* Gemm::unpad_x(const uint16_t* X, int64_t T, int64_t K, int64_t ldx) {
    (void) T;
    return ldx == K ? X : X;
}

bool Gemm::rdna2_sgemm(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
                       float beta, bool bf16) {
    (void) bf16;
    launch_prefill_gemm(X, W, Y, T, N, K, K, ldy > 0 ? ldy : N, beta, 3, stream_);
    return true;
}

void* Gemm::make_f16_handle(void* stream) {
    return new std::atomic<void*>(stream);
}

void Gemm::destroy_f16_handle(void* h) {
    delete static_cast<std::atomic<void*>*>(h);
}

void Gemm::f16_with_handle(void* h, const uint16_t* X, const uint16_t* W, float* Y,
                           int64_t T, int64_t N, int64_t K) {
    void* stream = h ? static_cast<std::atomic<void*>*>(h)->load() : nullptr;
    launch_f16_with_stream(stream, X, W, Y, T, N, K, N, 0.0f);
}

void gemm_set_dense_f32(int mode) { (void) mode; }

bool prompt_f16() {
    constexpr int kMaxDev = 64;
    static std::atomic<int8_t> cached[kMaxDev] = {};
    int dev = 0;
    if (::strata::rt::get_device(&dev) != ::strata::rt::Ok || dev < 0 || dev >= kMaxDev) {
        (void) ::strata::rt::last_error();
        return false;
    }
    if (const int8_t c = cached[dev].load(std::memory_order_relaxed)) return c == 2;
    const char* e = std::getenv("STRATA_HIP_PROMPT_F16");
    ::strata::rt::DeviceProps p{};
    if (::strata::rt::get_device_properties(&p, dev) != ::strata::rt::Ok) {
        (void) ::strata::rt::last_error();
        p.arch[0] = 0;
        p.integrated = 0;
    }
#if defined(_WIN32)
    constexpr bool kWin = true;
#else
    constexpr bool kWin = false;
#endif
    const bool on = strata::core::prompt_f16_resolve(e, p.arch, p.integrated != 0, kWin);
    cached[dev].store(on ? 2 : 1, std::memory_order_relaxed);
    return on;
}

bool gemm_dequant_side() { return false; }

void gemm_set_f16_range(bool on) { g_f16_range_on = on; }

bool gemm_f16_range_read(float max_abs[2], unsigned long long over[2], bool reset) {
    if (max_abs) { max_abs[0] = 0.0f; max_abs[1] = 0.0f; }
    if (over) { over[0] = 0; over[1] = 0; }
    (void) reset; (void) g_f16_range_on;
    return false;
}

#if defined(STRATA_HALO_Q4_BUILD)
int Gemm::halo_inject_mode() { return 0; }
Gemm::Inject Gemm::halo_inject(const uint16_t* x, int64_t ld, const uint16_t* w, float* y, float* ref,
                               int64_t t, std::string& err) {
    (void) x; (void) ld; (void) w; (void) y; (void) ref; (void) t;
    err = "halo inject not available";
    return Inject::skip;
}
#endif

}  // namespace strata::prefill
