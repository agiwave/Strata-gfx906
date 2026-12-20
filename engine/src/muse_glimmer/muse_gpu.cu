// src/muse_glimmer/muse_gpu.cu - the GPU backend of the Muse-Glimmer 1.5 engine.
//
// All weights are uploaded to VRAM once.  The forward pass runs on the device with kernels for:
//   - dequantized embedding lookup (Q4_K/Q6_K/Q8_0/F32 rows) + weightless RMSNorm
//   - quantized row matmul (GEMV for one token, batched for a prompt chunk)
//   - weighted RMSNorm, residual add, per-head Q/K norm + adjacent RoPE, sliding-window attention with gate,
//     SwiGLU, logit scale and softcap.
// The dequant rules follow include/strata/artifact/dequant.hpp (same values as the CPU engine).  The source
// uses the CUDA runtime names and compiles as CUDA or, for AMD cards, as HIP through the shared compat layer.
#include "strata/muse_glimmer/gpu_backend.hpp"
#include "strata/muse_glimmer/stage_ipc.hpp"

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#if defined(__linux__)
#include <cerrno>
#include <fcntl.h>
#include <signal.h>
#include <spawn.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
extern char** environ;
#endif

namespace strata::muse_glimmer {
namespace {

// ---------------------------------------------------------------------------------------------------------
// GPU error check (CUDA API names; mapped to HIP by the gfx906 compat layer)
// ---------------------------------------------------------------------------------------------------------
void cuda_check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("muse-gpu: ") + what + ": " + cudaGetErrorString(e));
}

// ---------------------------------------------------------------------------------------------------------
// Dequant helpers (device) - mirror include/strata/artifact/dequant.hpp
// ---------------------------------------------------------------------------------------------------------
__device__ __forceinline__ uint16_t rd16(const uint8_t* p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

__device__ __forceinline__ float fp16_to_f32(uint16_t h) {
    return __half2float(*reinterpret_cast<const __half*>(&h));
}

typedef __half2 hv2;
// fp16 pair dot-accumulate.
//
// The generic CUDA path converts both half2 to fp32 and accumulates with two FMAs; HIP keeps its
// native fdot2, which has the fp32-accumulate semantics in one instruction.  A native HFMA2
// variant was tried on sm_86 and measured 37% slower than this form (the pair product then rounds
// in fp16 and the conversion count does not fall as much as the instruction count suggests), so it
// is not kept.
//
// The batched GEMM can also hoist the conversions out of the token loop (PRECONV, see fdot2_f32);
// the results are bitwise equal to this function.
__device__ __forceinline__ float fdot2_h2(uint32_t a, uint32_t b, float c) {
#if defined(__HIP_PLATFORM_AMD__)
    return __builtin_amdgcn_fdot2(__builtin_bit_cast(hv2, a), __builtin_bit_cast(hv2, b), c, false);
#else
    uint32_t ua = a, ub = b;
    hv2 ha, hb;
    memcpy(&ha, &ua, sizeof(ha));
    memcpy(&hb, &ub, sizeof(hb));
    const float2 fa = __half22float2(ha);
    const float2 fb = __half22float2(hb);
    return c + fa.x * fb.x + fa.y * fb.y;
#endif
}

// One packed fp16 pair (two halfs in a uint32) to two floats.  Same conversion as the one inside
// fdot2_h2, hoisted out of the token loop: the weights of a K block are converted once per block
// instead of once per token, and an X pair once per token instead of once per token and row.
__device__ __forceinline__ float2 hpair2f(uint32_t v) {
    hv2 h;
    memcpy(&h, &v, sizeof(h));
    return __half22float2(h);
}

// fp32 pair dot-accumulate with the operands already widened.  Same expression shape as fdot2_h2's
// generic path (c + a.x*b.x + a.y*b.y), so the compiler contracts it the same way and the result is
// bitwise equal to the fdot2_h2 form.
__device__ __forceinline__ float fdot2_f32(float2 a, float2 b, float c) {
    return c + a.x * b.x + a.y * b.y;
}

__device__ __forceinline__ void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (uint8_t)((q[j + 4] & 15) | ((q[j - 4] >> 6) << 4));
        m = (uint8_t)((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

__device__ __forceinline__ float dequant_q4k_at(const uint8_t* b, int i) {
    const float d = fp16_to_f32(rd16(b));
    const float dmin = fp16_to_f32(rd16(b + 2));
    const uint8_t* scales = b + 4;
    const uint8_t* qs = b + 16;
    const int g = i >> 6;
    const int w = i & 63;
    const int l = w & 31;
    int sub, q;
    if (w < 32) {
        sub = 2 * g;
        q = qs[32 * g + l] & 15;
    } else {
        sub = 2 * g + 1;
        q = qs[32 * g + l] >> 4;
    }
    uint8_t sc, m;
    get_scale_min_k4(sub, scales, sc, m);
    const float lo = (d * (float)sc) * (float)q;
    return lo - dmin * (float)m;
}

__device__ __forceinline__ float dequant_q6k_at(const uint8_t* b, int i) {
    const uint8_t* ql = b;
    const uint8_t* qh = b + 128;
    const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192);
    const float d = fp16_to_f32(rd16(b + 208));
    const int n = i >> 7;
    const int r = i & 127;
    const int l = r & 31;
    const int quarter = r >> 5;
    const uint8_t h = qh[32 * n + l];
    const uint8_t a = ql[64 * n + l];
    const uint8_t c = ql[64 * n + 32 + l];
    const int s = 8 * n + (l >> 4);
    int q, si;
    switch (quarter) {
    case 0: q = ((a & 15) | (((h >> 0) & 3) << 4)) - 32; si = s + 0; break;
    case 1: q = ((c & 15) | (((h >> 2) & 3) << 4)) - 32; si = s + 2; break;
    case 2: q = ((a >> 4) | (((h >> 4) & 3) << 4)) - 32; si = s + 4; break;
    default: q = ((c >> 4) | (((h >> 6) & 3) << 4)) - 32; si = s + 6; break;
    }
    return (d * (float)sc[si]) * (float)q;
}

__device__ __forceinline__ float dequant_q8_0_at(const uint8_t* b, int i) {
    const float d = fp16_to_f32(rd16(b));
    return d * (float)(int8_t)b[2 + i];
}

// Value at element index i of one row of a matrix with GGUF type `type`.
__device__ __forceinline__ float dequant_at(uint32_t type, const uint8_t* row, int64_t i) {
    switch (type) {
    case 0: return reinterpret_cast<const float*>(row)[i];
    case 8: return dequant_q8_0_at(row + (i >> 5) * 34, (int)(i & 31));
    case 12: return dequant_q4k_at(row + (i >> 8) * 144, (int)(i & 255));
    case 14: return dequant_q6k_at(row + (i >> 8) * 210, (int)(i & 255));
    default: return 0.0f;
    }
}

// ---------------------------------------------------------------------------------------------------------
// Block / wave reduction helpers
// ---------------------------------------------------------------------------------------------------------
__device__ __forceinline__ float shfl_down_f(float v, int delta, int width) {
    return __shfl_down_sync(0xffffffffu, v, delta, width);
}

__device__ __forceinline__ float shfl_xor_f(float v, int lanemask, int width) {
    return __shfl_xor_sync(0xffffffffu, v, lanemask, width);
}

__device__ __forceinline__ float wave_sum(float v) {
    for (int off = warpSize / 2; off > 0; off >>= 1) v += shfl_down_f(v, off, warpSize);
    return v;
}

__device__ __forceinline__ float halfwarp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += shfl_down_f(v, off, 32);
    return v;
}

__device__ __forceinline__ float subwarp_sum16(float v) {
    for (int off = 8; off > 0; off >>= 1) v += shfl_down_f(v, off, 16);
    return v;
}

__device__ __forceinline__ int sdot4_i32(int a, int b, int c) {
    return __dp4a(a, b, c);
}

// Two-stage reduction: 32-lane warp shuffle (no barriers), then one warp reduces the per-warp
// partials from shared memory.  3 __syncthreads total instead of log2(blockDim)+1 on the old tree,
// which is the dominant cost of these small (one-block) calls on gfx906.  The final barrier after
// reading sh[0] is kept because callers (attention) reuse the same scratch for a second reduction.
// Portable: the 32-lane warp is a logical half-wave on gfx906 and a native warp on CUDA.
__device__ __forceinline__ float block_sum(float v, float* sh) {
    for (int off = 16; off > 0; off >>= 1) v += shfl_down_f(v, off, 32);
    const int lane = threadIdx.x & 31;
    const int warp_id = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;
    if (lane == 0) sh[warp_id] = v;
    __syncthreads();
    float t = (warp_id == 0 && lane < nwarps) ? sh[lane] : 0.0f;
    for (int off = 16; off > 0; off >>= 1) t += shfl_down_f(t, off, 32);
    if (warp_id == 0 && lane == 0) sh[0] = t;
    __syncthreads();
    const float r = sh[0];
    __syncthreads();
    return r;
}

__device__ __forceinline__ float block_max(float v, float* sh) {
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, shfl_down_f(v, off, 32));
    const int lane = threadIdx.x & 31;
    const int warp_id = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;
    if (lane == 0) sh[warp_id] = v;
    __syncthreads();
    float t = (warp_id == 0 && lane < nwarps) ? sh[lane] : -3.402823466e+38f;
    for (int off = 16; off > 0; off >>= 1) t = fmaxf(t, shfl_down_f(t, off, 32));
    if (warp_id == 0 && lane == 0) sh[0] = t;
    __syncthreads();
    const float r = sh[0];
    __syncthreads();
    return r;
}

// ---------------------------------------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------------------------------------

// Embedding lookup: x[t] = dequant(token_embd row ids[t]).  One block per token, blockDim 256.
__global__ void embed_kernel(const uint8_t* __restrict__ W, uint32_t type, size_t row_bytes, int64_t k,
                             const int32_t* __restrict__ ids, float* __restrict__ x) {
    const int t = blockIdx.x;
    const int64_t row = ids[t];
    const uint8_t* src = W + (size_t)row * row_bytes;
    float* dst = x + (size_t)t * k;
    for (int64_t i = threadIdx.x; i < k; i += blockDim.x) dst[i] = dequant_at(type, src, i);
}

// Convert a [nt][in_ld] float matrix to fp16, zero-padding the extra token rows.  The output is stored
// blocked by K-block so each GEMM's shared-memory tile is one contiguous [pad_nt][32] uint4 copy:
// half element j of token tok lives at (((j>>8)*pad_nt + tok)*32 + ((j>>3)&31))*8 + (j&7).
__global__ void convert_f16_kernel(const float* __restrict__ in, __half* __restrict__ out, int64_t row_len,
                                   int in_ld, int out_ld, int nt, int pad_nt) {
    const int tok = blockIdx.y;
    const int j = (int)blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= out_ld || tok >= pad_nt) return;
    const int c0 = j >> 8;
    const int chunk = (j >> 3) & 31;
    const int lane = j & 7;
    const size_t o = (((size_t)c0 * pad_nt + tok) * 32 + chunk) * 8 + lane;
    if (tok < nt && j < row_len)
        out[o] = __float2half(in[(size_t)tok * in_ld + j]);
    else
        out[o] = __float2half(0.0f);
}

// RMSNorm over one row per block.  w == nullptr gives the weightless form.  Safe in place (out == x).
// Four elements per thread are loaded before they are accumulated so each lane has four independent
// loads in flight; the accumulation order (i, i+step, i+2*step, ...) is unchanged, so results are
// bitwise identical to the single-element loop.
__global__ void rmsnorm_kernel(const float* __restrict__ x, const float* __restrict__ w, int n, float eps,
                               float* __restrict__ out) {
    __shared__ float sh[256];
    const float* xr = x + (size_t)blockIdx.x * n;
    float* orow = out + (size_t)blockIdx.x * n;
    const int step = blockDim.x;
    float ss = 0.0f;
    int i = threadIdx.x;
    for (; i + 3 * step < n; i += 4 * step) {
        const float v0 = xr[i], v1 = xr[i + step], v2 = xr[i + 2 * step], v3 = xr[i + 3 * step];
        ss += v0 * v0;
        ss += v1 * v1;
        ss += v2 * v2;
        ss += v3 * v3;
    }
    for (; i < n; i += step) {
        const float v = xr[i];
        ss += v * v;
    }
    const float total = block_sum(ss, sh);
    const float inv = rsqrtf(total / (float)n + eps);
    i = threadIdx.x;
    if (w) {
        for (; i + 3 * step < n; i += 4 * step) {
            const float v0 = xr[i], v1 = xr[i + step], v2 = xr[i + 2 * step], v3 = xr[i + 3 * step];
            const float w0 = w[i], w1 = w[i + step], w2 = w[i + 2 * step], w3 = w[i + 3 * step];
            orow[i] = v0 * inv * w0;
            orow[i + step] = v1 * inv * w1;
            orow[i + 2 * step] = v2 * inv * w2;
            orow[i + 3 * step] = v3 * inv * w3;
        }
        for (; i < n; i += step) orow[i] = xr[i] * inv * w[i];
    } else {
        for (; i + 3 * step < n; i += 4 * step) {
            const float v0 = xr[i], v1 = xr[i + step], v2 = xr[i + 2 * step], v3 = xr[i + 3 * step];
            orow[i] = v0 * inv;
            orow[i + step] = v1 * inv;
            orow[i + 2 * step] = v2 * inv;
            orow[i + 3 * step] = v3 * inv;
        }
        for (; i < n; i += step) orow[i] = xr[i] * inv;
    }
}

// Fused post-block norm + residual: out[row] += rmsnorm(x[row]) * w.  Same per-element arithmetic and
// reduction order as rmsnorm_kernel followed by an a += b pass, without the intermediate global store/load.
__global__ void rmsnorm_add_kernel(const float* __restrict__ x, const float* __restrict__ w, int n, float eps,
                                   float* __restrict__ out) {
    __shared__ float sh[256];
    const float* xr = x + (size_t)blockIdx.x * n;
    float* orow = out + (size_t)blockIdx.x * n;
    const int step = blockDim.x;
    float ss = 0.0f;
    int i = threadIdx.x;
    for (; i + 3 * step < n; i += 4 * step) {
        const float v0 = xr[i], v1 = xr[i + step], v2 = xr[i + 2 * step], v3 = xr[i + 3 * step];
        ss += v0 * v0;
        ss += v1 * v1;
        ss += v2 * v2;
        ss += v3 * v3;
    }
    for (; i < n; i += step) {
        const float v = xr[i];
        ss += v * v;
    }
    const float total = block_sum(ss, sh);
    const float inv = rsqrtf(total / (float)n + eps);
    // Explicit rounding prevents the compiler from contracting the normalize product with the residual
    // add, so this matches rmsnorm_kernel + add_kernel bit for bit.
    i = threadIdx.x;
    for (; i + 3 * step < n; i += 4 * step) {
        const float v0 = xr[i], v1 = xr[i + step], v2 = xr[i + 2 * step], v3 = xr[i + 3 * step];
        const float w0 = w[i], w1 = w[i + step], w2 = w[i + 2 * step], w3 = w[i + 3 * step];
        orow[i] = __fadd_rn(orow[i], __fmul_rn(__fmul_rn(v0, inv), w0));
        orow[i + step] = __fadd_rn(orow[i + step], __fmul_rn(__fmul_rn(v1, inv), w1));
        orow[i + 2 * step] = __fadd_rn(orow[i + 2 * step], __fmul_rn(__fmul_rn(v2, inv), w2));
        orow[i + 3 * step] = __fadd_rn(orow[i + 3 * step], __fmul_rn(__fmul_rn(v3, inv), w3));
    }
    for (; i < n; i += step) orow[i] = __fadd_rn(orow[i], __fmul_rn(__fmul_rn(xr[i], inv), w[i]));
}

// Quantized row matmul: Y[t, r] = sum_k X[t, k] * W[r, k].  One block per output row r, blockDim 256.
// MAXT is the padded token count (1, 2, 4, 8, 16 or 32); rows t >= nt are computed and discarded.
template <int MAXT>
__global__ void matmul_kernel(const uint8_t* __restrict__ W, uint32_t type, int64_t K, int64_t N,
                              size_t row_bytes, const float* __restrict__ X, int nt, int ldx,
                              float* __restrict__ Y, int ldy) {
    const int64_t r = blockIdx.x;
    if (r >= N) return;
    const uint8_t* row = W + (size_t)r * row_bytes;
    float acc[MAXT];
#pragma unroll
    for (int t = 0; t < MAXT; ++t) acc[t] = 0.0f;
    for (int64_t k = threadIdx.x; k < K; k += blockDim.x) {
        const float w = dequant_at(type, row, k);
#pragma unroll
        for (int t = 0; t < MAXT; ++t) acc[t] += w * X[(size_t)t * ldx + k];
    }
    constexpr int kMaxWaves = 8;
    __shared__ float sh[kMaxWaves * MAXT];
    const int lane = threadIdx.x & (warpSize - 1);
    const int wave = threadIdx.x / warpSize;
    const int nwaves = blockDim.x / warpSize;
#pragma unroll
    for (int t = 0; t < MAXT; ++t) {
        const float s = wave_sum(acc[t]);
        if (lane == 0 && wave < kMaxWaves) sh[wave * MAXT + t] = s;
    }
    __syncthreads();
    if (threadIdx.x < MAXT && threadIdx.x < nt) {
        const int t = threadIdx.x;
        float total = 0.0f;
        for (int w = 0; w < nwaves; ++w) total += sh[w * MAXT + t];
        Y[(size_t)t * ldy + r] = total;
    }
}

// Fast path for Q4_K rows, one token: each wave (warpSize lanes) handles one output row; 8 waves per block
// share a shared-memory copy of an X chunk (SUB_CHUNK sub-blocks = 4096 floats), so X is read from global
// memory once per 8 rows and the weight stream is not slowed by X traffic.  Each lane decodes its 32-element
// sub-block and dots it with the shared X values; the wave sum needs no shared memory.
constexpr int Q4K_SUB_CHUNK = 128;
constexpr int Q4K_WAVES = 8;

template <int SUB_CHUNK, int WAVES>
__global__ void q4k_gemv_kernel(const uint8_t* __restrict__ W, int64_t K, int64_t N, size_t row_bytes,
                                const float* __restrict__ X, float* __restrict__ Y) {
    __shared__ float sx[SUB_CHUNK * 33];  // stride 33 avoids 32-bank conflicts between lanes
    const int tid = threadIdx.x;
    const int lane = tid & (warpSize - 1);
    const int wave = tid / warpSize;
    const int64_t r = (int64_t)blockIdx.x * WAVES + wave;
    const int nsub = (int)(K >> 5);
    float acc = 0.0f;
    const uint8_t* row = (r < N) ? W + (size_t)r * row_bytes : nullptr;
    for (int c0 = 0; c0 < nsub; c0 += SUB_CHUNK) {
        const int cnt = (nsub - c0 < SUB_CHUNK) ? (nsub - c0) : SUB_CHUNK;
        const int n_elems = cnt * 32;
        const float* xsrc = X + (int64_t)c0 * 32;
        for (int i = tid; i < n_elems; i += blockDim.x) sx[(i >> 5) * 33 + (i & 31)] = xsrc[i];
        __syncthreads();
        if (r < N) {
            for (int s = lane; s < cnt; s += warpSize) {
                const int gs = c0 + s;
                const int sb = gs & 7;
                const uint8_t* blk = row + (size_t)(gs >> 3) * 144;
                const float d = fp16_to_f32(rd16(blk));
                const float dmin = fp16_to_f32(rd16(blk + 2));
                uint8_t sc, m;
                get_scale_min_k4(sb, blk + 4, sc, m);
                const float a = d * (float)sc;
                const float b = dmin * (float)m;
                const bool hi = (sb & 1) != 0;
                const uint32_t* qw = reinterpret_cast<const uint32_t*>(blk + 16 + 32 * (sb >> 1));
                const float* xsb = sx + s * 33;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint32_t word = qw[j];
                    const uint8_t b0 = (uint8_t)(word);
                    const uint8_t b1 = (uint8_t)(word >> 8);
                    const uint8_t b2 = (uint8_t)(word >> 16);
                    const uint8_t b3 = (uint8_t)(word >> 24);
                    const int q0 = hi ? (b0 >> 4) : (b0 & 15);
                    const int q1 = hi ? (b1 >> 4) : (b1 & 15);
                    const int q2 = hi ? (b2 >> 4) : (b2 & 15);
                    const int q3 = hi ? (b3 >> 4) : (b3 & 15);
                    acc += (a * (float)q0 - b) * xsb[j * 4 + 0] + (a * (float)q1 - b) * xsb[j * 4 + 1] +
                           (a * (float)q2 - b) * xsb[j * 4 + 2] + (a * (float)q3 - b) * xsb[j * 4 + 3];
                }
            }
        }
        __syncthreads();
    }
    const float total = wave_sum(acc);
    if (lane == 0 && r < N) Y[r] = total;
}

// Q4_K batched matmul with fp16 X and fp16-dot accumulation.  Each 32-lane group handles one output
// row (two groups share a 64-lane wave, one group fills a 32-lane wave); the block shares the fp16 X
// block across all groups.  X is converted once per call by convert_f16_kernel.
template <int NT, int WAVES, bool PRECONV = false>
__global__ void __launch_bounds__(WAVES * 64) q4k_gemm_f16(const uint8_t* __restrict__ W, int64_t K, int64_t N,
                                                          size_t row_bytes, const __half* __restrict__ X, int ldx,
                                                          float* __restrict__ Y, int ldy) {
    __shared__ __half sx[NT * 256];
    const int tid = threadIdx.x;
    const int t = tid & 31;
    const int row_in_block = tid >> 5;
    const int64_t r = (int64_t)blockIdx.x * (WAVES * 2) + row_in_block;
    const int nblk = (int)(K >> 8);
    const int sb = t >> 2;
    const int quarter = t & 3;
    const bool big = (sb & 4) != 0;
    const int hshift = (sb & 1) ? 4 : 0;
    const int bshift = (sb & 3) * 8;
    float acc[NT];
#pragma unroll
    for (int i = 0; i < NT; ++i) acc[i] = 0.0f;
    const uint8_t* row = (r < N) ? W + (size_t)r * row_bytes : nullptr;
    uint4* sxu = reinterpret_cast<uint4*>(sx);
    const uint4* gX = reinterpret_cast<const uint4*>(X) + tid;
    constexpr int kLoads = NT * 32 / (WAVES * 64);
    for (int c0 = 0; c0 < nblk; ++c0) {
#pragma unroll
        for (int n = 0; n < kLoads; ++n)
            sxu[tid + n * (WAVES * 64)] = gX[(size_t)c0 * (NT * 32) + n * (WAVES * 64)];
        __syncthreads();
        if (r < N) {
            const uint8_t* blk = row + (size_t)c0 * 144;
            const uint4 h = *reinterpret_cast<const uint4*>(blk);
            const __half2 hd = *reinterpret_cast<const __half2*>(&h.x);
            const float2 dd = __half22float2(hd);
            const uint32_t y = (h.y >> bshift) & 255u;
            const uint32_t z = (h.z >> bshift) & 255u;
            const uint32_t w = (h.w >> bshift) & 255u;
            const int sc = big ? (int)((w & 15u) | ((y >> 6) << 4)) : (int)(y & 63u);
            const int m = big ? (int)((w >> 4) | ((z >> 6) << 4)) : (int)(z & 63u);
            const float a = dd.x * (float)sc;
            const float b = dd.y * (float)m;
            const uint2 wv = *reinterpret_cast<const uint2*>(blk + 16 + 32 * (sb >> 1) + quarter * 8);
            const uint32_t q0 = (wv.x >> hshift) & 0x0f0f0f0fu;
            const uint32_t q1 = (wv.y >> hshift) & 0x0f0f0f0fu;
            const __half2 ah = __float2half2_rn(a);
            const __half2 bh = __float2half2_rn(-b);
            __half2 qpair[4];
            qpair[0] = __floats2half2_rn((float)(q0 & 15), (float)((q0 >> 8) & 15));
            qpair[1] = __floats2half2_rn((float)((q0 >> 16) & 15), (float)((q0 >> 24) & 15));
            qpair[2] = __floats2half2_rn((float)(q1 & 15), (float)((q1 >> 8) & 15));
            qpair[3] = __floats2half2_rn((float)((q1 >> 16) & 15), (float)((q1 >> 24) & 15));
            uint32_t wh[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                __half2 wj = __hfma2(qpair[j], ah, bh);
                wh[j] = *reinterpret_cast<uint32_t*>(&wj);
            }
            float2 wf[4];
            if (PRECONV) {
#pragma unroll
                for (int i = 0; i < 4; ++i) wf[i] = hpair2f(wh[i]);
            }
            uint4 xv0 = sxu[0 * 32 + t];
            uint4 xv1 = sxu[1 * 32 + t];
#pragma unroll
            for (int tok = 0; tok < NT; tok += 2) {
                const uint4 xa = xv0, xb = xv1;
                if (tok + 2 < NT) xv0 = sxu[(tok + 2) * 32 + t];
                float sa = acc[tok], sb = acc[tok + 1];
                if (PRECONV) {
                    const float2 x0 = hpair2f(xa.x), x1 = hpair2f(xa.y), x2 = hpair2f(xa.z), x3 = hpair2f(xa.w);
                    const float2 y0 = hpair2f(xb.x), y1 = hpair2f(xb.y), y2 = hpair2f(xb.z), y3 = hpair2f(xb.w);
                    sa = fdot2_f32(wf[0], x0, sa);
                    sb = fdot2_f32(wf[0], y0, sb);
                    sa = fdot2_f32(wf[1], x1, sa);
                    sb = fdot2_f32(wf[1], y1, sb);
                    sa = fdot2_f32(wf[2], x2, sa);
                    sb = fdot2_f32(wf[2], y2, sb);
                    sa = fdot2_f32(wf[3], x3, sa);
                    sb = fdot2_f32(wf[3], y3, sb);
                } else {
                    sa = fdot2_h2(wh[0], xa.x, sa);
                    sb = fdot2_h2(wh[0], xb.x, sb);
                    sa = fdot2_h2(wh[1], xa.y, sa);
                    sb = fdot2_h2(wh[1], xb.y, sb);
                    sa = fdot2_h2(wh[2], xa.z, sa);
                    sb = fdot2_h2(wh[2], xb.z, sb);
                    sa = fdot2_h2(wh[3], xa.w, sa);
                    sb = fdot2_h2(wh[3], xb.w, sb);
                }
                if (tok + 2 < NT) xv1 = sxu[(tok + 3) * 32 + t];
                acc[tok] = sa;
                acc[tok + 1] = sb;
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int tok = 0; tok < NT; ++tok) {
        const float total = halfwarp_sum(acc[tok]);
        if (t == 0 && r < N) Y[(size_t)tok * ldy + r] = total;
    }
}

// Convert byte B of a packed VGPR straight to fp32.  On gfx906 the byte-select converter reads the byte
// out of the register before converting (one instruction instead of a bitfield extract plus convert).
template <int B>
__device__ __forceinline__ float cvt_byte_f32(uint32_t v) {
#if defined(__HIP_PLATFORM_AMD__)
    float f;
    if constexpr (B == 0) asm("v_cvt_f32_ubyte0_e32 %0, %1" : "=v"(f) : "v"(v));
    else if constexpr (B == 1) asm("v_cvt_f32_ubyte1_e32 %0, %1" : "=v"(f) : "v"(v));
    else if constexpr (B == 2) asm("v_cvt_f32_ubyte2_e32 %0, %1" : "=v"(f) : "v"(v));
    else asm("v_cvt_f32_ubyte3_e32 %0, %1" : "=v"(f) : "v"(v));
    return f;
#else
    return (float)((v >> (8 * B)) & 0xffu);
#endif
}

// Q4_K block decode with the per-lane block parameters precomputed once outside the K loop: no divergent
// branch for the 6-bit scale/min unpacking (the two layouts are blended with a lane-constant mask) and
// the nibble values use the byte-select converter.  Per weight the half result is bitwise identical.
__device__ __forceinline__ void q4k_gemm_wh_decode(uint4 h, uint2 wv, int hshift, int bshift, uint32_t bigmask,
                                                   uint32_t smallmask, uint32_t wh[4]) {
    const __half2 hd = *reinterpret_cast<const __half2*>(&h.x);
    const float2 dd = __half22float2(hd);
    const uint32_t y = (h.y >> bshift) & 255u;
    const uint32_t z = (h.z >> bshift) & 255u;
    const uint32_t w = (h.w >> bshift) & 255u;
    const uint32_t sc_big = (w & 15u) | ((y >> 6) << 4);
    const uint32_t m_big = (w >> 4) | ((z >> 6) << 4);
    const int sc = (int)(((y & 63u) & smallmask) | (sc_big & bigmask));
    const int m = (int)(((z & 63u) & smallmask) | (m_big & bigmask));
    const float a = dd.x * (float)sc;
    const float b = dd.y * (float)m;
    const uint32_t q0 = (wv.x >> hshift) & 0x0f0f0f0fu;
    const uint32_t q1 = (wv.y >> hshift) & 0x0f0f0f0fu;
    const __half2 ah = __float2half2_rn(a);
    const __half2 bh = __float2half2_rn(-b);
    __half2 qpair[4];
    qpair[0] = __floats2half2_rn(cvt_byte_f32<0>(q0), cvt_byte_f32<1>(q0));
    qpair[1] = __floats2half2_rn(cvt_byte_f32<2>(q0), cvt_byte_f32<3>(q0));
    qpair[2] = __floats2half2_rn(cvt_byte_f32<0>(q1), cvt_byte_f32<1>(q1));
    qpair[3] = __floats2half2_rn(cvt_byte_f32<2>(q1), cvt_byte_f32<3>(q1));
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        __half2 wj = __hfma2(qpair[j], ah, bh);
        wh[j] = *reinterpret_cast<uint32_t*>(&wj);
    }
}

// q4k_gemm_f16 with two output rows per 32-lane group: the block's shared X slice is loaded into registers
// once per token and reused for both rows, halving the LDS traffic that bounds the one-row kernel (all row
// groups read the same xv).  Per (row, token) the block order, weight decode and fdot2 accumulation order are
// identical to q4k_gemm_f16, so the outputs are bitwise equal.  Blocks cover WAVES * 4 rows.
template <int NT, int WAVES, bool PRECONV = false>
__global__ void __launch_bounds__(WAVES * 64) q4k_gemm_f16_x2(const uint8_t* __restrict__ W, int64_t K, int64_t N,
                                                             size_t row_bytes, const __half* __restrict__ X, int ldx,
                                                             float* __restrict__ Y, int ldy) {
    __shared__ __half sx[NT * 256];
    const int tid = threadIdx.x;
    const int t = tid & 31;
    const int group = tid >> 5;
    const int64_t r0 = (int64_t)blockIdx.x * (WAVES * 4) + (int64_t)group * 2;
    const int64_t r1 = r0 + 1;
    const int nblk = (int)(K >> 8);
    const int sb = t >> 2;
    const int quarter = t & 3;
    const bool big = (sb & 4) != 0;
    const int hshift = (sb & 1) ? 4 : 0;
    const int bshift = (sb & 3) * 8;
    const uint32_t bigmask = big ? 0xffffffffu : 0u;
    const uint32_t smallmask = ~bigmask;
    const int qs_off = 16 + 32 * (sb >> 1) + quarter * 8;
    float acc0[NT], acc1[NT];
#pragma unroll
    for (int i = 0; i < NT; ++i) {
        acc0[i] = 0.0f;
        acc1[i] = 0.0f;
    }
    // Tail rows read row 0 (valid memory) and their results are simply not stored.
    const uint8_t* p0 = W + (size_t)(r0 < N ? r0 : 0) * row_bytes;
    const uint8_t* p1 = W + (size_t)(r1 < N ? r1 : 0) * row_bytes;
    uint4 h0 = *reinterpret_cast<const uint4*>(p0);
    uint2 q0 = *reinterpret_cast<const uint2*>(p0 + qs_off);
    uint4 h1 = *reinterpret_cast<const uint4*>(p1);
    uint2 q1 = *reinterpret_cast<const uint2*>(p1 + qs_off);
    p0 += 144;
    p1 += 144;
    uint4* sxu = reinterpret_cast<uint4*>(sx);
    const uint4* gX = reinterpret_cast<const uint4*>(X) + tid;
    constexpr int kLoads = NT * 32 / (WAVES * 64);
    for (int c0 = 0; c0 < nblk; ++c0) {
#pragma unroll
        for (int n = 0; n < kLoads; ++n)
            sxu[tid + n * (WAVES * 64)] = gX[(size_t)c0 * (NT * 32) + n * (WAVES * 64)];
        __syncthreads();
        uint32_t wh0[4], wh1[4];
        q4k_gemm_wh_decode(h0, q0, hshift, bshift, bigmask, smallmask, wh0);
        q4k_gemm_wh_decode(h1, q1, hshift, bshift, bigmask, smallmask, wh1);
        if (c0 + 1 < nblk) {
            h0 = *reinterpret_cast<const uint4*>(p0);
            q0 = *reinterpret_cast<const uint2*>(p0 + qs_off);
            h1 = *reinterpret_cast<const uint4*>(p1);
            q1 = *reinterpret_cast<const uint2*>(p1 + qs_off);
            p0 += 144;
            p1 += 144;
        }
        float2 w0[4], w1[4];
        if (PRECONV) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                w0[i] = hpair2f(wh0[i]);
                w1[i] = hpair2f(wh1[i]);
            }
        }
        uint4 xv0 = sxu[0 * 32 + t];
        uint4 xv1 = sxu[1 * 32 + t];
#pragma unroll
        for (int tok = 0; tok < NT; tok += 2) {
            const uint4 xa = xv0, xb = xv1;
            if (tok + 2 < NT) xv0 = sxu[(tok + 2) * 32 + t];
            float sa0 = acc0[tok], sb0 = acc0[tok + 1];
            float sa1 = acc1[tok], sb1 = acc1[tok + 1];
            if (PRECONV) {
                const float2 x0 = hpair2f(xa.x), x1 = hpair2f(xa.y), x2 = hpair2f(xa.z), x3 = hpair2f(xa.w);
                const float2 y0 = hpair2f(xb.x), y1 = hpair2f(xb.y), y2 = hpair2f(xb.z), y3 = hpair2f(xb.w);
                sa0 = fdot2_f32(w0[0], x0, sa0);
                sb0 = fdot2_f32(w0[0], y0, sb0);
                sa1 = fdot2_f32(w1[0], x0, sa1);
                sb1 = fdot2_f32(w1[0], y0, sb1);
                sa0 = fdot2_f32(w0[1], x1, sa0);
                sb0 = fdot2_f32(w0[1], y1, sb0);
                sa1 = fdot2_f32(w1[1], x1, sa1);
                sb1 = fdot2_f32(w1[1], y1, sb1);
                sa0 = fdot2_f32(w0[2], x2, sa0);
                sb0 = fdot2_f32(w0[2], y2, sb0);
                sa1 = fdot2_f32(w1[2], x2, sa1);
                sb1 = fdot2_f32(w1[2], y2, sb1);
                sa0 = fdot2_f32(w0[3], x3, sa0);
                sb0 = fdot2_f32(w0[3], y3, sb0);
                sa1 = fdot2_f32(w1[3], x3, sa1);
                sb1 = fdot2_f32(w1[3], y3, sb1);
            } else {
                sa0 = fdot2_h2(wh0[0], xa.x, sa0);
                sb0 = fdot2_h2(wh0[0], xb.x, sb0);
                sa1 = fdot2_h2(wh1[0], xa.x, sa1);
                sb1 = fdot2_h2(wh1[0], xb.x, sb1);
                sa0 = fdot2_h2(wh0[1], xa.y, sa0);
                sb0 = fdot2_h2(wh0[1], xb.y, sb0);
                sa1 = fdot2_h2(wh1[1], xa.y, sa1);
                sb1 = fdot2_h2(wh1[1], xb.y, sb1);
                sa0 = fdot2_h2(wh0[2], xa.z, sa0);
                sb0 = fdot2_h2(wh0[2], xb.z, sb0);
                sa1 = fdot2_h2(wh1[2], xa.z, sa1);
                sb1 = fdot2_h2(wh1[2], xb.z, sb1);
                sa0 = fdot2_h2(wh0[3], xa.w, sa0);
                sb0 = fdot2_h2(wh0[3], xb.w, sb0);
                sa1 = fdot2_h2(wh1[3], xa.w, sa1);
                sb1 = fdot2_h2(wh1[3], xb.w, sb1);
            }
            if (tok + 2 < NT) xv1 = sxu[(tok + 3) * 32 + t];
            acc0[tok] = sa0;
            acc0[tok + 1] = sb0;
            acc1[tok] = sa1;
            acc1[tok + 1] = sb1;
        }
        __syncthreads();
    }
#pragma unroll
    for (int tok = 0; tok < NT; ++tok) {
        const float total0 = halfwarp_sum(acc0[tok]);
        if (t == 0 && r0 < N) Y[(size_t)tok * ldy + r0] = total0;
        const float total1 = halfwarp_sum(acc1[tok]);
        if (t == 0 && r1 < N) Y[(size_t)tok * ldy + r1] = total1;
    }
}

// Quantize the one-token activation X once for the whole GEMV: one int8 value per element (16-element chunks,
// each with its own scale and the fp32 chunk sum so the Q4_K min offset is kept exact).
__global__ void quantize_x_kernel(const float* __restrict__ X, int8_t* __restrict__ XQ, float2* __restrict__ XI,
                                  int64_t K) {
    const int64_t gid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int lane16 = (int)threadIdx.x & 15;
    const int64_t chunk = gid >> 4;
    if (chunk >= (K >> 4)) return;
    const int64_t base = chunk << 4;
    const float v = X[base + lane16];
    float mx = fabsf(v), sum = v;
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        mx = fmaxf(mx, shfl_xor_f(mx, off, 16));
        sum += shfl_xor_f(sum, off, 16);
    }
    const float xs = mx > 0.0f ? mx / 127.0f : 1.0f;
    int q = __float2int_rn(v / xs);
    q = q > 127 ? 127 : (q < -127 ? -127 : q);
    XQ[base + lane16] = (int8_t)q;
    if (lane16 == 0) XI[chunk] = make_float2(xs, sum);
}

// Decode Q4_K GEMV using int8 quantized X and dp4a: 16 lanes per row, four rows per 64-lane wave (two
// rows per 32-lane wave); each lane handles 16 weights in one uint4 qs load and does four 4-byte int8
// dot products per 256-element block.  The quantized X and chunk summaries live in shared memory for the
// whole block.  UNROLL blocks are loaded into registers before any of them is consumed, so each lane
// has 2-3 independent global loads in flight instead of one: gfx906 is a memory-latency/bandwidth mix
// at 16 lanes/row and streaming reads reach ~770 GB/s while the single-block loop sat at ~560 GB/s.
// The per-block arithmetic order (and thus every result) is identical to the unrolled-by-1 loop.
template <int WAVES, int UNROLL>
__global__ void __launch_bounds__(WAVES * 64) q4k_gemv16_sdot_sh(const uint8_t* __restrict__ W, int64_t K, int64_t N,
                                                               size_t row_bytes, const int8_t* __restrict__ XQ,
                                                               const float2* __restrict__ XI,
                                                               float* __restrict__ Y) {
    extern __shared__ __align__(16) uint8_t sh_gemv[];
    const int tid = threadIdx.x;
    const int nblk = (int)(K >> 8);
    uint4* sh4 = reinterpret_cast<uint4*>(sh_gemv);
    const int nq = (int)(K >> 4);
    const int nxi4 = nblk * 8;
    for (int i = tid; i < nq + nxi4; i += blockDim.x) {
        if (i < nq)
            sh4[i] = reinterpret_cast<const uint4*>(XQ)[i];
        else
            sh4[i] = reinterpret_cast<const uint4*>(XI)[i - nq];
    }
    __syncthreads();
    const uint8_t* shb = sh_gemv;
    const float2* sxi = reinterpret_cast<const float2*>(sh_gemv + nq * 16);
    const int t = tid & 15;
    const int row_in_block = tid >> 4;
    const int64_t r = (int64_t)blockIdx.x * (WAVES * 4) + row_in_block;
    const int sb = t >> 1;
    const int halfsb = t & 1;
    const bool big = (sb & 4) != 0;
    const int hshift = (sb & 1) ? 4 : 0;
    const int bshift = (sb & 3) * 8;
    float acc = 0.0f;
    const uint8_t* row = (r < N) ? W + (size_t)r * row_bytes : nullptr;
    if (r < N) {
        for (int c = 0; c < nblk; c += UNROLL) {
            uint4 hs[UNROLL];
            uint4 qs[UNROLL];
#pragma unroll
            for (int u = 0; u < UNROLL; ++u) {
                const int cc = c + u;
                if (cc < nblk) {
                    const uint8_t* blk = row + (size_t)cc * 144;
                    hs[u] = *reinterpret_cast<const uint4*>(blk);
                    qs[u] = *reinterpret_cast<const uint4*>(blk + 16 + 32 * (sb >> 1) + halfsb * 16);
                }
            }
#pragma unroll
            for (int u = 0; u < UNROLL; ++u) {
                const int cc = c + u;
                if (cc < nblk) {
                    const uint4 h = hs[u];
                    const uint4 q = qs[u];
                    const __half2 hd = *reinterpret_cast<const __half2*>(&h.x);
                    const float2 dd = __half22float2(hd);
                    const uint32_t y = (h.y >> bshift) & 255u;
                    const uint32_t z = (h.z >> bshift) & 255u;
                    const uint32_t w = (h.w >> bshift) & 255u;
                    const int sc = big ? (int)((w & 15u) | ((y >> 6) << 4)) : (int)(y & 63u);
                    const int m = big ? (int)((w >> 4) | ((z >> 6) << 4)) : (int)(z & 63u);
                    const float a = dd.x * (float)sc;
                    const float b = dd.y * (float)m;
                    const uint4 xv = *reinterpret_cast<const uint4*>(shb + cc * 256 + t * 16);
                    const float2 xi = sxi[cc * 16 + t];
                    int idot = 0;
                    idot = sdot4_i32((int)((q.x >> hshift) & 0x0f0f0f0fu), (int)xv.x, idot);
                    idot = sdot4_i32((int)((q.y >> hshift) & 0x0f0f0f0fu), (int)xv.y, idot);
                    idot = sdot4_i32((int)((q.z >> hshift) & 0x0f0f0f0fu), (int)xv.z, idot);
                    idot = sdot4_i32((int)((q.w >> hshift) & 0x0f0f0f0fu), (int)xv.w, idot);
                    acc = fmaf(a * xi.x, (float)idot, acc);
                    acc = fmaf(-b, xi.y, acc);
                }
            }
        }
    }
    const float total = subwarp_sum16(acc);
    if (t == 0 && r < N) Y[r] = total;
}

// Quantize nt token activation rows into the blocked layout the multi-token GEMV reads:
// XQ [nblk][nt][256] int8 and XI [nblk][nt][16] float2 (per 16-element chunk scale and fp32 sum).
// The arithmetic per chunk is the same as quantize_x_kernel, so each row is bitwise the one-token path.
__global__ void quantize_x_multi_kernel(const float* __restrict__ X, int8_t* __restrict__ XQ,
                                        float2* __restrict__ XI, int64_t K, int ldx, int nt) {
    const int64_t gid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int lane16 = (int)threadIdx.x & 15;
    const int64_t group = gid >> 4;
    const int64_t nchunk = K >> 4;
    const int64_t tok_g = group / nchunk;
    const int64_t tok = tok_g < nt ? tok_g : 0;
    const int64_t chunk = group - tok_g * nchunk;
    const float v = X[tok * ldx + (chunk << 4) + lane16];
    float mx = fabsf(v), sum = v;
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        mx = fmaxf(mx, shfl_xor_f(mx, off, 16));
        sum += shfl_xor_f(sum, off, 16);
    }
    const float xs = mx > 0.0f ? mx / 127.0f : 1.0f;
    int q = __float2int_rn(v / xs);
    q = q > 127 ? 127 : (q < -127 ? -127 : q);
    const int64_t c = chunk >> 4;
    const int within = (int)(chunk & 15);
    if (tok_g < nt) {
        XQ[(c * nt + tok) * 256 + within * 16 + lane16] = (int8_t)q;
        if (lane16 == 0) XI[(c * nt + tok) * 16 + within] = make_float2(xs, sum);
    }
}

// Multi-token Q4_K matmul on the same lane layout and dp4a math as q4k_gemv16_sdot_sh: 16 lanes per
// output row, one 256-weight block decoded per iteration and reused for every token row.  The weight
// block order, per-lane fmaf order and 16-lane reduction are the one-token GEMV's, so every (row,
// token) output is bitwise identical to running the one-token kernel for each token separately.
template <int NT, int WAVES>
__global__ void __launch_bounds__(WAVES * 64) q4k_gemm16_sdot_multi(const uint8_t* __restrict__ W, int64_t K,
                                                                    int64_t N, size_t row_bytes,
                                                                    const int8_t* __restrict__ XQ,
                                                                    const float2* __restrict__ XI,
                                                                    float* __restrict__ Y, int ldy) {
    __shared__ __align__(16) uint8_t sxq[NT * 256];
    __shared__ __align__(16) float2 sxi[NT * 16];
    const int tid = threadIdx.x;
    const int t = tid & 15;
    const int row_in_block = tid >> 4;
    const int64_t r = (int64_t)blockIdx.x * (WAVES * 4) + row_in_block;
    const int nblk = (int)(K >> 8);
    const int sb = t >> 1;
    const int halfsb = t & 1;
    const bool big = (sb & 4) != 0;
    const int hshift = (sb & 1) ? 4 : 0;
    const int bshift = (sb & 3) * 8;
    float acc[NT];
#pragma unroll
    for (int i = 0; i < NT; ++i) acc[i] = 0.0f;
    const uint8_t* row = (r < N) ? W + (size_t)r * row_bytes : nullptr;
    uint4* sxq4 = reinterpret_cast<uint4*>(sxq);
    uint4* sxi4 = reinterpret_cast<uint4*>(sxi);
    constexpr int kThreads = WAVES * 64;
    for (int c = 0; c < nblk; ++c) {
        const uint4* gxq = reinterpret_cast<const uint4*>(XQ + (size_t)c * NT * 256);
#pragma unroll
        for (int i = tid; i < NT * 16; i += kThreads) sxq4[i] = gxq[i];
        const uint4* gxi = reinterpret_cast<const uint4*>(XI + (size_t)c * NT * 16);
#pragma unroll
        for (int i = tid; i < NT * 8; i += kThreads) sxi4[i] = gxi[i];
        __syncthreads();
        if (r < N) {
            const uint8_t* blk = row + (size_t)c * 144;
            const uint4 h = *reinterpret_cast<const uint4*>(blk);
            const uint4 q = *reinterpret_cast<const uint4*>(blk + 16 + 32 * (sb >> 1) + halfsb * 16);
            const __half2 hd = *reinterpret_cast<const __half2*>(&h.x);
            const float2 dd = __half22float2(hd);
            const uint32_t y = (h.y >> bshift) & 255u;
            const uint32_t z = (h.z >> bshift) & 255u;
            const uint32_t w = (h.w >> bshift) & 255u;
            const int sc = big ? (int)((w & 15u) | ((y >> 6) << 4)) : (int)(y & 63u);
            const int m = big ? (int)((w >> 4) | ((z >> 6) << 4)) : (int)(z & 63u);
            const float a = dd.x * (float)sc;
            const float b = dd.y * (float)m;
            const int qx = (int)((q.x >> hshift) & 0x0f0f0f0fu);
            const int qy = (int)((q.y >> hshift) & 0x0f0f0f0fu);
            const int qz = (int)((q.z >> hshift) & 0x0f0f0f0fu);
            const int qw = (int)((q.w >> hshift) & 0x0f0f0f0fu);
#pragma unroll
            for (int tok = 0; tok < NT; ++tok) {
                const uint4 xv = *reinterpret_cast<const uint4*>(sxq + tok * 256 + t * 16);
                const float2 xi = sxi[tok * 16 + t];
                int idot = 0;
                idot = sdot4_i32(qx, (int)xv.x, idot);
                idot = sdot4_i32(qy, (int)xv.y, idot);
                idot = sdot4_i32(qz, (int)xv.z, idot);
                idot = sdot4_i32(qw, (int)xv.w, idot);
                acc[tok] = fmaf(a * xi.x, (float)idot, acc[tok]);
                acc[tok] = fmaf(-b, xi.y, acc[tok]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int tok = 0; tok < NT; ++tok) {
        const float total = subwarp_sum16(acc[tok]);
        if (t == 0 && r < N) Y[(size_t)tok * ldy + r] = total;
    }
}

void launch_quantize_multi(const float* X, int8_t* XQ, float2* XI, int64_t K, int ldx, int nt) {
    const int64_t groups = (int64_t)nt * (K >> 4);
    const int64_t threads = groups * 16;
    const unsigned blocks = (unsigned)((threads + 255) / 256);
    quantize_x_multi_kernel<<<blocks, 256>>>(X, XQ, XI, K, ldx, nt);
}

template <int NT>
void launch_sdot_multi_t(const uint8_t* W, int64_t K, int64_t N, size_t row_bytes, const int8_t* XQ,
                         const float2* XI, float* Y, int ldy) {
    constexpr int WAVES = 4;
    constexpr int kRowsPerBlock = WAVES * 4;
    const dim3 grid((unsigned)((N + kRowsPerBlock - 1) / kRowsPerBlock));
    q4k_gemm16_sdot_multi<NT, WAVES><<<grid, WAVES * 64>>>(W, K, N, row_bytes, XQ, XI, Y, ldy);
}

bool launch_sdot_multi(const uint8_t* W, int64_t K, int64_t N, size_t row_bytes, const int8_t* XQ,
                       const float2* XI, float* Y, int ldy, int nt) {
#define STRATA_MUSE_SDOT_CASE(n_) \
    case n_: launch_sdot_multi_t<n_>(W, K, N, row_bytes, XQ, XI, Y, ldy); return true;
    switch (nt) {
        STRATA_MUSE_SDOT_CASE(2)
        STRATA_MUSE_SDOT_CASE(3)
        STRATA_MUSE_SDOT_CASE(4)
        STRATA_MUSE_SDOT_CASE(5)
        STRATA_MUSE_SDOT_CASE(6)
        STRATA_MUSE_SDOT_CASE(7)
        STRATA_MUSE_SDOT_CASE(8)
        STRATA_MUSE_SDOT_CASE(9)
        STRATA_MUSE_SDOT_CASE(10)
        STRATA_MUSE_SDOT_CASE(11)
        STRATA_MUSE_SDOT_CASE(12)
        STRATA_MUSE_SDOT_CASE(13)
        STRATA_MUSE_SDOT_CASE(14)
        STRATA_MUSE_SDOT_CASE(15)
        STRATA_MUSE_SDOT_CASE(16)
    default: return false;
    }
#undef STRATA_MUSE_SDOT_CASE
}

int device_warp_size() {
    static int ws = 0;
    if (ws == 0) {
        int v = 0;
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess) v = prop.warpSize;
        ws = v > 0 ? v : 32;
    }
    return ws;
}

// ---------------------------------------------------------------------------
// Optional kernel-level timing for the Muse matmul kernels (default off).
//
// STRATA_MUSE_GEMM_TIMING=1 makes every GEMV/GEMM launch time itself with device events and print
// one line per launch:
//     MUSE-GEMM kind=gemm|gemv ms=... N=... K=... NT=... TFLOPs=... GBps=...
// The point is to tell a bandwidth-bound launch (GBps near the card's peak) from an
// instruction-bound one (TFLOPs far below the card's fp16 peak), which is the difference
// between "the kernel is fine, the model needs fewer bytes" and "the kernel needs tensor cores".
// It syncs after every launch, so it changes the pipeline behaviour; it is a measurement tool.
// ---------------------------------------------------------------------------
namespace {
struct MuseGemmTimer {
    bool on = false;
    cudaEvent_t e0 = nullptr;
    cudaEvent_t e1 = nullptr;
    char dev[24] = {0};
    double total_ms = 0.0;
    double total_flops = 0.0;
    double total_bytes = 0.0;
    long long calls = 0;
};

MuseGemmTimer& muse_gemm_timer() {
    static MuseGemmTimer t;
    if (t.e0 == nullptr) {
        const char* e = std::getenv("STRATA_MUSE_GEMM_TIMING");
        t.on = (e != nullptr && e[0] != '0');
        if (t.on) {
            cudaEventCreate(&t.e0);
            cudaEventCreate(&t.e1);
            // Device tag: in split mode both processes log into the same file, so the lines have to
            // say which card they came from ("sm_86", "gfx906", ...).
            cudaDeviceProp prop{};
            if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess) {
                std::snprintf(t.dev, sizeof(t.dev), "%s", prop.name);
                for (char* p = t.dev; *p != '\0'; ++p) {
                    if (*p == ' ') *p = '_';
                }
            } else {
                std::snprintf(t.dev, sizeof(t.dev), "dev0");
            }
        }
    }
    return t;
}

// One timed launch.  `kind` names the kernel family, the rest describes the shape.
void muse_gemm_time(const char* kind, double ms, int64_t N, int64_t K, int nt, size_t row_bytes) {
    const double flops = 2.0 * (double)N * (double)K * (double)nt;
    const double bytes = (double)N * (double)row_bytes + (double)nt * (double)K * 2.0;
    std::fprintf(stderr,
                 "MUSE-GEMM dev=%s kind=%s ms=%.3f N=%lld K=%lld NT=%d flops=%.4g bytes=%.4g TFLOPs=%.3f GBps=%.1f\n",
                 muse_gemm_timer().dev, kind, ms, (long long)N, (long long)K, nt, flops, bytes,
                 flops / (ms * 1e-3) / 1e12, bytes / (ms * 1e-3) / 1e9);
    std::fflush(stderr);
}
}  // namespace

// STRATA_MUSE_GEMM_F32W=1: the batched (prefill) GEMM hoists the fp16->fp32 conversions out of the
// token loop - the weights of a K block are widened once per block and each X pair once per token,
// both reused across the two output rows.  The arithmetic stays fp32 and keeps the operand order,
// so the results are bitwise equal to the default path.
//
// Measured on the RTX A3000 Laptop (sm_86): the default path spent most of its issue slots on
// half->float conversions (the weights were converted again for every token), which left the GEMM
// at 3.68 TFLOP/s against an 11.5 TFLOP/s fp32 peak.  HIP keeps its native fdot2 and does not use
// this path.
bool muse_gemm_f32w() {
#if defined(__HIP_PLATFORM_AMD__)
    // gfx906 has a native fdot2: one instruction with fp32 accumulate, so there is nothing to hoist
    // and widening the operands by hand would only add work.
    (void)std::getenv("STRATA_MUSE_GEMM_F32W");
    return false;
#else
    static int v = -1;
    if (v < 0) {
        const char* e = std::getenv("STRATA_MUSE_GEMM_F32W");
        v = (e != nullptr && e[0] == '1') ? 1 : 0;
    }
    return v == 1;
#endif
}

// STRATA_MUSE_GEMV_CFG="shape,waves,unroll": override the decode GEMV launch geometry.
// shape selects which of the four shape branches it applies to (-1 = all), waves is the number of
// 64-lane groups per block (4/8/16) and unroll the prefetch depth (1..4).  The defaults come from
// the gfx906 sweep; this knob exists so the same shape can be swept on another card (sm_86) without
// a rebuild.  Example: STRATA_MUSE_GEMV_CFG="-1,8,2" forces 8 waves / unroll 2 on every branch.
struct MuseGemvCfg {
    int shape = -2;   // -2 = not set
    int waves = 0;
    int unroll = 0;
};

MuseGemvCfg muse_gemv_cfg() {
    static MuseGemvCfg c;
    if (c.shape == -2) {
        c.shape = -1;
        const char* e = std::getenv("STRATA_MUSE_GEMV_CFG");
        if (e != nullptr && e[0] != '\0') {
            int s = -1, w = 0, u = 0;
            if (std::sscanf(e, "%d,%d,%d", &s, &w, &u) == 3) {
                c.shape = s;
                c.waves = w;
                c.unroll = u;
            }
        }
    }
    return c;
}

// F32 or quantized row matmul launcher.  X and Y hold nt token rows with strides ldx / ldy.
// x_prepared: the caller already ran quantize_x_kernel (nt == 1) / convert_f16_kernel (nt > 1) for this
// exact X and K, so the shared-input group (wq/wk/wv/wgate share h_; ffn_gate/ffn_up share h2_) does not
// repeat the activation pass for every matrix.
void launch_matmul(const uint8_t* W, uint32_t type, int64_t K, int64_t N, size_t row_bytes, const float* X,
                   int nt, int ldx, float* Y, int ldy, __half* scratch_h, int8_t* xq, float2* xi,
                   bool x_prepared = false, bool sdot_multi = false) {
    if (type == 12) {
        if (sdot_multi && nt >= 2 && nt <= 16 && xq && xi && (K % 256) == 0) {
            if (!x_prepared) launch_quantize_multi(X, xq, xi, K, ldx, nt);
            if (launch_sdot_multi(W, K, N, row_bytes, xq, xi, Y, ldy, nt)) return;
        }
        if (nt == 1 && xq && xi && (K % 256) == 0) {
            if (!x_prepared) {
                const unsigned qgrid = (unsigned)((K + 255) / 256);
                quantize_x_kernel<<<qgrid, 256>>>(X, xq, xi, K);
            }
            const size_t smem = (size_t)K + (size_t)(K / 256) * 128;
            // Prefetch depth and waves picked per shape from the gfx906 sweep: narrow outputs (wk/wv) need
            // more blocks, long-K rows (ffn_down) and wide FFN rows want deeper in-flight reads.
            MuseGemmTimer& timer = muse_gemm_timer();
            if (timer.on) cudaEventRecord(timer.e0, 0);
            // STRATA_MUSE_GEMV_CFG can force a geometry for the A/B sweep; the shape index follows
            // the branch order below (0: N<=2048, 1: K>=8192, 2: N>=12288, 3: the rest).
            const int shape_id = (N <= 2048) ? 0 : (K >= 8192) ? 1 : (N >= 12288) ? 2 : 3;
            const MuseGemvCfg gcfg = muse_gemv_cfg();
            const bool forced = (gcfg.shape == -1 || gcfg.shape == shape_id) && gcfg.waves >= 4 && gcfg.waves <= 16 &&
                                (gcfg.waves & (gcfg.waves - 1)) == 0 && gcfg.unroll >= 1 && gcfg.unroll <= 4;
#define STRATA_MUSE_GEMV_LAUNCH(WV, UR)                                                                    \
    do {                                                                                                   \
        const dim3 grid((unsigned)((N + (WV) * 4 - 1) / ((WV) * 4)));                                      \
        q4k_gemv16_sdot_sh<(WV), (UR)><<<grid, (WV) * 64, smem>>>(W, K, N, row_bytes, xq, xi, Y);           \
    } while (0)
            if (forced) {
                switch (gcfg.waves * 16 + gcfg.unroll) {
                    case 4 * 16 + 1: STRATA_MUSE_GEMV_LAUNCH(4, 1); break;
                    case 4 * 16 + 2: STRATA_MUSE_GEMV_LAUNCH(4, 2); break;
                    case 4 * 16 + 3: STRATA_MUSE_GEMV_LAUNCH(4, 3); break;
                    case 4 * 16 + 4: STRATA_MUSE_GEMV_LAUNCH(4, 4); break;
                    case 8 * 16 + 1: STRATA_MUSE_GEMV_LAUNCH(8, 1); break;
                    case 8 * 16 + 2: STRATA_MUSE_GEMV_LAUNCH(8, 2); break;
                    case 8 * 16 + 3: STRATA_MUSE_GEMV_LAUNCH(8, 3); break;
                    case 8 * 16 + 4: STRATA_MUSE_GEMV_LAUNCH(8, 4); break;
                    case 16 * 16 + 1: STRATA_MUSE_GEMV_LAUNCH(16, 1); break;
                    case 16 * 16 + 2: STRATA_MUSE_GEMV_LAUNCH(16, 2); break;
                    case 16 * 16 + 3: STRATA_MUSE_GEMV_LAUNCH(16, 3); break;
                    case 16 * 16 + 4: STRATA_MUSE_GEMV_LAUNCH(16, 4); break;
                }
            } else if (N <= 2048) {
                const dim3 grid((unsigned)((N + 15) / 16));
                q4k_gemv16_sdot_sh<4, 3><<<grid, 256, smem>>>(W, K, N, row_bytes, xq, xi, Y);
            } else if (K >= 8192) {
                const dim3 grid((unsigned)((N + 63) / 64));
                q4k_gemv16_sdot_sh<16, 2><<<grid, 1024, smem>>>(W, K, N, row_bytes, xq, xi, Y);
            } else if (N >= 12288) {
                const dim3 grid((unsigned)((N + 15) / 16));
                q4k_gemv16_sdot_sh<4, 2><<<grid, 256, smem>>>(W, K, N, row_bytes, xq, xi, Y);
            } else {
                const dim3 grid((unsigned)((N + 31) / 32));
                q4k_gemv16_sdot_sh<8, 3><<<grid, 512, smem>>>(W, K, N, row_bytes, xq, xi, Y);
            }
#undef STRATA_MUSE_GEMV_LAUNCH
            if (timer.on) {
                cudaEventRecord(timer.e1, 0);
                cudaEventSynchronize(timer.e1);
                float ms = 0.0f;
                cudaEventElapsedTime(&ms, timer.e0, timer.e1);
                muse_gemm_time("gemv", (double)ms, N, K, 1, row_bytes);
            }
            return;
        }
        if (nt > 1 && scratch_h && K == ldx) {
            const int pad = (nt <= 8) ? 8 : (nt <= 16) ? 16 : 32;
            // gfx906: 4 waves (256 threads, 8 rows/block) for up to 8 tokens and 8 waves for up to 16.
            // The grouped rows and the fp16 dot products are unchanged, so the result is bit-exact.
            const int waves = (nt <= 8) ? 4 : 8;
            if (!x_prepared) {
                dim3 cgrid((unsigned)((ldx + 255) / 256), (unsigned)pad);
                convert_f16_kernel<<<cgrid, 256>>>(X, scratch_h, K, ldx, ldx, nt, pad);
            }
            const int kRowsPerBlock = waves * 2;
            const dim3 grid((unsigned)((N + kRowsPerBlock - 1) / kRowsPerBlock));
            MuseGemmTimer& timer = muse_gemm_timer();
            if (timer.on) cudaEventRecord(timer.e0, 0);
            const bool f32w = muse_gemm_f32w();
            if (pad == 8) {
                if (f32w)
                    q4k_gemm_f16<8, 4, true><<<grid, 256>>>(W, K, N, row_bytes, scratch_h, ldx, Y, ldy);
                else
                    q4k_gemm_f16<8, 4><<<grid, 256>>>(W, K, N, row_bytes, scratch_h, ldx, Y, ldy);
            } else if (pad == 16) {
                if (f32w)
                    q4k_gemm_f16<16, 8, true><<<grid, 512>>>(W, K, N, row_bytes, scratch_h, ldx, Y, ldy);
                else
                    q4k_gemm_f16<16, 8><<<grid, 512>>>(W, K, N, row_bytes, scratch_h, ldx, Y, ldy);
            } else {
                // Two rows per 32-lane group: the shared X slice is loaded into registers once per token
                // and reused for both rows, cutting LDS traffic in half.  4 waves (16 rows/block) measured
                // faster than 8 waves (register pressure / occupancy), and stays bitwise equal to the
                // one-row kernel because weight decode and fdot2 accumulation order are unchanged.
                const dim3 g2((unsigned)((N + 15) / 16));
                if (f32w)
                    q4k_gemm_f16_x2<32, 4, true><<<g2, 256>>>(W, K, N, row_bytes, scratch_h, ldx, Y, ldy);
                else
                    q4k_gemm_f16_x2<32, 4><<<g2, 256>>>(W, K, N, row_bytes, scratch_h, ldx, Y, ldy);
            }
            if (timer.on) {
                cudaEventRecord(timer.e1, 0);
                cudaEventSynchronize(timer.e1);
                float ms = 0.0f;
                cudaEventElapsedTime(&ms, timer.e0, timer.e1);
                muse_gemm_time("gemm", (double)ms, N, K, nt, row_bytes);
            }
            return;
        }
        const int block = Q4K_WAVES * device_warp_size();
        const dim3 grid((unsigned)((N + Q4K_WAVES - 1) / Q4K_WAVES));
        for (int t = 0; t < nt; ++t)
            q4k_gemv_kernel<Q4K_SUB_CHUNK, Q4K_WAVES><<<grid, block>>>(
                W, K, N, row_bytes, X + (size_t)t * ldx, Y + (size_t)t * ldy);
        return;
    }
    int pad;
    if (nt <= 1) pad = 1;
    else if (nt <= 2) pad = 2;
    else if (nt <= 4) pad = 4;
    else if (nt <= 8) pad = 8;
    else if (nt <= 16) pad = 16;
    else pad = 32;
    dim3 grid((unsigned)N);
    switch (pad) {
    case 1: matmul_kernel<1><<<grid, 256>>>(W, type, K, N, row_bytes, X, nt, ldx, Y, ldy); break;
    case 2: matmul_kernel<2><<<grid, 256>>>(W, type, K, N, row_bytes, X, nt, ldx, Y, ldy); break;
    case 4: matmul_kernel<4><<<grid, 256>>>(W, type, K, N, row_bytes, X, nt, ldx, Y, ldy); break;
    case 8: matmul_kernel<8><<<grid, 256>>>(W, type, K, N, row_bytes, X, nt, ldx, Y, ldy); break;
    case 16: matmul_kernel<16><<<grid, 256>>>(W, type, K, N, row_bytes, X, nt, ldx, Y, ldy); break;
    default: matmul_kernel<32><<<grid, 256>>>(W, type, K, N, row_bytes, X, nt, ldx, Y, ldy); break;
    }
}

// Per-head RMSNorm (weighted) + optional adjacent RoPE.  One block per head vector, blockDim = head_dim.
// sh holds [blockDim] reduction scratch then [head_dim] normalized values.
__device__ __forceinline__ void prep_head(float* v, const float* w, float eps, int n, int pos, float rope_base,
                                          bool rope, float* sh) {
    const int i = threadIdx.x;
    const float x = v[i];
    const float ss = block_sum(x * x, sh);
    const float inv = rsqrtf(ss / (float)n + eps);
    const float nx = x * inv * w[i];
    float* sv = sh + blockDim.x;
    sv[i] = nx;
    __syncthreads();
    if (rope) {
        if ((i & 1) == 0) {
            const float theta = powf(rope_base, -(float)i / (float)n);
            const float a = (float)pos * theta;
            const float c = cosf(a), s = sinf(a);
            const float x0 = sv[i], x1 = sv[i + 1];
            v[i] = x0 * c - x1 * s;
            v[i + 1] = x0 * s + x1 * c;
        }
    } else {
        v[i] = nx;
    }
}

// Q prep: grid = nt * n_head.  q is [nt][n_head][head_dim].
__global__ void q_prep_kernel(float* __restrict__ q, const float* __restrict__ q_norm, float eps, int nt, int pos,
                              int n_head, int head_dim, float rope_base, int sliding) {
    extern __shared__ float sh[];
    const int job = blockIdx.x;
    const int t = job / n_head;
    const int h = job % n_head;
    float* v = q + ((size_t)t * n_head + h) * head_dim;
    prep_head(v, q_norm, eps, head_dim, pos + t, rope_base, sliding != 0, sh);
}

// K/V prep: grid = nt * n_head_kv.  k is [nt][n_head_kv][head_dim]; writes k_cache/v_cache at pos+t.
__global__ void kv_prep_kernel(const float* __restrict__ k_in, const float* __restrict__ v_in,
                               float* __restrict__ k_cache, float* __restrict__ v_cache,
                               const float* __restrict__ k_norm, float eps, int nt, int pos, int n_head_kv,
                               int head_dim, float rope_base, int sliding) {
    extern __shared__ float sh[];
    const int job = blockIdx.x;
    const int t = job / n_head_kv;
    const int h = job % n_head_kv;
    const size_t in_off = ((size_t)t * n_head_kv + h) * head_dim;
    const size_t dst_off = ((size_t)(pos + t) * n_head_kv + h) * head_dim;
    const int i = threadIdx.x;
    v_cache[dst_off + i] = v_in[in_off + i];
    k_cache[dst_off + i] = k_in[in_off + i];
    __syncthreads();
    prep_head(k_cache + dst_off, k_norm, eps, head_dim, pos + t, rope_base, sliding != 0, sh);
}

// head_dim == 128 attention (all Muse-Glimmer layers): one block per (token, head), four 32-lane warps split
// the keys.  Each lane owns four head dims, so a key row is one coalesced 512-byte float4 load per warp
// instead of the scalar per-thread dot striding 4 KB between lanes in attention_kernel.  Each warp keeps
// its own online-softmax state (m, l, 4 acc dims); the four states merge through shared memory at the end.
// The softmax math is the same; only the fp32 summation association order differs from the scalar kernel.
__global__ void __launch_bounds__(128) attention_kernel128(const float* __restrict__ q, const float* __restrict__ k_cache,
                                                          const float* __restrict__ v_cache, const float* __restrict__ gate,
                                                          float* __restrict__ attn, int pos, int n_head, int n_head_kv,
                                                          int kv_dim, int swa, int sliding) {
    constexpr int HD = 128;
    __shared__ float sm[4];
    __shared__ float sl[4];
    __shared__ __align__(16) float sacc[4][HD];
    const int job = blockIdx.x;
    const int t = job / n_head;
    const int h = job % n_head;
    const int group = n_head / n_head_kv;
    const int kvh = h / group;
    const int p = pos + t;
    const int lo = p - swa + 1;
    const int min_pos = (sliding && swa > 0 && lo > 0) ? lo : 0;
    const int n_keys = p - min_pos + 1;
    const float scale = rsqrtf((float)HD);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* qv = q + ((size_t)t * n_head + h) * HD;
    const size_t kv_head_off = (size_t)kvh * HD;
    const float4 q4 = reinterpret_cast<const float4*>(qv)[lane];
    float m = -3.402823466e+38f;
    float l = 0.0f;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int j = warp; j < n_keys; j += 4) {
        const size_t off = (size_t)(min_pos + j) * kv_dim + kv_head_off;
        const float4 k4 = reinterpret_cast<const float4*>(k_cache + off)[lane];
        float dot = q4.x * k4.x + q4.y * k4.y + q4.z * k4.z + q4.w * k4.w;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) dot += shfl_xor_f(dot, o, 32);
        const float s = dot * scale;
        if (s > m) {
            const float alpha = expf(m - s);
            l *= alpha;
            acc.x *= alpha;
            acc.y *= alpha;
            acc.z *= alpha;
            acc.w *= alpha;
            m = s;
        }
        const float e = expf(s - m);
        l += e;
        const float4 v4 = reinterpret_cast<const float4*>(v_cache + off)[lane];
        acc.x += e * v4.x;
        acc.y += e * v4.y;
        acc.z += e * v4.z;
        acc.w += e * v4.w;
    }
    if (lane == 0) {
        sm[warp] = m;
        sl[warp] = l;
    }
    reinterpret_cast<float4*>(sacc[warp])[lane] = acc;
    __syncthreads();
    float mx = sm[0];
#pragma unroll
    for (int w = 1; w < 4; ++w) mx = fmaxf(mx, sm[w]);
    float tot_l = 0.0f;
    float val = 0.0f;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        const float wgt = expf(sm[w] - mx);
        tot_l += sl[w] * wgt;
        val += sacc[w][tid] * wgt;
    }
    const float out = (tot_l > 0.0f) ? (val / tot_l) : 0.0f;
    const float g = gate[(size_t)job * HD + tid];
    const float sig = 1.0f / (1.0f + expf(-g));
    attn[(size_t)job * HD + tid] = out * sig;
}

// Sliding / full causal attention with the attention gate.  grid = nt * n_head, blockDim = head_dim.
// Dynamic shared: [blockDim] reduction scratch + [ATTN_CHUNK] scores.
constexpr int ATTN_CHUNK = 4096;
__global__ void attention_kernel(const float* __restrict__ q, const float* __restrict__ k_cache,
                                 const float* __restrict__ v_cache, const float* __restrict__ gate,
                                 float* __restrict__ attn, int pos, int n_head, int n_head_kv, int head_dim,
                                 int kv_dim, int swa, int sliding) {
    const int job = blockIdx.x;
    const int t = job / n_head;
    const int h = job % n_head;
    const int group = n_head / n_head_kv;
    const int kvh = h / group;
    const int p = pos + t;
    const int lo = p - swa + 1;
    const int min_pos = (sliding && swa > 0 && lo > 0) ? lo : 0;
    const int n_keys = p - min_pos + 1;
    const float scale = rsqrtf((float)head_dim);
    const int tid = threadIdx.x;
    extern __shared__ float sh[];
    float* red = sh;
    float* scores = sh + blockDim.x;
    const float* qv = q + ((size_t)t * n_head + h) * head_dim;
    const float neg_inf = -3.402823466e+38f;

    float acc = 0.0f;
    float m = neg_inf;
    float l = 0.0f;
    for (int start = 0; start < n_keys; start += ATTN_CHUNK) {
        const int cnt = (n_keys - start < ATTN_CHUNK) ? (n_keys - start) : ATTN_CHUNK;
        float local_max = neg_inf;
        for (int j = tid; j < cnt; j += blockDim.x) {
            const float* kj = k_cache + (size_t)(min_pos + start + j) * kv_dim + (size_t)kvh * head_dim;
            float dot = 0.0f;
            for (int d = 0; d < head_dim; ++d) dot += qv[d] * kj[d];
            const float s = dot * scale;
            scores[j] = s;
            if (s > local_max) local_max = s;
        }
        const float mx = block_max(local_max, red);
        const float new_m = fmaxf(m, mx);
        const float alpha = (m == neg_inf) ? 0.0f : expf(m - new_m);
        float local_sum = 0.0f;
        for (int j = tid; j < cnt; j += blockDim.x) {
            const float e = expf(scores[j] - new_m);
            scores[j] = e;
            local_sum += e;
        }
        const float sum = block_sum(local_sum, red);
        acc *= alpha;
        l = l * alpha + sum;
        m = new_m;
        for (int j = 0; j < cnt; ++j) {
            const float e = scores[j];
            const float* vj = v_cache + (size_t)(min_pos + start + j) * kv_dim + (size_t)kvh * head_dim;
            acc += e * vj[tid];
        }
    }
    const float out = (l > 0.0f) ? (acc / l) : 0.0f;
    const float g = gate[(size_t)job * head_dim + tid];
    const float sig = 1.0f / (1.0f + expf(-g));
    attn[(size_t)job * head_dim + tid] = out * sig;
}

// ffn = silu(gate) * up
__global__ void silu_mul_kernel(const float* __restrict__ g, const float* __restrict__ u, float* __restrict__ out,
                                int64_t n) {
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const float v = g[i];
        out[i] = (v / (1.0f + expf(-v))) * u[i];
    }
}

__global__ void logits_finalize_kernel(float* __restrict__ y, int64_t n, float scale, float softcap) {
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        float v = y[i] * scale;
        if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
        y[i] = v;
    }
}

// Argmax of each logits row (one block per row, 256 threads).  Ties keep the lower index, matching the
// host greedy sampler's ascending `>` scan.
__global__ void argmax_rows_kernel(const float* __restrict__ y, int64_t n, int32_t* __restrict__ out) {
    __shared__ float sv[256];
    __shared__ int si[256];
    const int row = blockIdx.x;
    const float* r = y + (size_t)row * (size_t)n;
    float best = -3.402823466e+38f;
    int bi = 0;
    for (int64_t i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = r[i];
        if (v > best || (v == best && (int)i < bi)) {
            best = v;
            bi = (int)i;
        }
    }
    const int tid = (int)threadIdx.x;
    sv[tid] = best;
    si[tid] = bi;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            const float v2 = sv[tid + s];
            const int i2 = si[tid + s];
            if (v2 > sv[tid] || (v2 == sv[tid] && i2 < si[tid])) {
                sv[tid] = v2;
                si[tid] = i2;
            }
        }
        __syncthreads();
    }
    if (tid == 0) out[row] = si[0];
}

// Copies one layer's hidden rows x[nt][embd] into the fixed taps buffer [row][n_taps * embd] at `slot`.
__global__ void write_taps_kernel(const float* __restrict__ x, float* __restrict__ taps, int nt, int embd, int tap_row,
                                  int slot) {
    const int t = (int)blockIdx.x;
    if (t >= nt) return;
    const float* src = x + (size_t)t * (size_t)embd;
    float* dst = taps + (size_t)t * (size_t)tap_row + (size_t)slot * (size_t)embd;
    for (int i = (int)threadIdx.x; i < embd; i += (int)blockDim.x) dst[i] = src[i];
}

__global__ void probe_kernel(float* out) { *out = 1.0f; }

int ilaunch_dim(int64_t n) { return (int)std::min<int64_t>((n + 255) / 256, 65535); }

// Device float allocation with the runtime's error check; shared by the Runner stages below.
float* alloc_device_f32(size_t n) {
    float* p = nullptr;
    cuda_check(cudaMalloc(&p, n * sizeof(float)), "cudaMalloc activation");
    return p;
}

// ---------------------------------------------------------------------------------------------------------
// Device data
// ---------------------------------------------------------------------------------------------------------
struct DMat {
    uint8_t* d = nullptr;
    uint32_t type = 0;
    int64_t k = 0, n = 0;
    size_t row_bytes = 0;
};

struct DLayer {
    float* attn_norm = nullptr;
    float* ffn_norm = nullptr;
    float* post_attention_norm = nullptr;
    float* post_ffw_norm = nullptr;
    float* q_norm = nullptr;
    float* k_norm = nullptr;
    DMat wq, wk, wv, wgate, wo;
    DMat ffn_gate, ffn_up, ffn_down;
    bool sliding = true;
    float* k_cache = nullptr;
    float* v_cache = nullptr;
    size_t kv_cap = 0;  // positions
};

class Runner final : public GpuRunner {
public:
    explicit Runner(const ModelView& v, int device = 0, int layer_begin = 0, int layer_end = -1,
                    bool load_embed = true, bool load_head = true)
        : view_(v),
          device_(device),
          layer_begin_(layer_begin),
          layer_end_(layer_end < 0 ? v.n_layers : layer_end),
          has_embed_(load_embed),
          has_head_(load_head) {
        use_device();
        cudaDeviceProp prop{};
        cuda_check(cudaGetDeviceProperties(&prop, device_), "cudaGetDeviceProperties");
        dev_name_ = prop.name;
#if defined(STRATA_HIP_GFX906) || defined(__HIP_PLATFORM_AMD__)
        if (prop.gcnArchName[0]) {
            dev_name_ += " (";
            dev_name_ += prop.gcnArchName;
            dev_name_ += ")";
        }
#endif
        probe_d_ = alloc_f32(1);

        tok_d_ = alloc_i32(32);
        if (has_embed_) upload_mat(view_.token_embd, embd_, false);
        if (has_head_) {
            upload_mat(view_.output, output_, false);
            output_norm_ = upload_f32(view_.output_norm, view_.n_embd);
        }

        const int nstage = layer_end_ - layer_begin_;
        layers_.resize((size_t)nstage);
        for (int li = 0; li < nstage; ++li) {
            const int l = layer_begin_ + li;
            const LayerView& src = view_.layers[l];
            DLayer& L = layers_[(size_t)li];
            L.attn_norm = upload_f32(src.attn_norm, view_.n_embd);
            L.ffn_norm = upload_f32(src.ffn_norm, view_.n_embd);
            L.post_attention_norm = upload_f32(src.post_attention_norm, view_.n_embd);
            L.post_ffw_norm = upload_f32(src.post_ffw_norm, view_.n_embd);
            L.q_norm = upload_f32(src.q_norm, view_.head_dim);
            L.k_norm = upload_f32(src.k_norm, view_.head_dim);
            upload_mat(src.wq, L.wq, true);
            upload_mat(src.wk, L.wk, true);
            upload_mat(src.wv, L.wv, true);
            upload_mat(src.wgate, L.wgate, true);
            upload_mat(src.wo, L.wo, true);
            upload_mat(src.ffn_gate, L.ffn_gate, true);
            upload_mat(src.ffn_up, L.ffn_up, true);
            upload_mat(src.ffn_down, L.ffn_down, true);
            L.sliding = src.sliding;
        }

        const int max_batch = 32;
        const size_t embd = (size_t)max_batch * view_.n_embd;
        const size_t qd = (size_t)max_batch * view_.n_head * view_.head_dim;
        const size_t kvd = (size_t)max_batch * view_.n_head_kv * view_.head_dim;
        const size_t ffd = (size_t)max_batch * view_.n_ff;
        x_ = alloc_f32(embd);
        h_ = alloc_f32(embd);
        h2_ = alloc_f32(embd);
        o_ = alloc_f32(embd);
        fd_ = alloc_f32(embd);
        q_ = alloc_f32(qd);
        k_ = alloc_f32(kvd);
        v_ = alloc_f32(kvd);
        attn_ = alloc_f32(qd);
        gate_ = alloc_f32(qd);
        fg_ = alloc_f32(ffd);
        fu_ = alloc_f32(ffd);
        ffn_ = alloc_f32(ffd);
        final_h_ = alloc_f32((size_t)max_batch * view_.n_embd);
        cuda_check(cudaMalloc(&scratch_h_, (size_t)max_batch * 19968 * sizeof(__half)), "cudaMalloc f16 scratch");
        const int64_t max_k = std::max<int64_t>(view_.n_embd, std::max<int64_t>(view_.n_ff, (int64_t)view_.n_head * view_.head_dim));
        cuda_check(cudaMalloc(&xq_, (size_t)max_batch * (size_t)max_k), "cudaMalloc int8 x scratch");
        cuda_check(cudaMalloc(&xi_, (size_t)max_batch * (size_t)(max_k / 16) * sizeof(float2)),
                   "cudaMalloc x summary");
        if (has_head_) {
            logits_d_ = alloc_f32((size_t)view_.n_vocab);
            logits_multi_d_ = alloc_f32((size_t)max_batch * (size_t)view_.n_vocab);
            argmax_d_ = alloc_i32((size_t)max_batch);
        }
        logits_.assign((size_t)view_.n_vocab, 0.0f);

        // Probe: run one kernel and sync.  Catches a missing gfx code object before the first token.
        probe_kernel<<<1, 1>>>(probe_d_);
        cuda_check(cudaGetLastError(), "probe kernel");
        cuda_check(cudaDeviceSynchronize(), "probe sync");
    }

    ~Runner() override {
        (void)cudaSetDevice(device_);
        const cudaError_t sync_err = cudaDeviceSynchronize();
        (void)sync_err;
        auto fr = [](auto*& p) {
            if (p) {
                (void)cudaFree(p);
                p = nullptr;
            }
        };
        fr(tok_d_);
        fr(probe_d_);
        fr(output_norm_);
        free_mat(embd_);
        free_mat(output_);
        for (auto& L : layers_) {
            fr(L.attn_norm);
            fr(L.ffn_norm);
            fr(L.post_attention_norm);
            fr(L.post_ffw_norm);
            fr(L.q_norm);
            fr(L.k_norm);
            free_mat(L.wq);
            free_mat(L.wk);
            free_mat(L.wv);
            free_mat(L.wgate);
            free_mat(L.wo);
            free_mat(L.ffn_gate);
            free_mat(L.ffn_up);
            free_mat(L.ffn_down);
            fr(L.k_cache);
            fr(L.v_cache);
        }
        fr(x_);
        fr(h_);
        fr(h2_);
        fr(o_);
        fr(fd_);
        fr(q_);
        fr(k_);
        fr(v_);
        fr(attn_);
        fr(gate_);
        fr(fg_);
        fr(fu_);
        fr(ffn_);
        fr(final_h_);
        if (scratch_h_) {
            (void)cudaFree(scratch_h_);
            scratch_h_ = nullptr;
        }
        if (xq_) {
            (void)cudaFree(xq_);
            xq_ = nullptr;
        }
        if (xi_) {
            (void)cudaFree(xi_);
            xi_ = nullptr;
        }
        fr(logits_d_);
        fr(logits_multi_d_);
        fr(argmax_d_);
        fr(taps_);
    }

    void reset() override { use_device(); }

    bool set_taps(const int* layers, int n, std::string* err) override {
        use_device();
        tap_slot_.assign(layers_.size(), -1);
        tap_layers_.clear();
        if (n <= 0 || layers == nullptr) {
            if (taps_) {
                (void)cudaDeviceSynchronize();
                (void)cudaFree(taps_);
                taps_ = nullptr;
            }
            n_taps_ = 0;
            tap_row_ = 0;
            return true;
        }
        std::vector<int> slot((size_t)view_.n_layers, -1);
        for (int i = 0; i < n; ++i) {
            const int l = layers[i];
            if (l < 0 || l >= view_.n_layers) {
                if (err) *err = "muse-gpu: taps layer out of range";
                return false;
            }
            if (slot[(size_t)l] >= 0) {
                if (err) *err = "muse-gpu: duplicate taps layer";
                return false;
            }
            slot[(size_t)l] = i;
        }
        std::vector<int> glist;
        int nl = 0;
        for (int li = 0; li < (int)layers_.size(); ++li) {
            const int l = layer_begin_ + li;
            if (slot[(size_t)l] >= 0) {
                tap_slot_[(size_t)li] = nl++;
                glist.push_back(l);
            }
        }
        const int max_batch = 32;
        const size_t row = (size_t)nl * (size_t)view_.n_embd;
        if (taps_ == nullptr || tap_row_ != row) {
            if (taps_) {
                (void)cudaDeviceSynchronize();
                (void)cudaFree(taps_);
                taps_ = nullptr;
            }
            if (nl > 0) taps_ = alloc_f32((size_t)max_batch * row);
        }
        tap_layers_ = std::move(glist);
        tap_row_ = row;
        n_taps_ = nl;
        return true;
    }

    const float* taps_device() const override { return taps_; }

    void copy_taps_row(int dst_row, int src_row) override {
        if (!taps_ || tap_row_ == 0) return;
        use_device();
        cuda_check(cudaMemcpy(taps_ + (size_t)dst_row * tap_row_, taps_ + (size_t)src_row * tap_row_,
                              tap_row_ * sizeof(float), cudaMemcpyDeviceToDevice),
                   "copy taps row");
    }

    const void* output_weights_device() const override { return output_.d; }
    int output_weight_type() const override { return (int)output_.type; }

    void embed_dev(const int32_t* tokens_dev, int n, float* out, void* stream) override {
        use_device();
        if (!has_embed_) load_embed_now();
        const cudaStream_t cs = (cudaStream_t)stream;
        embed_kernel<<<n, 256, 0, cs>>>(embd_.d, embd_.type, embd_.row_bytes, view_.n_embd, tokens_dev, out);
        // Muse applies a weightless RMSNorm to the token embeddings before layer 0 (as its forward does).
        rmsnorm_kernel<<<n, 256, 0, cs>>>(out, nullptr, view_.n_embd, view_.rms_eps, out);
    }

    bool prepare_draft(std::string* err) override {
        (void)err;
        use_device();
        if (!has_embed_) load_embed_now();
        return true;
    }

    int draft_device() const override { return device_; }

    void sync() override {
        use_device();
        cuda_check(cudaStreamSynchronize(0), "stream sync");
    }

    int device() const { return device_; }
    float* hidden_buffer() { return x_; }
    int local_tap_count() const { return n_taps_; }
    size_t local_tap_row() const { return tap_row_; }
    const std::vector<int>& local_tap_layers() const { return tap_layers_; }
    const float* local_taps_device() const { return taps_; }

    void stage_embed(const int32_t* tokens, int nt) {
        use_device();
        if (!has_embed_) load_embed_now();
        const int embd = view_.n_embd;
        cuda_check(cudaMemcpy(tok_d_, tokens, (size_t)nt * 4, cudaMemcpyHostToDevice), "copy tokens");
        embed_kernel<<<nt, 256>>>(embd_.d, embd_.type, embd_.row_bytes, embd, tok_d_, x_);
        rmsnorm_kernel<<<nt, 256>>>(x_, nullptr, embd, view_.rms_eps, x_);
    }

    void stage_head_logits_last(int nt) {
        use_device();
        const int embd = view_.n_embd;
        const float eps = view_.rms_eps;
        const int64_t nv = view_.n_vocab;
        const float* last = x_ + (size_t)(nt - 1) * (size_t)embd;
        rmsnorm_kernel<<<1, 256>>>(last, output_norm_, embd, eps, final_h_);
        launch_matmul(output_.d, output_.type, output_.k, output_.n, output_.row_bytes, final_h_, 1, embd,
                      logits_d_, (int)nv, scratch_h_, xq_, xi_);
        logits_finalize_kernel<<<ilaunch_dim(nv), 256>>>(logits_d_, nv, view_.logit_scale, view_.softcap);
        cuda_check(cudaMemcpy(logits_.data(), logits_d_, (size_t)nv * 4, cudaMemcpyDeviceToHost), "copy logits");
    }

    void stage_verify_head(int nt, int32_t* out_tokens, bool want_logits) {
        use_device();
        const int embd = view_.n_embd;
        const float eps = view_.rms_eps;
        const int64_t nv = view_.n_vocab;
        rmsnorm_kernel<<<nt, 256>>>(x_, output_norm_, embd, eps, final_h_);
        if (nt == 1) {
            launch_matmul(output_.d, output_.type, output_.k, output_.n, output_.row_bytes, final_h_, 1, embd,
                          logits_d_, (int)nv, scratch_h_, xq_, xi_);
            logits_finalize_kernel<<<ilaunch_dim(nv), 256>>>(logits_d_, nv, view_.logit_scale, view_.softcap);
            argmax_rows_kernel<<<1, 256>>>(logits_d_, nv, argmax_d_);
            if (want_logits)
                cuda_check(cudaMemcpy(logits_.data(), logits_d_, (size_t)nv * 4, cudaMemcpyDeviceToHost),
                           "copy logits");
            cuda_check(cudaMemcpy(out_tokens, argmax_d_, 4, cudaMemcpyDeviceToHost), "copy argmax");
            return;
        }
        const bool sdot = nt <= 16 && (embd % 256) == 0;
        launch_matmul(output_.d, output_.type, output_.k, output_.n, output_.row_bytes, final_h_, nt, embd,
                      logits_multi_d_, (int)nv, scratch_h_, xq_, xi_, false, sdot);
        logits_finalize_kernel<<<ilaunch_dim((int64_t)nt * nv), 256>>>(logits_multi_d_, (int64_t)nt * nv,
                                                                       view_.logit_scale, view_.softcap);
        argmax_rows_kernel<<<nt, 256>>>(logits_multi_d_, nv, argmax_d_);
        if (want_logits)
            cuda_check(cudaMemcpy(logits_.data(), logits_multi_d_ + (size_t)(nt - 1) * (size_t)nv,
                                  (size_t)nv * 4, cudaMemcpyDeviceToHost),
                       "copy logits");
        cuda_check(cudaMemcpy(out_tokens, argmax_d_, (size_t)nt * 4, cudaMemcpyDeviceToHost), "copy argmax");
    }

    void forward(const int32_t* tokens, int nt, int pos, bool want_logits) override {
        stage_embed(tokens, nt);
        stage_layers(nt, pos, false);
        if (want_logits) stage_head_logits_last(nt);
    }

    void verify(const int32_t* tokens, int nt, int pos, int32_t* out_tokens, bool want_logits) override {
        stage_embed(tokens, nt);
        const bool sdot = nt >= 2 && nt <= 16 && (view_.n_embd % 256) == 0;
        stage_layers(nt, pos, sdot);
        stage_verify_head(nt, out_tokens, want_logits);
    }

    void stage_layers(int nt, int pos, bool sdot_multi = false) {
        use_device();
        const int embd = view_.n_embd, ff = view_.n_ff, nh = view_.n_head, nkv = view_.n_head_kv, hd = view_.head_dim;
        const int q_dim = nh * hd, kv_dim = nkv * hd;
        const float eps = view_.rms_eps;
        const int nstage = (int)layers_.size();
        for (int li = 0; li < nstage; ++li) {
            DLayer& L = layers_[(size_t)li];
            ensure_kv(L, (size_t)pos + nt);

            rmsnorm_kernel<<<nt, 256>>>(x_, L.attn_norm, embd, eps, h_);
            // wq/wk/wv/wgate share h_: quantize/cvt the activation once for the group.
            const bool h_prep = (embd % 256) == 0;
            if (h_prep) {
                if (sdot_multi) {
                    launch_quantize_multi(h_, xq_, xi_, embd, embd, nt);
                } else if (nt == 1) {
                    const unsigned qgrid = (unsigned)((embd + 255) / 256);
                    quantize_x_kernel<<<qgrid, 256>>>(h_, xq_, xi_, embd);
                } else {
                    const int pad = (nt <= 8) ? 8 : (nt <= 16) ? 16 : 32;
                    dim3 cgrid((unsigned)((embd + 255) / 256), (unsigned)pad);
                    convert_f16_kernel<<<cgrid, 256>>>(h_, scratch_h_, embd, embd, embd, nt, pad);
                }
            }
            launch_matmul(L.wq.d, L.wq.type, L.wq.k, L.wq.n, L.wq.row_bytes, h_, nt, embd, q_, q_dim, scratch_h_, xq_, xi_, h_prep, sdot_multi);
            launch_matmul(L.wk.d, L.wk.type, L.wk.k, L.wk.n, L.wk.row_bytes, h_, nt, embd, k_, kv_dim, scratch_h_, xq_, xi_, h_prep, sdot_multi);
            launch_matmul(L.wv.d, L.wv.type, L.wv.k, L.wv.n, L.wv.row_bytes, h_, nt, embd, v_, kv_dim, scratch_h_, xq_, xi_, h_prep, sdot_multi);
            launch_matmul(L.wgate.d, L.wgate.type, L.wgate.k, L.wgate.n, L.wgate.row_bytes, h_, nt, embd, gate_,
                          q_dim, scratch_h_, xq_, xi_, h_prep, sdot_multi);

            const int slide = L.sliding ? 1 : 0;
            q_prep_kernel<<<nt * nh, hd, (size_t)2 * hd * sizeof(float)>>>(
                q_, L.q_norm, eps, nt, pos, nh, hd, view_.rope_base, slide);
            kv_prep_kernel<<<nt * nkv, hd, (size_t)2 * hd * sizeof(float)>>>(
                k_, v_, L.k_cache, L.v_cache, L.k_norm, eps, nt, pos, nkv, hd, view_.rope_base, slide);
            if (hd == 128)
                attention_kernel128<<<nt * nh, 128>>>(q_, L.k_cache, L.v_cache, gate_, attn_, pos, nh, nkv, kv_dim,
                                                      view_.swa, slide);
            else
                attention_kernel<<<nt * nh, hd, (size_t)(hd + ATTN_CHUNK) * sizeof(float)>>>(
                    q_, L.k_cache, L.v_cache, gate_, attn_, pos, nh, nkv, hd, kv_dim, view_.swa, slide);

            launch_matmul(L.wo.d, L.wo.type, L.wo.k, L.wo.n, L.wo.row_bytes, attn_, nt, q_dim, o_, embd, scratch_h_, xq_, xi_, false, sdot_multi);
            rmsnorm_add_kernel<<<nt, 256>>>(o_, L.post_attention_norm, embd, 1e-8f, x_);

            rmsnorm_kernel<<<nt, 256>>>(x_, L.ffn_norm, embd, eps, h2_);
            // ffn_gate/ffn_up share h2_: quantize/cvt the activation once for both.
            if (h_prep) {
                if (sdot_multi) {
                    launch_quantize_multi(h2_, xq_, xi_, embd, embd, nt);
                } else if (nt == 1) {
                    const unsigned qgrid = (unsigned)((embd + 255) / 256);
                    quantize_x_kernel<<<qgrid, 256>>>(h2_, xq_, xi_, embd);
                } else {
                    const int pad = (nt <= 8) ? 8 : (nt <= 16) ? 16 : 32;
                    dim3 cgrid((unsigned)((embd + 255) / 256), (unsigned)pad);
                    convert_f16_kernel<<<cgrid, 256>>>(h2_, scratch_h_, embd, embd, embd, nt, pad);
                }
            }
            launch_matmul(L.ffn_gate.d, L.ffn_gate.type, L.ffn_gate.k, L.ffn_gate.n, L.ffn_gate.row_bytes, h2_, nt,
                          embd, fg_, ff, scratch_h_, xq_, xi_, h_prep, sdot_multi);
            launch_matmul(L.ffn_up.d, L.ffn_up.type, L.ffn_up.k, L.ffn_up.n, L.ffn_up.row_bytes, h2_, nt, embd, fu_,
                          ff, scratch_h_, xq_, xi_, h_prep, sdot_multi);
            silu_mul_kernel<<<ilaunch_dim((int64_t)nt * ff), 256>>>(fg_, fu_, ffn_, (int64_t)nt * ff);
            launch_matmul(L.ffn_down.d, L.ffn_down.type, L.ffn_down.k, L.ffn_down.n, L.ffn_down.row_bytes, ffn_, nt,
                          ff, fd_, embd, scratch_h_, xq_, xi_, false, sdot_multi);
            rmsnorm_add_kernel<<<nt, 256>>>(fd_, L.post_ffw_norm, embd, 1e-8f, x_);
            if (taps_ != nullptr && !tap_slot_.empty()) {
                const int slot = tap_slot_[(size_t)li];
                if (slot >= 0)
                    write_taps_kernel<<<nt, 256>>>(x_, taps_, nt, embd, (int)tap_row_, slot);
            }
        }
    }

    const std::vector<float>& logits() const override { return logits_; }
    const std::string& device_name() const override { return dev_name_; }

private:
    void use_device() const { cuda_check(cudaSetDevice(device_), "cudaSetDevice"); }
    void load_embed_now() {
        use_device();
        if (!has_embed_) {
            upload_mat(view_.token_embd, embd_, false);
            has_embed_ = true;
        }
    }

    float* alloc_f32(size_t n) {
        float* p = nullptr;
        cuda_check(cudaMalloc(&p, n * sizeof(float)), "cudaMalloc activation");
        return p;
    }
    int32_t* alloc_i32(size_t n) {
        int32_t* p = nullptr;
        cuda_check(cudaMalloc(&p, n * sizeof(int32_t)), "cudaMalloc tokens");
        return p;
    }
    float* upload_f32(const float* src, int64_t n) {
        float* d = alloc_f32((size_t)n);
        cuda_check(cudaMemcpy(d, src, (size_t)n * sizeof(float), cudaMemcpyHostToDevice), "copy f32 vector");
        return d;
    }
    void upload_mat(const MatView& m, DMat& d, bool is_layer) {
        (void)is_layer;
        if (!m.data) throw std::runtime_error("muse-gpu: null weight matrix");
        const size_t bytes = (size_t)m.n * m.row_bytes;
        uint8_t* p = nullptr;
        cuda_check(cudaMalloc(&p, bytes), "cudaMalloc weight");
        cuda_check(cudaMemcpy(p, m.data, bytes, cudaMemcpyHostToDevice), "copy weight");
        d.d = p;
        d.type = m.type;
        d.k = m.k;
        d.n = m.n;
        d.row_bytes = m.row_bytes;
    }
    static void free_mat(DMat& m) {
        if (m.d) {
            (void)cudaFree(m.d);
            m.d = nullptr;
        }
    }
    void ensure_kv(DLayer& L, size_t need) {
        if (need <= L.kv_cap) return;
        size_t cap = std::max<size_t>(need, std::min<size_t>((size_t)view_.ctx, std::max<size_t>(2048, L.kv_cap * 2)));
        const size_t kv_dim = (size_t)view_.n_head_kv * view_.head_dim;
        float *nk = nullptr, *nv = nullptr;
        cuda_check(cudaMalloc(&nk, cap * kv_dim * sizeof(float)), "cudaMalloc k cache");
        cuda_check(cudaMalloc(&nv, cap * kv_dim * sizeof(float)), "cudaMalloc v cache");
        if (L.k_cache && L.kv_cap > 0) {
            cuda_check(cudaMemcpy(nk, L.k_cache, L.kv_cap * kv_dim * sizeof(float), cudaMemcpyDeviceToDevice),
                      "copy k cache");
            cuda_check(cudaMemcpy(nv, L.v_cache, L.kv_cap * kv_dim * sizeof(float), cudaMemcpyDeviceToDevice),
                      "copy v cache");
            (void)cudaFree(L.k_cache);
            (void)cudaFree(L.v_cache);
        }
        L.k_cache = nk;
        L.v_cache = nv;
        L.kv_cap = cap;
    }

    ModelView view_;
    int device_ = 0;
    int layer_begin_ = 0;
    int layer_end_ = 0;
    bool has_embed_ = true;
    bool has_head_ = true;
    std::string dev_name_;
    DMat embd_, output_;
    float* output_norm_ = nullptr;
    std::vector<DLayer> layers_;
    float *x_ = nullptr, *h_ = nullptr, *h2_ = nullptr, *o_ = nullptr, *fd_ = nullptr;
    float *q_ = nullptr, *k_ = nullptr, *v_ = nullptr, *attn_ = nullptr, *gate_ = nullptr;
    float *fg_ = nullptr, *fu_ = nullptr, *ffn_ = nullptr, *final_h_ = nullptr, *logits_d_ = nullptr;
    __half* scratch_h_ = nullptr;
    int8_t* xq_ = nullptr;
    float2* xi_ = nullptr;
    int32_t* tok_d_ = nullptr;
    float* probe_d_ = nullptr;
    float* logits_multi_d_ = nullptr;
    int32_t* argmax_d_ = nullptr;
    float* taps_ = nullptr;
    std::vector<int> tap_layers_;
    std::vector<int> tap_slot_;
    int n_taps_ = 0;
    size_t tap_row_ = 0;
    std::vector<float> logits_;
};

// Layer split across devices: stage 0 embeds and runs layers [0, K1), later stages run [K_i, K_i+1) on
// their own device and the last stage runs the output head (and hosts the DFlash2 drafter).  The hidden
// state of the batch rows crosses stages through host memory; the last stage reads every stage's captured
// taps from its own copy of the fixed taps buffer.  Works with several devices of one backend; a single
// device index for every stage runs the same code path for a bit-exact split check.
class SplitRunner final : public GpuRunner {
public:
    SplitRunner(const ModelView& v, const std::vector<int>& split_at, const std::vector<int>& devs) : view_(v) {
        const int ns = (int)split_at.size() + 1;
        if ((int)devs.size() != ns) throw std::runtime_error("muse-gpu: split device count does not match layer split");
        std::vector<int> beg((size_t)ns), end((size_t)ns);
        for (int i = 0; i < ns; ++i) {
            beg[(size_t)i] = i == 0 ? 0 : split_at[(size_t)i - 1];
            end[(size_t)i] = i == ns - 1 ? v.n_layers : split_at[(size_t)i];
            if (beg[(size_t)i] < 0 || end[(size_t)i] <= beg[(size_t)i] || end[(size_t)i] > v.n_layers)
                throw std::runtime_error("muse-gpu: layer split boundaries must rise inside the layer count");
        }
        stages_.reserve((size_t)ns);
        for (int i = 0; i < ns; ++i)
            stages_.emplace_back(new Runner(v, devs[(size_t)i], beg[(size_t)i], end[(size_t)i], i == 0, i == ns - 1));
        last_dev_ = devs.back();
        host_.resize((size_t)32 * (size_t)v.n_embd);
        std::string dn;
        for (int i = 0; i < ns; ++i) {
            if (i) dn += " + ";
            dn += stages_[(size_t)i]->device_name() + " layers " + std::to_string(beg[(size_t)i]) + "-" +
                  std::to_string(end[(size_t)i] - 1);
        }
        dev_name_ = dn;
    }

    ~SplitRunner() override { free_gtaps(); }

    void reset() override {
        for (auto& s : stages_) s->reset();
    }

    bool set_taps(const int* layers, int n, std::string* err) override {
        if (n <= 0 || layers == nullptr) {
            for (auto& s : stages_)
                if (!s->set_taps(nullptr, 0, err)) return false;
            free_gtaps();
            gtaps_n_ = 0;
            gtaps_row_ = 0;
            tap_map_.clear();
            return true;
        }
        std::vector<int> slot((size_t)view_.n_layers, -1);
        for (int i = 0; i < n; ++i) {
            const int l = layers[i];
            if (l < 0 || l >= view_.n_layers) {
                if (err) *err = "muse-gpu: taps layer out of range";
                return false;
            }
            if (slot[(size_t)l] >= 0) {
                if (err) *err = "muse-gpu: duplicate taps layer";
                return false;
            }
            slot[(size_t)l] = i;
        }
        for (auto& s : stages_)
            if (!s->set_taps(layers, n, err)) return false;
        const size_t row = (size_t)n * (size_t)view_.n_embd;
        if (gtaps_ == nullptr || gtaps_row_ != row) {
            free_gtaps();
            cuda_check(cudaSetDevice(last_dev_), "cudaSetDevice");
            gtaps_ = alloc_device_f32((size_t)32 * row);
            gtaps_row_ = row;
        }
        gtaps_n_ = n;
        tap_map_.assign(stages_.size(), {});
        for (size_t si = 0; si < stages_.size(); ++si) {
            const auto& gl = stages_[si]->local_tap_layers();
            for (size_t li = 0; li < gl.size(); ++li)
                tap_map_[si].push_back({slot[(size_t)gl[li]], (int)li});
        }
        return true;
    }

    const float* taps_device() const override { return gtaps_; }

    void copy_taps_row(int dst_row, int src_row) override {
        if (!gtaps_ || gtaps_row_ == 0) return;
        cuda_check(cudaSetDevice(last_dev_), "cudaSetDevice");
        cuda_check(cudaMemcpy(gtaps_ + (size_t)dst_row * gtaps_row_, gtaps_ + (size_t)src_row * gtaps_row_,
                              gtaps_row_ * sizeof(float), cudaMemcpyDeviceToDevice),
                   "copy taps row");
    }

    const void* output_weights_device() const override { return stages_.back()->output_weights_device(); }
    int output_weight_type() const override { return stages_.back()->output_weight_type(); }
    int draft_device() const override { return last_dev_; }
    bool prepare_draft(std::string* err) override { return stages_.back()->prepare_draft(err); }
    void embed_dev(const int32_t* tokens_dev, int n, float* out, void* stream) override {
        stages_.back()->embed_dev(tokens_dev, n, out, stream);
    }

    void sync() override {
        for (auto& s : stages_) s->sync();
    }

    void forward(const int32_t* tokens, int nt, int pos, bool want_logits) override {
        run_stages(tokens, nt, pos, false, nullptr, want_logits);
    }

    void verify(const int32_t* tokens, int nt, int pos, int32_t* out_tokens, bool want_logits) override {
        run_stages(tokens, nt, pos, true, out_tokens, want_logits);
    }

    const std::vector<float>& logits() const override { return stages_.back()->logits(); }
    const std::string& device_name() const override { return dev_name_; }

private:
    void free_gtaps() {
        if (gtaps_) {
            (void)cudaSetDevice(last_dev_);
            (void)cudaDeviceSynchronize();
            (void)cudaFree(gtaps_);
            gtaps_ = nullptr;
        }
    }
    void handoff(Runner& from, Runner& to, int nt) {
        const size_t bytes = (size_t)nt * (size_t)view_.n_embd * sizeof(float);
        cuda_check(cudaSetDevice(from.device()), "cudaSetDevice");
        cuda_check(cudaMemcpy(host_.data(), from.hidden_buffer(), bytes, cudaMemcpyDeviceToHost), "handoff to host");
        cuda_check(cudaSetDevice(to.device()), "cudaSetDevice");
        cuda_check(cudaMemcpy(to.hidden_buffer(), host_.data(), bytes, cudaMemcpyHostToDevice), "handoff from host");
    }
    void collect_taps(int si, int nt) {
        if (!gtaps_ || gtaps_n_ <= 0 || tap_map_.empty()) return;
        Runner& st = *stages_[(size_t)si];
        const int lt = st.local_tap_count();
        if (lt <= 0) return;
        const int embd = view_.n_embd;
        const size_t lrow = st.local_tap_row();
        if (st.device() == last_dev_) {
            cuda_check(cudaSetDevice(last_dev_), "cudaSetDevice");
            for (const auto& pr : tap_map_[(size_t)si]) {
                const float* src = st.local_taps_device() + (size_t)pr.second * (size_t)embd;
                float* dst = gtaps_ + (size_t)pr.first * (size_t)embd;
                cuda_check(cudaMemcpy2DAsync(dst, gtaps_row_ * sizeof(float), src, lrow * sizeof(float),
                                             (size_t)embd * sizeof(float), (size_t)nt, cudaMemcpyDeviceToDevice, 0),
                           "taps copy");
            }
            return;
        }
        std::vector<float> tmp((size_t)nt * (size_t)embd);
        for (const auto& pr : tap_map_[(size_t)si]) {
            const float* src = st.local_taps_device() + (size_t)pr.second * (size_t)embd;
            cuda_check(cudaSetDevice(st.device()), "cudaSetDevice");
            cuda_check(cudaMemcpy2D(tmp.data(), (size_t)embd * sizeof(float), src, lrow * sizeof(float),
                                    (size_t)embd * sizeof(float), (size_t)nt, cudaMemcpyDeviceToHost),
                       "taps to host");
            cuda_check(cudaSetDevice(last_dev_), "cudaSetDevice");
            float* dst = gtaps_ + (size_t)pr.first * (size_t)embd;
            cuda_check(cudaMemcpy2D(dst, gtaps_row_ * sizeof(float), tmp.data(), (size_t)embd * sizeof(float),
                                    (size_t)embd * sizeof(float), (size_t)nt, cudaMemcpyHostToDevice),
                       "taps from host");
        }
    }
    void run_stages(const int32_t* tokens, int nt, int pos, bool verify_mode, int32_t* out_tokens, bool want_logits) {
        const int nst = (int)stages_.size();
        stages_[0]->stage_embed(tokens, nt);
        const bool sdot = verify_mode && nt >= 2 && nt <= 16 && (view_.n_embd % 256) == 0;
        for (int i = 0; i < nst; ++i) {
            stages_[(size_t)i]->stage_layers(nt, pos, sdot);
            collect_taps(i, nt);
            if (i + 1 < nst) handoff(*stages_[(size_t)i], *stages_[(size_t)(i + 1)], nt);
        }
        if (verify_mode)
            stages_.back()->stage_verify_head(nt, out_tokens, want_logits);
        else if (want_logits)
            stages_.back()->stage_head_logits_last(nt);
    }

    ModelView view_;
    std::vector<std::unique_ptr<Runner>> stages_;
    int last_dev_ = 0;
    float* gtaps_ = nullptr;
    int gtaps_n_ = 0;
    size_t gtaps_row_ = 0;
    std::vector<std::vector<std::pair<int, int>>> tap_map_;
    std::vector<float> host_;
    std::string dev_name_;
};

// Cross-backend layer split: this process runs embed + layers [0, K) + head + drafter on its own GPU
// backend; a child process of the other backend runs layers [K, n_layers) on its GPU.  Hidden rows and
// taps cross through one POSIX shared-memory region with atomic sequence counters (the same process-level
// handoff as Qwen4's CUDA+HIP helper, since one process cannot link both GPU runtimes).
class PeerRunner final : public GpuRunner {
public:
    PeerRunner(const ModelView& v, int split_at, const std::string& peer_bin, const std::string& peer_model)
        : view_(v), split_(split_at), n_embd_(v.n_embd), n_layers_(v.n_layers) {
#if defined(__linux__)
        if (split_ <= 0 || split_ >= n_layers_)
            throw std::runtime_error("muse-gpu: --stage-peer needs --layer-split K with 0 < K < layers");
        if (peer_bin.empty()) throw std::runtime_error("muse-gpu: empty stage peer binary");
        if (peer_model.empty()) throw std::runtime_error("muse-gpu: empty stage peer model path");
        static std::atomic<uint32_t> counter{0};
        shm_name_ = "/strata-muse-stage-" + std::to_string((long)getpid()) + "-" +
                    std::to_string(++counter);
        shm_fd_ = shm_open(shm_name_.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
        if (shm_fd_ < 0) throw std::runtime_error(std::string("muse-gpu: shm_open: ") + std::strerror(errno));
        shm_size_ = stage_ipc::shm_bytes(n_embd_);
        if (ftruncate(shm_fd_, (off_t)shm_size_) != 0) {
            const std::string msg = std::string("muse-gpu: ftruncate shm: ") + std::strerror(errno);
            cleanup();
            throw std::runtime_error(msg);
        }
        void* p = mmap(nullptr, shm_size_, PROT_READ | PROT_WRITE, MAP_SHARED, shm_fd_, 0);
        if (p == MAP_FAILED) {
            const std::string msg = std::string("muse-gpu: mmap shm: ") + std::strerror(errno);
            cleanup();
            throw std::runtime_error(msg);
        }
        shm_map_ = p;
        hdr_ = reinterpret_cast<stage_ipc::Header*>(shm_map_);
        std::memset(shm_map_, 0, sizeof(stage_ipc::Header));
        hdr_->magic = stage_ipc::kMagic;
        hdr_->version = stage_ipc::kVersion;
        hdr_->cmd_seq.store(0, std::memory_order_relaxed);
        hdr_->done_seq.store(0, std::memory_order_relaxed);
        hdr_->cmd.store(stage_ipc::kCmdNone, std::memory_order_relaxed);
        hdr_->status.store(0, std::memory_order_relaxed);
        hdr_->ready.store(0, std::memory_order_relaxed);
        hdr_->n_layers = n_layers_;
        hdr_->n_embd = n_embd_;
        hdr_->n_ff = v.n_ff;
        hdr_->n_head = v.n_head;
        hdr_->n_head_kv = v.n_head_kv;
        hdr_->head_dim = v.head_dim;
        hdr_->context = v.ctx;
        hdr_->layer_begin = split_;
        hdr_->layer_end = n_layers_;
        shm_hidden_ = stage_ipc::hidden_ptr(hdr_);
        shm_taps_ = stage_ipc::taps_ptr(hdr_, n_embd_);

        std::vector<std::string> args = {
            peer_bin, "--stage-server", "--model", peer_model, "--shm", shm_name_,
            "--layer-begin", std::to_string(split_), "--layer-end", std::to_string(n_layers_),
            "--context", std::to_string(v.ctx), "--device", "gpu"};
        std::vector<char*> argv;
        argv.reserve(args.size() + 1);
        for (auto& a : args) argv.push_back(a.data());
        argv.push_back(nullptr);
        const int rc = posix_spawnp(&peer_pid_, args[0].c_str(), nullptr, nullptr, argv.data(), environ);
        if (rc != 0) {
            const std::string msg = std::string("muse-gpu: spawn stage peer ") + peer_bin + ": " + std::strerror(rc);
            cleanup();
            throw std::runtime_error(msg);
        }
        try {
            local_ = std::make_unique<Runner>(view_, 0, 0, split_, true, true);
            wait_ready(peer_bin);
        } catch (...) {
            shutdown();
            throw;
        }
        dev_name_ = local_->device_name() + " + peer " + std::string(hdr_->dev_name) + " (layers " +
                    std::to_string(split_) + "-" + std::to_string(n_layers_ - 1) + ")";
#else
        (void)split_;
        (void)peer_bin;
        (void)peer_model;
        throw std::runtime_error("muse-gpu: cross-backend stage peer requires Linux");
#endif
    }

    ~PeerRunner() override { shutdown(); }

    void reset() override {
        if (local_) local_->reset();
    }

    bool set_taps(const int* layers, int n, std::string* err) override {
        if (!local_) return false;
        if (n > stage_ipc::kMaxTaps) {
            if (err) *err = "muse-gpu: too many taps for the stage peer (" + std::to_string(stage_ipc::kMaxTaps) + " max)";
            return false;
        }
        if (!local_->set_taps(layers, n, err)) return false;
        tap_layers_.assign(layers, layers + (n > 0 ? n : 0));
        local_tap_globals_.clear();
        peer_tap_globals_.clear();
        for (int g = 0; g < n; ++g) {
            if (tap_layers_[(size_t)g] >= split_ && tap_layers_[(size_t)g] < n_layers_)
                peer_tap_globals_.push_back(g);
        }
        const auto& lls = local_->local_tap_layers();
        for (int ll : lls) {
            int g = -1;
            for (int i = 0; i < (int)tap_layers_.size(); ++i)
                if (tap_layers_[(size_t)i] == ll) { g = i; break; }
            local_tap_globals_.push_back(g);
        }
        if (gtaps_) {
            (void)cudaSetDevice(0);
            (void)cudaDeviceSynchronize();
            (void)cudaFree(gtaps_);
            gtaps_ = nullptr;
        }
        if (n > 0) gtaps_ = alloc_device_f32((size_t)stage_ipc::kMaxBatch * (size_t)n * (size_t)n_embd_);
        hdr_->n_taps = n;
        for (int i = 0; i < n; ++i) hdr_->tap_layers[i] = layers[i];
        int st = 0;
        send_cmd(stage_ipc::kCmdSetTaps, st);
        if (st != 0) {
            if (err) *err = std::string("muse-gpu: stage peer set_taps: ") + hdr_->error;
            return false;
        }
        return true;
    }

    const float* taps_device() const override { return gtaps_; }

    void copy_taps_row(int dst_row, int src_row) override {
        if (!gtaps_ || tap_layers_.empty()) return;
        (void)cudaSetDevice(0);
        const size_t row = (size_t)tap_layers_.size() * (size_t)n_embd_;
        cuda_check(cudaMemcpy(gtaps_ + (size_t)dst_row * row, gtaps_ + (size_t)src_row * row,
                              row * sizeof(float), cudaMemcpyDeviceToDevice),
                   "copy taps row");
    }

    const void* output_weights_device() const override { return local_->output_weights_device(); }
    int output_weight_type() const override { return local_->output_weight_type(); }
    int draft_device() const override { return 0; }
    bool prepare_draft(std::string* err) override { return local_->prepare_draft(err); }
    void embed_dev(const int32_t* tokens_dev, int n, float* out, void* stream) override {
        local_->embed_dev(tokens_dev, n, out, stream);
    }
    void sync() override {
        if (local_) local_->sync();
    }

    void forward(const int32_t* tokens, int nt, int pos, bool want_logits) override {
        run_forward(tokens, nt, pos, false, nullptr, want_logits);
    }
    void verify(const int32_t* tokens, int nt, int pos, int32_t* out_tokens, bool want_logits) override {
        run_forward(tokens, nt, pos, true, out_tokens, want_logits);
    }
    const std::vector<float>& logits() const override { return local_->logits(); }
    const std::string& device_name() const override { return dev_name_; }

private:
    void cleanup_shm() {
        if (shm_map_) {
            munmap(shm_map_, shm_size_);
            shm_map_ = nullptr;
        }
        hdr_ = nullptr;
        shm_hidden_ = nullptr;
        shm_taps_ = nullptr;
        if (shm_fd_ >= 0) {
            close(shm_fd_);
            shm_fd_ = -1;
        }
        if (!shm_name_.empty()) {
            shm_unlink(shm_name_.c_str());
            shm_name_.clear();
        }
    }
    void cleanup() {
        if (peer_pid_ > 0) {
            int st = 0;
            pid_t r = waitpid(peer_pid_, &st, WNOHANG);
            if (r == 0) {
                kill(peer_pid_, SIGTERM);
                waitpid(peer_pid_, &st, 0);
            }
            peer_pid_ = -1;
        }
        cleanup_shm();
    }
    void shutdown() {
        if (hdr_ && peer_pid_ > 0) {
            uint32_t seq = ++seq_;
            hdr_->cmd.store(stage_ipc::kCmdQuit, std::memory_order_relaxed);
            hdr_->cmd_seq.store(seq, std::memory_order_release);
            bool reaped = false;
            for (int i = 0; i < 2000; ++i) {
                int st = 0;
                pid_t r = waitpid(peer_pid_, &st, WNOHANG);
                if (r == peer_pid_) { reaped = true; break; }
                if (r < 0) break;
                usleep(1000);
            }
            if (!reaped) {
                kill(peer_pid_, SIGTERM);
                int st = 0;
                (void)waitpid(peer_pid_, &st, 0);
            }
            peer_pid_ = -1;
        }
        if (gtaps_) {
            (void)cudaSetDevice(0);
            (void)cudaDeviceSynchronize();
            (void)cudaFree(gtaps_);
            gtaps_ = nullptr;
        }
        cleanup_shm();
    }
    void wait_ready(const std::string& peer_bin) {
#if defined(__linux__)
        const auto t0 = std::chrono::steady_clock::now();
        for (;;) {
            const int32_t r = hdr_->ready.load(std::memory_order_acquire);
            if (r > 0) return;
            if (r < 0)
                throw std::runtime_error("muse-gpu: stage peer failed to load: " + std::string(hdr_->error));
            int st = 0;
            pid_t w = waitpid(peer_pid_, &st, WNOHANG);
            if (w == peer_pid_) {
                peer_pid_ = -1;
                std::string why = hdr_->error[0] ? hdr_->error : "stage peer exited before ready";
                throw std::runtime_error("muse-gpu: " + why);
            }
            const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (sec > 600.0)
                throw std::runtime_error("muse-gpu: timed out waiting for stage peer " + peer_bin);
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
#else
        (void)peer_bin;
        throw std::runtime_error("muse-gpu: cross-backend stage peer requires Linux");
#endif
    }
    void send_cmd(int32_t cmd, int& status) {
#if defined(__linux__)
        const uint32_t seq = ++seq_;
        hdr_->cmd.store(cmd, std::memory_order_relaxed);
        hdr_->status.store(0, std::memory_order_relaxed);
        hdr_->cmd_seq.store(seq, std::memory_order_release);
        const auto t0 = std::chrono::steady_clock::now();
        uint32_t spins = 0;
        while (hdr_->done_seq.load(std::memory_order_acquire) != seq) {
            int st = 0;
            if ((spins & 0x3ff) == 0 && waitpid(peer_pid_, &st, WNOHANG) == peer_pid_) {
                peer_pid_ = -1;
                throw std::runtime_error("muse-gpu: stage peer exited while serving a command");
            }
            if (spins < 2000) {
                std::this_thread::yield();
            } else {
                std::this_thread::sleep_for(std::chrono::microseconds(50));
            }
            ++spins;
            if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > 600.0)
                throw std::runtime_error("muse-gpu: timed out waiting for stage peer");
        }
        status = hdr_->status.load(std::memory_order_acquire);
#else
        (void)cmd;
        status = -1;
#endif
    }
    void merge_local_taps(int nt) {
        if (!gtaps_ || local_tap_globals_.empty()) return;
        const int lt = local_->local_tap_count();
        if (lt <= 0) return;
        const int n = (int)tap_layers_.size();
        const size_t lrow = local_->local_tap_row();
        const float* src = local_->local_taps_device();
        (void)cudaSetDevice(0);
        for (int ls = 0; ls < lt; ++ls) {
            const int gs = ls < (int)local_tap_globals_.size() ? local_tap_globals_[(size_t)ls] : -1;
            if (gs < 0) continue;
            cuda_check(cudaMemcpy2D(gtaps_ + (size_t)gs * (size_t)n_embd_, (size_t)n * (size_t)n_embd_ * sizeof(float),
                                    src + (size_t)ls * (size_t)n_embd_, lrow * sizeof(float),
                                    (size_t)n_embd_ * sizeof(float), (size_t)nt, cudaMemcpyDeviceToDevice),
                       "merge local taps");
        }
    }
    void merge_peer_taps(int nt) {
        if (!gtaps_ || peer_tap_globals_.empty()) return;
        const int n = (int)tap_layers_.size();
        (void)cudaSetDevice(0);
        for (int gs : peer_tap_globals_) {
            cuda_check(cudaMemcpy2D(gtaps_ + (size_t)gs * (size_t)n_embd_, (size_t)n * (size_t)n_embd_ * sizeof(float),
                                    shm_taps_ + (size_t)gs * (size_t)n_embd_, (size_t)n * (size_t)n_embd_ * sizeof(float),
                                    (size_t)n_embd_ * sizeof(float), (size_t)nt, cudaMemcpyHostToDevice),
                       "merge peer taps");
        }
    }
    void run_forward(const int32_t* tokens, int nt, int pos, bool verify_mode, int32_t* out_tokens,
                     bool want_logits) {
        const bool sdot = verify_mode && nt >= 2 && nt <= 16 && (n_embd_ % 256) == 0;
        local_->stage_embed(tokens, nt);
        local_->stage_layers(nt, pos, sdot);
        const size_t bytes = (size_t)nt * (size_t)n_embd_ * sizeof(float);
        cuda_check(cudaSetDevice(0), "cudaSetDevice");
        cuda_check(cudaMemcpy(shm_hidden_, local_->hidden_buffer(), bytes, cudaMemcpyDeviceToHost),
                   "hidden to peer");
        hdr_->req_nt = nt;
        hdr_->req_pos = pos;
        hdr_->req_sdot = sdot ? 1 : 0;
        const uint32_t seq = ++seq_;
        hdr_->cmd.store(stage_ipc::kCmdLayers, std::memory_order_relaxed);
        hdr_->status.store(0, std::memory_order_relaxed);
        hdr_->cmd_seq.store(seq, std::memory_order_release);
        // Overlap the local tap gather with the peer's suffix layers.
        merge_local_taps(nt);
        const auto t0 = std::chrono::steady_clock::now();
        uint32_t spins = 0;
        while (hdr_->done_seq.load(std::memory_order_acquire) != seq) {
            if (spins < 2000) {
                std::this_thread::yield();
            } else {
                std::this_thread::sleep_for(std::chrono::microseconds(50));
            }
            ++spins;
            if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > 600.0)
                throw std::runtime_error("muse-gpu: timed out waiting for stage peer");
        }
        if (hdr_->status.load(std::memory_order_acquire) != 0)
            throw std::runtime_error(std::string("muse-gpu: stage peer: ") + hdr_->error);
        cuda_check(cudaMemcpy(local_->hidden_buffer(), shm_hidden_, bytes, cudaMemcpyHostToDevice),
                   "hidden from peer");
        merge_peer_taps(nt);
        if (verify_mode)
            local_->stage_verify_head(nt, out_tokens, want_logits);
        else if (want_logits)
            local_->stage_head_logits_last(nt);
    }

    ModelView view_;
    int split_ = 0;
    int n_embd_ = 0;
    int n_layers_ = 0;
    std::unique_ptr<Runner> local_;
    pid_t peer_pid_ = -1;
#if defined(__linux__)
    int shm_fd_ = -1;
    void* shm_map_ = nullptr;
    size_t shm_size_ = 0;
    std::string shm_name_;
    stage_ipc::Header* hdr_ = nullptr;
    float* shm_hidden_ = nullptr;
    float* shm_taps_ = nullptr;
#endif
    uint32_t seq_ = 0;
    std::vector<int> tap_layers_;
    std::vector<int> local_tap_globals_;
    std::vector<int> peer_tap_globals_;
    float* gtaps_ = nullptr;
    std::string dev_name_;
};

// Worker side of PeerRunner: owns the suffix layers on this process's GPU backend and serves hidden
// rows through the shared-memory region until the parent sends kCmdQuit.
int stage_server_loop(const ModelView& view, int layer_begin, int layer_end, int context,
                      const std::string& shm_name) {
#if defined(__linux__)
    // Die with the primary process if it disappears (crash or kill) instead of spinning on the mailbox.
    prctl(PR_SET_PDEATHSIG, SIGTERM);
    if (getppid() == 1) return 1;
    const int fd = shm_open(shm_name.c_str(), O_RDWR, 0);
    if (fd < 0) {
        std::fprintf(stderr, "strata-muse: stage server: shm_open %s failed: %s\n", shm_name.c_str(),
                     std::strerror(errno));
        return 1;
    }
    const size_t size = stage_ipc::shm_bytes(view.n_embd);
    void* map = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (map == MAP_FAILED) {
        std::fprintf(stderr, "strata-muse: stage server: mmap failed: %s\n", std::strerror(errno));
        close(fd);
        return 1;
    }
    stage_ipc::Header* hdr = reinterpret_cast<stage_ipc::Header*>(map);
    auto fail_load = [&](const std::string& msg) {
        std::fprintf(stderr, "strata-muse: stage server: %s\n", msg.c_str());
        std::snprintf(hdr->error, stage_ipc::kMaxError, "%s", msg.c_str());
        hdr->ready.store(-1, std::memory_order_release);
        munmap(map, size);
        close(fd);
        return 1;
    };
    if (hdr->magic != stage_ipc::kMagic || hdr->version != stage_ipc::kVersion)
        return fail_load("shared-memory header magic/version mismatch");
    if (hdr->n_embd != view.n_embd || hdr->n_layers != view.n_layers)
        return fail_load("model geometry does not match the primary process");
    std::unique_ptr<Runner> rep;
    try {
        rep = std::make_unique<Runner>(view, 0, layer_begin, layer_end, false, false);
    } catch (const std::exception& ex) {
        return fail_load(std::string("runner: ") + ex.what());
    }
    {
        const std::string dn = rep->device_name();
        std::snprintf(hdr->dev_name, sizeof(hdr->dev_name), "%s", dn.c_str());
    }
    (void)context;
    hdr->ready.store(1, std::memory_order_release);
    float* hidden = stage_ipc::hidden_ptr(hdr);
    float* taps = stage_ipc::taps_ptr(hdr, view.n_embd);
    uint32_t seen = 0;
    for (;;) {
        uint32_t s = hdr->cmd_seq.load(std::memory_order_acquire);
        if (s == seen) {
            std::this_thread::sleep_for(std::chrono::microseconds(50));
            continue;
        }
        seen = s;
        const int32_t cmd = hdr->cmd.load(std::memory_order_relaxed);
        if (cmd == stage_ipc::kCmdQuit) {
            hdr->status.store(0, std::memory_order_relaxed);
            hdr->done_seq.store(seen, std::memory_order_release);
            break;
        }
        int32_t status = 0;
        try {
            if (cmd == stage_ipc::kCmdSetTaps) {
                const int n = hdr->n_taps;
                if (n < 0 || n > stage_ipc::kMaxTaps) throw std::runtime_error("bad tap count");
                std::string err;
                if (!rep->set_taps(n > 0 ? hdr->tap_layers : nullptr, n, &err))
                    throw std::runtime_error(err.empty() ? "set_taps failed" : err);
            } else if (cmd == stage_ipc::kCmdReset) {
                rep->reset();
            } else if (cmd == stage_ipc::kCmdLayers) {
                const int nt = hdr->req_nt;
                const int pos = hdr->req_pos;
                const bool sdot = hdr->req_sdot != 0;
                if (nt < 1 || nt > stage_ipc::kMaxBatch)
                    throw std::runtime_error("request token count out of range");
                const size_t bytes = (size_t)nt * (size_t)view.n_embd * sizeof(float);
                cuda_check(cudaSetDevice(0), "cudaSetDevice");
                cuda_check(cudaMemcpy(rep->hidden_buffer(), hidden, bytes, cudaMemcpyHostToDevice),
                           "hidden from shared memory");
                rep->stage_layers(nt, pos, sdot);
                cuda_check(cudaMemcpy(hidden, rep->hidden_buffer(), bytes, cudaMemcpyDeviceToHost),
                           "hidden to shared memory");
                const int lt = rep->local_tap_count();
                const int n_taps = hdr->n_taps;
                if (lt > 0 && n_taps > 0) {
                    const size_t lrow = rep->local_tap_row();
                    std::vector<float> tmp((size_t)nt * lrow);
                    cuda_check(cudaMemcpy(tmp.data(), rep->local_taps_device(), tmp.size() * sizeof(float),
                                          cudaMemcpyDeviceToHost),
                               "taps to host");
                    const auto& tls = rep->local_tap_layers();
                    for (int ls = 0; ls < lt; ++ls) {
                        int gs = -1;
                        for (int i = 0; i < n_taps; ++i)
                            if (hdr->tap_layers[i] == tls[(size_t)ls]) { gs = i; break; }
                        if (gs < 0) continue;
                        for (int t = 0; t < nt; ++t) {
                            std::memcpy(taps + ((size_t)t * (size_t)n_taps + (size_t)gs) * (size_t)view.n_embd,
                                        tmp.data() + ((size_t)t * (size_t)lt + (size_t)ls) * (size_t)view.n_embd,
                                        (size_t)view.n_embd * sizeof(float));
                        }
                    }
                }
            } else {
                throw std::runtime_error("unknown stage command");
            }
        } catch (const std::exception& ex) {
            status = -1;
            std::snprintf(hdr->error, stage_ipc::kMaxError, "%s", ex.what());
        }
        hdr->status.store(status, std::memory_order_release);
        hdr->done_seq.store(seen, std::memory_order_release);
    }
    rep.reset();
    munmap(map, size);
    close(fd);
    return 0;
#else
    (void)view; (void)layer_begin; (void)layer_end; (void)context; (void)shm_name;
    return 1;
#endif
}

}  // namespace

bool GpuRunner::compiled() { return true; }

bool GpuRunner::available(std::string* why) {
    int n = 0;
    cudaError_t e = cudaGetDeviceCount(&n);
    if (e != cudaSuccess || n <= 0) {
        if (why) *why = std::string("no GPU device: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

int GpuRunner::device_count() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess) return 0;
    return n;
}

std::unique_ptr<GpuRunner> GpuRunner::create(const ModelView& view, std::string* err,
                                             const std::vector<int>& split_at,
                                             const std::vector<int>& split_devs,
                                             const std::string& peer_bin,
                                             const std::string& peer_model) {
    try {
        if (!peer_bin.empty()) {
            if (split_at.size() != 1)
                throw std::runtime_error("muse-gpu: --stage-peer needs exactly one --layer-split K");
            if (!split_devs.empty())
                throw std::runtime_error("muse-gpu: --stage-peer cannot be combined with --split-device");
            return std::make_unique<PeerRunner>(view, split_at[0], peer_bin, peer_model);
        }
        if (split_at.empty()) return std::make_unique<Runner>(view);
        return std::make_unique<SplitRunner>(view, split_at, split_devs);
    } catch (const std::exception& ex) {
        if (err) *err = ex.what();
        return nullptr;
    }
}

std::unique_ptr<GpuRunner> GpuRunner::create_stage(const ModelView& view, std::string* err, int layer_begin,
                                                   int layer_end, int device) {
    try {
        if (layer_begin < 0 || layer_end <= layer_begin || layer_end > view.n_layers)
            throw std::runtime_error("muse-gpu: stage layer range out of bounds");
        return std::make_unique<Runner>(view, device, layer_begin, layer_end, false, false);
    } catch (const std::exception& ex) {
        if (err) *err = ex.what();
        return nullptr;
    }
}

int GpuRunner::run_stage_server(const ModelView& view, int layer_begin, int layer_end, int context,
                                const std::string& shm_name) {
    return stage_server_loop(view, layer_begin, layer_end, context, shm_name);
}

}  // namespace strata::muse_glimmer
