// include/strata/platform/host_types.hpp - 宿主侧 16 位与向量占位类型（仅用于宿主 ABI/模板实参）。
#pragma once

#include <cstdint>

// 16-bit float storage types used in host-side ABI structs and template arguments.
// Only storage/layout matters on the host; arithmetic happens in ACE kernels.
struct half { uint16_t x; };
struct half2 { uint32_t x; };
struct __half { uint16_t x; };
struct __half2 { uint32_t x; };

template <typename T, int N>
struct hip_vector_type {
    T data[N];
};

namespace strata::host {
struct bf16 { uint16_t x; };
}

// 宿主侧向量类型（仅用于模板实参与内核参数打包的 ABI 镜像）
struct alignas(16) float4 { float x, y, z, w; };
struct alignas(8) float2 { float x, y; };
struct alignas(16) uint4 { unsigned x, y, z, w; };
struct alignas(8) uint2 { unsigned x, y; };
struct alignas(8) int2 { int x, y; };
struct alignas(16) int4 { int x, y, z, w; };

inline uint2 make_uint2(unsigned x, unsigned y) { return uint2{x, y}; }
inline int2 make_int2(int x, int y) { return int2{x, y}; }

// 宿主侧 fp16 位转换（仅用于宿主准备/校验数据；计算在 ACE 内核中）
inline uint16_t strata_half_from_f32_bits(float f) {
    uint32_t u; __builtin_memcpy(&u, &f, 4);
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t exp = (int32_t)((u >> 23) & 0xff) - 127 + 15;
    uint32_t mant = u & 0x7fffffu;
    if (((u >> 23) & 0xff) == 0xff) return (uint16_t)(sign | 0x7c00u | (mant ? 0x200u : 0u));
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x800000u;
        uint32_t shift = (uint32_t)(14 - exp);
        uint32_t m = mant >> shift;
        if ((mant >> (shift - 1)) & 1u) ++m;
        return (uint16_t)(sign | m);
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7c00u);
    uint32_t m = mant + 0x1000u;
    if (m & 0x800000u) { m = 0; ++exp; if (exp >= 31) return (uint16_t)(sign | 0x7c00u); }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (m >> 13));
}
inline float strata_half_to_f32_bits(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x3ffu;
    uint32_t u;
    if (exp == 0) {
        if (mant == 0) u = sign;
        else { int e = -14; while (!(mant & 0x400u)) { mant <<= 1; --e; } mant &= 0x3ffu; u = sign | ((uint32_t)(e + 127) << 23) | (mant << 13); }
    } else if (exp == 31) {
        u = sign | 0x7f800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f; __builtin_memcpy(&f, &u, 4); return f;
}
inline __half __float2half(float f) { return __half{strata_half_from_f32_bits(f)}; }
inline float __half2float(__half h) { return strata_half_to_f32_bits(h.x); }
inline float __low2float(half2 h) { return strata_half_to_f32_bits((uint16_t)(h.x & 0xffffu)); }
inline half2 __floats2half2_rn(float a, float b) {
    return half2{(uint32_t)strata_half_from_f32_bits(a) | ((uint32_t)strata_half_from_f32_bits(b) << 16)};
}
inline uint16_t __half_as_ushort(__half h) { return h.x; }
inline __half __ushort_as_half(uint16_t v) { return __half{v}; }
