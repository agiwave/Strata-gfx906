// include/strata/ace/kernel_refs.hpp - ACE 内核启动引用的宿主解析层。
// 自动生成（tools 不保留），与 ace_launch.cpp 的描述表同源：
// 每个内核模板族在此声明一个轻量引用对象，启动时将模板实参编码为
// (内核名, 模板实参键) 查询对应的 ACE 内核描述符。
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cctype>
#include <string>
#include <typeinfo>
#include <type_traits>

#if defined(__GNUC__)
#include <cxxabi.h>
#endif

extern "C" const void* strata_ace_desc_lookup(const char* base, const char* tkey);
extern "C" void strata_ace_launch_stats(unsigned long long* hit, unsigned long long* miss);

namespace strata::ace {

namespace detail {

inline std::string demangle(const char* mangled) {
#if defined(__GNUC__)
    int st = 0;
    char* d = abi::__cxa_demangle(mangled, nullptr, nullptr, &st);
    if (st == 0 && d) {
        std::string s(d);
        std::free(d);
        return s;
    }
#endif
    return std::string(mangled ? mangled : "");
}

inline void replace_all(std::string& s, const char* from, const char* to) {
    const std::string f(from), t(to);
    if (f.empty()) return;
    size_t pos = 0;
    while ((pos = s.find(f, pos)) != std::string::npos) {
        s.replace(pos, f.size(), t);
        pos += t.size();
    }
}

inline std::string normalize_type(std::string s) {
    replace_all(s, "strata::kernels::(anonymous namespace)::", "");
    replace_all(s, "strata::prefill::(anonymous namespace)::", "");
    replace_all(s, "strata::prefill::mmq::(anonymous namespace)::", "");
    replace_all(s, "strata::kernels::", "");
    replace_all(s, "strata::prefill::", "");
    replace_all(s, "strata::quant::", "");
    replace_all(s, "strata::core::", "");
    replace_all(s, "(anonymous namespace)::", "");
    // true/false -> 1/0
    replace_all(s, "true", "1");
    replace_all(s, "false", "0");
    // strip whitespace
    std::string r;
    r.reserve(s.size());
    for (char c : s) {
        if (c != ' ' && c != '\t' && c != '\n' && c != '\r') r.push_back(c);
    }
    // integer literal suffixes (4u -> 4)
    std::string q;
    for (size_t i = 0; i < r.size();) {
        if (r[i] >= '0' && r[i] <= '9') {
            size_t j = i;
            while (j < r.size() && r[j] >= '0' && r[j] <= '9') ++j;
            size_t u = j;
            while (u < r.size() && (r[u] == 'u' || r[u] == 'U' || r[u] == 'l' || r[u] == 'L')) ++u;
            if (u > j && (u >= r.size() || !(std::isalpha((unsigned char)r[u]) || r[u] == '_'))) {
                q.append(r, i, j - i);
                i = u;
                continue;
            }
        }
        q.push_back(r[i]);
        ++i;
    }
    return q;
}

template <typename T>
inline const std::string& type_key() {
    static const std::string s = normalize_type(demangle(typeid(T).name()));
    return s;
}

template <typename V>
inline std::string value_key(V v) {
    if constexpr (std::is_same<V, bool>::value) {
        return v ? "1" : "0";
    } else {
        return std::to_string(static_cast<long long>(v));
    }
}

inline std::string join_keys() { return std::string(); }
template <typename... R>
inline std::string join_keys(const std::string& a, const R&... rest) {
    if constexpr (sizeof...(R) == 0) return a;
    else return a + "," + join_keys(rest...);
}

#if defined(STRATA_ACE_MODULE_ID)
#define STRATA_ACE_CAT2_(a, b) a##b
#define STRATA_ACE_CAT2(a, b) STRATA_ACE_CAT2_(a, b)
extern "C" const void* STRATA_ACE_CAT2(strata_ace_module_lookup_, STRATA_ACE_MODULE_ID)(const char* base,
                                                                                       const char* tkey);
inline const void* lookup_cached(const char* base, const std::string& tkey) {
    const void* p = STRATA_ACE_CAT2(strata_ace_module_lookup_, STRATA_ACE_MODULE_ID)(base, tkey.c_str());
    if (!p) p = ::strata_ace_desc_lookup(base, tkey.c_str());
    return p;
}
#else
inline const void* lookup_cached(const char* base, const std::string& tkey) {
    return ::strata_ace_desc_lookup(base, tkey.c_str());
}
#endif

} // namespace detail

inline const void* kref(const void* p) { return p; }
template <typename T>
inline const void* kref(T* p) { return (const void*)p; }
template <typename T>
inline const void* kref(const T& x) { return static_cast<const void*>(x); }
inline const void* kref(std::nullptr_t) { return nullptr; }

inline const void* unsupported_kernel(const char* base) {
    if (std::getenv("STRATA_ACE_DEBUG"))
        std::fprintf(stderr, "[ACE] unsupported kernel launch: %s\n", base ? base : "?");
    return nullptr;
}

// 模板默认实参所需的编译期常量（与几何/内核常量一致）
inline constexpr int kVerifyNarrowT = 8;
inline constexpr int kFusedGrMaxT = 8;
inline constexpr int LDS_NT = 4;

template <bool TAB>
struct ace_kernref_append_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("append",
            ::strata::ace::detail::join_keys(::strata::ace::detail::value_key(TAB)));
        return d;
    }
};
template <bool TAB>
inline constexpr ace_kernref_append_v0<TAB> ace_kref_append_v0{};

template <bool TAB, int E12_MODE = 0, bool PAGED = false>
struct ace_kernref_append_blocks_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("append_blocks",
            ::strata::ace::detail::join_keys(::strata::ace::detail::value_key(TAB), ::strata::ace::detail::value_key(E12_MODE), ::strata::ace::detail::value_key(PAGED)));
        return d;
    }
};
template <bool TAB, int E12_MODE = 0, bool PAGED = false>
inline constexpr ace_kernref_append_blocks_v0<TAB, E12_MODE, PAGED> ace_kref_append_blocks_v0{};

template <bool TAB, int E12_MODE = 0, bool PAGED = false>
struct ace_kernref_append_first_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("append_first",
            ::strata::ace::detail::join_keys(::strata::ace::detail::value_key(TAB), ::strata::ace::detail::value_key(E12_MODE), ::strata::ace::detail::value_key(PAGED)));
        return d;
    }
};
template <bool TAB, int E12_MODE = 0, bool PAGED = false>
inline constexpr ace_kernref_append_first_v0<TAB, E12_MODE, PAGED> ace_kref_append_first_v0{};

template <bool TAB>
struct ace_kernref_append_layers_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("append_layers",
            ::strata::ace::detail::join_keys(::strata::ace::detail::value_key(TAB)));
        return d;
    }
};
template <bool TAB>
inline constexpr ace_kernref_append_layers_v0<TAB> ace_kref_append_layers_v0{};

struct ace_kernref_append_tail_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("append_tail",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_append_tail_v0 ace_kref_append_tail_v0{};

template <bool TAB>
struct ace_kernref_apply_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("apply",
            ::strata::ace::detail::join_keys(::strata::ace::detail::value_key(TAB)));
        return d;
    }
};
template <bool TAB>
inline constexpr ace_kernref_apply_v0<TAB> ace_kref_apply_v0{};

template <int KV_MODE, bool LANE_CELL = false, bool QUERY_SWIZZLE = false, bool REDUCE12 = false>
struct ace_kernref_attn_chunk_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("attn_chunk_kernel",
            ::strata::ace::detail::join_keys(::strata::ace::detail::value_key(KV_MODE), ::strata::ace::detail::value_key(LANE_CELL), ::strata::ace::detail::value_key(QUERY_SWIZZLE), ::strata::ace::detail::value_key(REDUCE12)));
        return d;
    }
};
template <int KV_MODE, bool LANE_CELL = false, bool QUERY_SWIZZLE = false, bool REDUCE12 = false>
inline constexpr ace_kernref_attn_chunk_kernel_v0<KV_MODE, LANE_CELL, QUERY_SWIZZLE, REDUCE12> ace_kref_attn_chunk_kernel_v0{};

template <bool DYN_CHUNK = false>
struct ace_kernref_attn_merge_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("attn_merge_kernel",
            ::strata::ace::detail::join_keys(::strata::ace::detail::value_key(DYN_CHUNK)));
        return d;
    }
};
template <bool DYN_CHUNK = false>
inline constexpr ace_kernref_attn_merge_kernel_v0<DYN_CHUNK> ace_kref_attn_merge_kernel_v0{};

struct ace_kernref_attn_merge_kernel_v1 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("attn_merge_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_attn_merge_kernel_v1 ace_kref_attn_merge_kernel_v1{};

struct ace_kernref_attn_part_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("attn_part_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_attn_part_kernel_v0 ace_kref_attn_part_kernel_v0{};

template <int BLOCK_SIZE>
struct ace_kernref_bf16_f32_mmvf_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("bf16_f32_mmvf_kernel",
            ::strata::ace::detail::join_keys(::strata::ace::detail::value_key(BLOCK_SIZE)));
        return d;
    }
};
template <int BLOCK_SIZE>
inline constexpr ace_kernref_bf16_f32_mmvf_kernel_v0<BLOCK_SIZE> ace_kref_bf16_f32_mmvf_kernel_v0{};

template <int BLOCK_SIZE, int NT, bool EXACT_T = true, bool GRID_T = false>
struct ace_kernref_bf16_f32_mmvf_multi_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("bf16_f32_mmvf_multi_kernel",
            ::strata::ace::detail::join_keys(::strata::ace::detail::value_key(BLOCK_SIZE), ::strata::ace::detail::value_key(NT), ::strata::ace::detail::value_key(EXACT_T), ::strata::ace::detail::value_key(GRID_T)));
        return d;
    }
};
template <int BLOCK_SIZE, int NT, bool EXACT_T = true, bool GRID_T = false>
inline constexpr ace_kernref_bf16_f32_mmvf_multi_kernel_v0<BLOCK_SIZE, NT, EXACT_T, GRID_T> ace_kref_bf16_f32_mmvf_multi_kernel_v0{};

struct ace_kernref_block_scores_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("block_scores_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_block_scores_kernel_v0 ace_kref_block_scores_kernel_v0{};

struct ace_kernref_block_scores_multi_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("block_scores_multi_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_block_scores_multi_kernel_v0 ace_kref_block_scores_multi_kernel_v0{};

struct ace_kernref_block_topk_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("block_topk_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_block_topk_kernel_v0 ace_kref_block_topk_kernel_v0{};

template <int PER>
struct ace_kernref_block_topk_reg_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("block_topk_reg_kernel",
            ::strata::ace::detail::join_keys(::strata::ace::detail::value_key(PER)));
        return d;
    }
};
template <int PER>
inline constexpr ace_kernref_block_topk_reg_kernel_v0<PER> ace_kref_block_topk_reg_kernel_v0{};

template <bool ONLY_FAILED = false, bool AD102 = false>
struct ace_kernref_block_topk_wide_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("block_topk_wide_kernel",
            ::strata::ace::detail::join_keys(::strata::ace::detail::value_key(ONLY_FAILED), ::strata::ace::detail::value_key(AD102)));
        return d;
    }
};
template <bool ONLY_FAILED = false, bool AD102 = false>
inline constexpr ace_kernref_block_topk_wide_kernel_v0<ONLY_FAILED, AD102> ace_kref_block_topk_wide_kernel_v0{};

struct ace_kernref_broadcast_batch_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("broadcast_batch_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_broadcast_batch_kernel_v0 ace_kref_broadcast_batch_kernel_v0{};

struct ace_kernref_broadcast_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("broadcast_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_broadcast_kernel_v0 ace_kref_broadcast_kernel_v0{};

struct ace_kernref_broadcast_streams_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("broadcast_streams_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_broadcast_streams_kernel_v0 ace_kref_broadcast_streams_kernel_v0{};

template <bool ZADD = false, bool GATED = false>
struct ace_kernref_combine_k_vec4_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("combine_k_vec4",
            ::strata::ace::detail::join_keys(::strata::ace::detail::value_key(ZADD), ::strata::ace::detail::value_key(GATED)));
        return d;
    }
};
template <bool ZADD = false, bool GATED = false>
inline constexpr ace_kernref_combine_k_vec4_v0<ZADD, GATED> ace_kref_combine_k_vec4_v0{};

struct ace_kernref_conv_quant_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("conv_quant_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_conv_quant_kernel_v0 ace_kref_conv_quant_kernel_v0{};

struct ace_kernref_conv_residual_batch_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("conv_residual_batch_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_conv_residual_batch_kernel_v0 ace_kref_conv_residual_batch_kernel_v0{};

struct ace_kernref_conv_residual_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("conv_residual_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_conv_residual_kernel_v0 ace_kref_conv_residual_kernel_v0{};

struct ace_kernref_conv_rms_quant_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("conv_rms_quant_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_conv_rms_quant_kernel_v0 ace_kref_conv_rms_quant_kernel_v0{};

struct ace_kernref_copy_from_mapped_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("copy_from_mapped_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_copy_from_mapped_kernel_v0 ace_kref_copy_from_mapped_kernel_v0{};

struct ace_kernref_copy_i32_from_mapped_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("copy_i32_from_mapped_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_copy_i32_from_mapped_kernel_v0 ace_kref_copy_i32_from_mapped_kernel_v0{};

struct ace_kernref_copy_i32_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("copy_i32_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_copy_i32_kernel_v0 ace_kref_copy_i32_kernel_v0{};

struct ace_kernref_copy_indexed_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("copy_indexed_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_copy_indexed_kernel_v0 ace_kref_copy_indexed_kernel_v0{};

struct ace_kernref_copy_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("copy_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_copy_kernel_v0 ace_kref_copy_kernel_v0{};

struct ace_kernref_copy_rows_strided_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("copy_rows_strided_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_copy_rows_strided_kernel_v0 ace_kref_copy_rows_strided_kernel_v0{};

template <typename dst_t>
struct ace_kernref_dequant_flat_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("dequant_flat_kernel",
            ::strata::ace::detail::join_keys(::strata::ace::detail::type_key<dst_t>()));
        return d;
    }
};
template <typename dst_t>
inline constexpr ace_kernref_dequant_flat_kernel_v0<dst_t> ace_kref_dequant_flat_kernel_v0{};

struct ace_kernref_dequant_gu_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("dequant_gu_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_dequant_gu_kernel_v0 ace_kref_dequant_gu_kernel_v0{};

template <typename T, bool VEC_OUT>
struct ace_kernref_dequant_q8_0_packed_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("dequant_q8_0_packed_kernel",
            ::strata::ace::detail::join_keys(::strata::ace::detail::type_key<T>(), ::strata::ace::detail::value_key(VEC_OUT)));
        return d;
    }
};
template <typename T, bool VEC_OUT>
inline constexpr ace_kernref_dequant_q8_0_packed_kernel_v0<T, VEC_OUT> ace_kref_dequant_q8_0_packed_kernel_v0{};

struct ace_kernref_down_silu_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("down_silu",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_down_silu_v0 ace_kref_down_silu_v0{};

struct ace_kernref_embed_rows_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("embed_rows_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_embed_rows_kernel_v0 ace_kref_embed_rows_kernel_v0{};

struct ace_kernref_gate_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("gate",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_gate_v0 ace_kref_gate_v0{};

struct ace_kernref_gate_attn_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("gate_attn_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_gate_attn_kernel_v0 ace_kref_gate_attn_kernel_v0{};

struct ace_kernref_gate_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("gate_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_gate_kernel_v0 ace_kref_gate_kernel_v0{};

struct ace_kernref_gather_rows16_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("gather_rows16_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_gather_rows16_kernel_v0 ace_kref_gather_rows16_kernel_v0{};

template <typename E>
struct ace_kernref_gather_rows_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("gather_rows_kernel",
            ::strata::ace::detail::join_keys(::strata::ace::detail::type_key<E>()));
        return d;
    }
};
template <typename E>
inline constexpr ace_kernref_gather_rows_kernel_v0<E> ace_kref_gather_rows_kernel_v0{};

template <int MAX_T = 8, bool EXACT_T = false>
struct ace_kernref_gdn_ab_multi_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("gdn_ab_multi_kernel",
            ::strata::ace::detail::join_keys(::strata::ace::detail::value_key(MAX_T), ::strata::ace::detail::value_key(EXACT_T)));
        return d;
    }
};
template <int MAX_T = 8, bool EXACT_T = false>
inline constexpr ace_kernref_gdn_ab_multi_kernel_v0<MAX_T, EXACT_T> ace_kref_gdn_ab_multi_kernel_v0{};

struct ace_kernref_gdn_conv_commit_layers_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("gdn_conv_commit_layers_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_gdn_conv_commit_layers_kernel_v0 ace_kref_gdn_conv_commit_layers_kernel_v0{};

struct ace_kernref_gdn_conv_hist_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("gdn_conv_hist_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_gdn_conv_hist_kernel_v0 ace_kref_gdn_conv_hist_kernel_v0{};

struct ace_kernref_gdn_conv_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("gdn_conv_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_gdn_conv_kernel_v0 ace_kref_gdn_conv_kernel_v0{};

struct ace_kernref_gdn_conv_l2_groups_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("gdn_conv_l2_groups_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_gdn_conv_l2_groups_kernel_v0 ace_kref_gdn_conv_l2_groups_kernel_v0{};

struct ace_kernref_gdn_conv_l2_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("gdn_conv_l2_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_gdn_conv_l2_kernel_v0 ace_kref_gdn_conv_l2_kernel_v0{};

struct ace_kernref_gdn_conv_l2_multi_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("gdn_conv_l2_multi_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_gdn_conv_l2_multi_kernel_v0 ace_kref_gdn_conv_l2_multi_kernel_v0{};

struct ace_kernref_gdn_gates4_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("gdn_gates4_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_gdn_gates4_kernel_v0 ace_kref_gdn_gates4_kernel_v0{};

struct ace_kernref_gdn_l2_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("gdn_l2_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_gdn_l2_kernel_v0 ace_kref_gdn_l2_kernel_v0{};

template <bool WY>
struct ace_kernref_gdn_out_norm_loop_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("gdn_out_norm_loop_kernel",
            ::strata::ace::detail::join_keys(::strata::ace::detail::value_key(WY)));
        return d;
    }
};
template <bool WY>
inline constexpr ace_kernref_gdn_out_norm_loop_kernel_v0<WY> ace_kref_gdn_out_norm_loop_kernel_v0{};

struct ace_kernref_gdn_rec_quad_pp_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("gdn_rec_quad_pp_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_gdn_rec_quad_pp_kernel_v0 ace_kref_gdn_rec_quad_pp_kernel_v0{};

struct ace_kernref_gdn_step_commit_layers_hi_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("gdn_step_commit_layers_hi_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_gdn_step_commit_layers_hi_kernel_v0 ace_kref_gdn_step_commit_layers_hi_kernel_v0{};

template <bool ALL_OUT, bool Q>
struct ace_kernref_gdn_step_norm_multi_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("gdn_step_norm_multi_kernel",
            ::strata::ace::detail::join_keys(::strata::ace::detail::value_key(ALL_OUT), ::strata::ace::detail::value_key(Q)));
        return d;
    }
};
template <bool ALL_OUT, bool Q>
inline constexpr ace_kernref_gdn_step_norm_multi_kernel_v0<ALL_OUT, Q> ace_kref_gdn_step_norm_multi_kernel_v0{};

template <int WARPS, int R, int UNR>
struct ace_kernref_gemm_rows_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("gemm_rows_kernel",
            ::strata::ace::detail::join_keys(::strata::ace::detail::value_key(WARPS), ::strata::ace::detail::value_key(R), ::strata::ace::detail::value_key(UNR)));
        return d;
    }
};
template <int WARPS, int R, int UNR>
inline constexpr ace_kernref_gemm_rows_kernel_v0<WARPS, R, UNR> ace_kref_gemm_rows_kernel_v0{};

struct ace_kernref_gr_broadcast_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("gr_broadcast_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_gr_broadcast_kernel_v0 ace_kref_gr_broadcast_kernel_v0{};

struct ace_kernref_gr_down_finish_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("gr_down_finish_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_gr_down_finish_kernel_v0 ace_kref_gr_down_finish_kernel_v0{};

template <bool Q8 = false>
struct ace_kernref_gr_down_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("gr_down_kernel",
            ::strata::ace::detail::join_keys(::strata::ace::detail::value_key(Q8)));
        return d;
    }
};
template <bool Q8 = false>
inline constexpr ace_kernref_gr_down_kernel_v0<Q8> ace_kref_gr_down_kernel_v0{};

template <typename Activation>
struct ace_kernref_gr_down_kernel_v1 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("gr_down_kernel",
            ::strata::ace::detail::join_keys(::strata::ace::detail::type_key<Activation>()));
        return d;
    }
};
template <typename Activation>
inline constexpr ace_kernref_gr_down_kernel_v1<Activation> ace_kref_gr_down_kernel_v1{};

template <int TILEV, int MAX_T = 8, bool Q8 = false>
struct ace_kernref_gr_down_multi_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("gr_down_multi_kernel",
            ::strata::ace::detail::join_keys(::strata::ace::detail::value_key(TILEV), ::strata::ace::detail::value_key(MAX_T), ::strata::ace::detail::value_key(Q8)));
        return d;
    }
};
template <int TILEV, int MAX_T = 8, bool Q8 = false>
inline constexpr ace_kernref_gr_down_multi_kernel_v0<TILEV, MAX_T, Q8> ace_kref_gr_down_multi_kernel_v0{};

template <int WAVES, bool FT>
struct ace_kernref_gr_down_split_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("gr_down_split_kernel",
            ::strata::ace::detail::join_keys(::strata::ace::detail::value_key(WAVES), ::strata::ace::detail::value_key(FT)));
        return d;
    }
};
template <int WAVES, bool FT>
inline constexpr ace_kernref_gr_down_split_kernel_v0<WAVES, FT> ace_kref_gr_down_split_kernel_v0{};

template <int MAX_T = 8, bool EXACT_T = false>
struct ace_kernref_gr_down_staged_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("gr_down_staged_kernel",
            ::strata::ace::detail::join_keys(::strata::ace::detail::value_key(MAX_T), ::strata::ace::detail::value_key(EXACT_T)));
        return d;
    }
};
template <int MAX_T = 8, bool EXACT_T = false>
inline constexpr ace_kernref_gr_down_staged_kernel_v0<MAX_T, EXACT_T> ace_kref_gr_down_staged_kernel_v0{};

struct ace_kernref_gr_mix_r_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("gr_mix_r_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_gr_mix_r_kernel_v0 ace_kref_gr_mix_r_kernel_v0{};

struct ace_kernref_gr_norm_fast_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("gr_norm_fast_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_gr_norm_fast_kernel_v0 ace_kref_gr_norm_fast_kernel_v0{};

struct ace_kernref_gr_norm_rs_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("gr_norm_rs_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_gr_norm_rs_kernel_v0 ace_kref_gr_norm_rs_kernel_v0{};

struct ace_kernref_gr_norm_split_fast_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("gr_norm_split_fast_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_gr_norm_split_fast_kernel_v0 ace_kref_gr_norm_split_fast_kernel_v0{};

struct ace_kernref_gr_silu4_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("gr_silu4_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_gr_silu4_kernel_v0 ace_kref_gr_silu4_kernel_v0{};

struct ace_kernref_gr_up_fast_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("gr_up_fast_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_gr_up_fast_kernel_v0 ace_kref_gr_up_fast_kernel_v0{};

template <bool Q8 = false>
struct ace_kernref_gr_up_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("gr_up_kernel",
            ::strata::ace::detail::join_keys(::strata::ace::detail::value_key(Q8)));
        return d;
    }
};
template <bool Q8 = false>
inline constexpr ace_kernref_gr_up_kernel_v0<Q8> ace_kref_gr_up_kernel_v0{};

struct ace_kernref_gr_write_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("gr_write_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_gr_write_kernel_v0 ace_kref_gr_write_kernel_v0{};

struct ace_kernref_gr_write_norm_rs_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("gr_write_norm_rs_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_gr_write_norm_rs_kernel_v0 ace_kref_gr_write_norm_rs_kernel_v0{};

struct ace_kernref_history_advance_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("history_advance_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_history_advance_kernel_v0 ace_kref_history_advance_kernel_v0{};

struct ace_kernref_history_batch_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("history_batch_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_history_batch_kernel_v0 ace_kref_history_batch_kernel_v0{};

template <int T, bool GU, int TM, bool NR, bool GG = false>
struct ace_kernref_i8_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("i8_kernel",
            ::strata::ace::detail::join_keys(::strata::ace::detail::value_key(T), ::strata::ace::detail::value_key(GU), ::strata::ace::detail::value_key(TM), ::strata::ace::detail::value_key(NR), ::strata::ace::detail::value_key(GG)));
        return d;
    }
};
template <int T, bool GU, int TM, bool NR, bool GG = false>
inline constexpr ace_kernref_i8_kernel_v0<T, GU, TM, NR, GG> ace_kref_i8_kernel_v0{};

struct ace_kernref_i8_put_record_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("i8_put_record_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_i8_put_record_kernel_v0 ace_kref_i8_put_record_kernel_v0{};

struct ace_kernref_i8_quantize_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("i8_quantize_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_i8_quantize_kernel_v0 ace_kref_i8_quantize_kernel_v0{};

struct ace_kernref_i8_tiles_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("i8_tiles_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_i8_tiles_kernel_v0 ace_kref_i8_tiles_kernel_v0{};

template <int T, bool GU>
struct ace_kernref_i8b_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("i8b_kernel",
            ::strata::ace::detail::join_keys(::strata::ace::detail::value_key(T), ::strata::ace::detail::value_key(GU)));
        return d;
    }
};
template <int T, bool GU>
inline constexpr ace_kernref_i8b_kernel_v0<T, GU> ace_kref_i8b_kernel_v0{};

struct ace_kernref_indexer_key_append_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("indexer_key_append_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_indexer_key_append_kernel_v0 ace_kref_indexer_key_append_kernel_v0{};

struct ace_kernref_iota_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("iota_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_iota_kernel_v0 ace_kref_iota_kernel_v0{};

struct ace_kernref_iota_pos_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("iota_pos_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_iota_pos_kernel_v0 ace_kref_iota_pos_kernel_v0{};

struct ace_kernref_kv_append_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("kv_append_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_kv_append_kernel_v0 ace_kref_kv_append_kernel_v0{};
struct ace_kernref_prefill_kv_append_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("prefill_kv_append_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_prefill_kv_append_kernel_v0 ace_kref_prefill_kv_append_kernel_v0{};

template <bool MULTI = false>
struct ace_kernref_kv_append_q8_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("kv_append_q8_kernel",
            ::strata::ace::detail::join_keys(::strata::ace::detail::value_key(MULTI)));
        return d;
    }
};
template <bool MULTI = false>
inline constexpr ace_kernref_kv_append_q8_kernel_v0<MULTI> ace_kref_kv_append_q8_kernel_v0{};

struct ace_kernref_kv_append_steps_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("kv_append_steps_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_kv_append_steps_kernel_v0 ace_kref_kv_append_steps_kernel_v0{};

struct ace_kernref_kv_gather_q8_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("kv_gather_q8_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_kv_gather_q8_kernel_v0 ace_kref_kv_gather_q8_kernel_v0{};

struct ace_kernref_kv_ring_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("kv_ring_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_kv_ring_kernel_v0 ace_kref_kv_ring_kernel_v0{};

struct ace_kernref_window_ids_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("window_ids_kernel", ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_window_ids_kernel_v0 ace_kref_window_ids_kernel_v0{};
struct ace_kernref_window_ids_floor_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("window_ids_floor_kernel", ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_window_ids_floor_kernel_v0 ace_kref_window_ids_floor_kernel_v0{};
struct ace_kernref_window_ids_floors_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("window_ids_floors_kernel", ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_window_ids_floors_kernel_v0 ace_kref_window_ids_floors_kernel_v0{};
struct ace_kernref_group_resident_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("group_resident_kernel", ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_group_resident_kernel_v0 ace_kref_group_resident_kernel_v0{};
struct ace_kernref_group_resident_wide_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("group_resident_wide_kernel", ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_group_resident_wide_kernel_v0 ace_kref_group_resident_wide_kernel_v0{};
struct ace_kernref_dense_steps_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("dense_steps_kernel", ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_dense_steps_kernel_v0 ace_kref_dense_steps_kernel_v0{};
struct ace_kernref_add_streams_broadcast_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("add_streams_broadcast_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_add_streams_broadcast_kernel_v0 ace_kref_add_streams_broadcast_kernel_v0{};

struct ace_kernref_ring_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("ring_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_ring_kernel_v0 ace_kref_ring_kernel_v0{};

struct ace_kernref_logits_nonfinite_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("logits_nonfinite_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_logits_nonfinite_kernel_v0 ace_kref_logits_nonfinite_kernel_v0{};

struct ace_kernref_moe_combine4_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("moe_combine4_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_moe_combine4_kernel_v0 ace_kref_moe_combine4_kernel_v0{};

template <int TD>
struct ace_kernref_native_down_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("native_down_kernel",
            ::strata::ace::detail::join_keys(::strata::ace::detail::value_key(TD)));
        return d;
    }
};
template <int TD>
inline constexpr ace_kernref_native_down_kernel_v0<TD> ace_kref_native_down_kernel_v0{};

template <int TD, int NT = 256, bool SKIP_HOT = false, bool NV16_SUB8 = false, bool HALO_SUB512 = false, int LNT = 4, bool R97_SUB8 = false, int MAX_CNT = 99999, bool FIXED_IQ = false>
struct ace_kernref_native_down_lds_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("native_down_lds_kernel",
            ::strata::ace::detail::join_keys(::strata::ace::detail::value_key(TD), ::strata::ace::detail::value_key(NT), ::strata::ace::detail::value_key(SKIP_HOT), ::strata::ace::detail::value_key(NV16_SUB8), ::strata::ace::detail::value_key(HALO_SUB512), ::strata::ace::detail::value_key(LNT), ::strata::ace::detail::value_key(R97_SUB8), ::strata::ace::detail::value_key(MAX_CNT), ::strata::ace::detail::value_key(FIXED_IQ)));
        return d;
    }
};
template <int TD, int NT = 256, bool SKIP_HOT = false, bool NV16_SUB8 = false, bool HALO_SUB512 = false, int LNT = 4, bool R97_SUB8 = false, int MAX_CNT = 99999, bool FIXED_IQ = false>
inline constexpr ace_kernref_native_down_lds_kernel_v0<TD, NT, SKIP_HOT, NV16_SUB8, HALO_SUB512, LNT, R97_SUB8, MAX_CNT, FIXED_IQ> ace_kref_native_down_lds_kernel_v0{};

template <int TD, bool SUB_DOWN = true, bool STAGE_TQ = false, bool NV16_SUB8 = false>
struct ace_kernref_native_down_multi_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("native_down_multi_kernel",
            ::strata::ace::detail::join_keys(::strata::ace::detail::value_key(TD), ::strata::ace::detail::value_key(SUB_DOWN), ::strata::ace::detail::value_key(STAGE_TQ), ::strata::ace::detail::value_key(NV16_SUB8)));
        return d;
    }
};
template <int TD, bool SUB_DOWN = true, bool STAGE_TQ = false, bool NV16_SUB8 = false>
inline constexpr ace_kernref_native_down_multi_kernel_v0<TD, SUB_DOWN, STAGE_TQ, NV16_SUB8> ace_kref_native_down_multi_kernel_v0{};

template <int TG>
struct ace_kernref_native_gu_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("native_gu_kernel",
            ::strata::ace::detail::join_keys(::strata::ace::detail::value_key(TG)));
        return d;
    }
};
template <int TG>
inline constexpr ace_kernref_native_gu_kernel_v0<TG> ace_kref_native_gu_kernel_v0{};

template <int TG, int SG, bool TI = false>
struct ace_kernref_native_gu_lds_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("native_gu_lds_kernel",
            ::strata::ace::detail::join_keys(::strata::ace::detail::value_key(TG), ::strata::ace::detail::value_key(SG), ::strata::ace::detail::value_key(TI)));
        return d;
    }
};
template <int TG, int SG, bool TI = false>
inline constexpr ace_kernref_native_gu_lds_kernel_v0<TG, SG, TI> ace_kref_native_gu_lds_kernel_v0{};

template <typename F, int NCOLS, int R>
struct ace_kernref_native_mmvq_wave_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("native_mmvq_wave_kernel",
            ::strata::ace::detail::join_keys(::strata::ace::detail::type_key<F>(), ::strata::ace::detail::value_key(NCOLS), ::strata::ace::detail::value_key(R)));
        return d;
    }
};
template <typename F, int NCOLS, int R>
inline constexpr ace_kernref_native_mmvq_wave_kernel_v0<F, NCOLS, R> ace_kref_native_mmvq_wave_kernel_v0{};

template <int NCOLS>
struct ace_kernref_mmvq_wave_q80_r1_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("native_mmvq_wave_kernel",
            ::strata::ace::detail::join_keys(std::string("SmallTraits<Q80Block,8>"),
                ::strata::ace::detail::value_key(NCOLS),
                ::strata::ace::detail::value_key(1)));
        return d;
    }
};
template <int NCOLS>
inline constexpr ace_kernref_mmvq_wave_q80_r1_v0<NCOLS> ace_kref_mmvq_wave_q80_r1_v0{};

/* 运行时 ncols 的 wave MMVQ（每 GGUF 类型一个内核）：键 = 类型号，第 6 实参 ncols 按值。 */
template <int TYPE>
struct ace_kernref_mmvq_dyn_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("native_mmvq_dyn_kernel",
            ::strata::ace::detail::join_keys(::strata::ace::detail::value_key(TYPE)));
        return d;
    }
};
template <int TYPE>
inline constexpr ace_kernref_mmvq_dyn_kernel_v0<TYPE> ace_kref_mmvq_dyn_kernel_v0{};

template <int NCOLS, int R, int L, bool STREAM = false>
struct ace_kernref_native_q8_0_packed_wave_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("native_q8_0_packed_wave_kernel",
            ::strata::ace::detail::join_keys(::strata::ace::detail::value_key(NCOLS), ::strata::ace::detail::value_key(R), ::strata::ace::detail::value_key(L), ::strata::ace::detail::value_key(STREAM)));
        return d;
    }
};
template <int NCOLS, int R, int L, bool STREAM = false>
inline constexpr ace_kernref_native_q8_0_packed_wave_kernel_v0<NCOLS, R, L, STREAM> ace_kref_native_q8_0_packed_wave_kernel_v0{};

template <int NCOLS, int R, int L>
struct ace_kernref_native_q8_0_packed_wave_smem_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("native_q8_0_packed_wave_smem_kernel",
            ::strata::ace::detail::join_keys(::strata::ace::detail::value_key(NCOLS), ::strata::ace::detail::value_key(R), ::strata::ace::detail::value_key(L)));
        return d;
    }
};
template <int NCOLS, int R, int L>
inline constexpr ace_kernref_native_q8_0_packed_wave_smem_kernel_v0<NCOLS, R, L> ace_kref_native_q8_0_packed_wave_smem_kernel_v0{};

struct ace_kernref_native_quantize_q8_1_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("native_quantize_q8_1_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_native_quantize_q8_1_kernel_v0 ace_kref_native_quantize_q8_1_kernel_v0{};

struct ace_kernref_native_swiglu_quantize_q8_1_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("native_swiglu_quantize_q8_1_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_native_swiglu_quantize_q8_1_kernel_v0 ace_kref_native_swiglu_quantize_q8_1_kernel_v0{};

template <int BlockSize>
struct ace_kernref_norm_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("norm",
            ::strata::ace::detail::join_keys(::strata::ace::detail::value_key(BlockSize)));
        return d;
    }
};
template <int BlockSize>
inline constexpr ace_kernref_norm_v0<BlockSize> ace_kref_norm_v0{};

template <int BlockSize>
struct ace_kernref_norm_grouped_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("norm_grouped",
            ::strata::ace::detail::join_keys(::strata::ace::detail::value_key(BlockSize)));
        return d;
    }
};
template <int BlockSize>
inline constexpr ace_kernref_norm_grouped_v0<BlockSize> ace_kref_norm_grouped_v0{};

struct ace_kernref_norm_rope_qk_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("norm_rope_qk_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_norm_rope_qk_kernel_v0 ace_kref_norm_rope_qk_kernel_v0{};

struct ace_kernref_post_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("post",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_post_v0 ace_kref_post_v0{};

struct ace_kernref_post_multi_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("post_multi",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_post_multi_v0 ace_kref_post_multi_v0{};

template <bool Fused>
struct ace_kernref_pre_gated_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("pre_gated",
            ::strata::ace::detail::join_keys(::strata::ace::detail::value_key(Fused)));
        return d;
    }
};
template <bool Fused>
inline constexpr ace_kernref_pre_gated_v0<Fused> ace_kref_pre_gated_v0{};

struct ace_kernref_q8_tile_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("q8_tile_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_q8_tile_kernel_v0 ace_kref_q8_tile_kernel_v0{};

struct ace_kernref_q8p_repack_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("q8p_repack_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_q8p_repack_kernel_v0 ace_kref_q8p_repack_kernel_v0{};

struct ace_kernref_quant_rows_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("quant_rows_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_quant_rows_kernel_v0 ace_kref_quant_rows_kernel_v0{};

struct ace_kernref_quantize_q8_1_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("quantize_q8_1_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_quantize_q8_1_kernel_v0 ace_kref_quantize_q8_1_kernel_v0{};

struct ace_kernref_rdna2_bf16_to_f32_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("rdna2_bf16_to_f32_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_rdna2_bf16_to_f32_kernel_v0 ace_kref_rdna2_bf16_to_f32_kernel_v0{};

struct ace_kernref_rdna2_f16_to_f32_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("rdna2_f16_to_f32_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_rdna2_f16_to_f32_kernel_v0 ace_kref_rdna2_f16_to_f32_kernel_v0{};

struct ace_kernref_reset_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("reset_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_reset_kernel_v0 ace_kref_reset_kernel_v0{};

template <int NT, bool AllowPartial = false>
struct ace_kernref_resident_plan_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("resident_plan_kernel",
            ::strata::ace::detail::join_keys(::strata::ace::detail::value_key(NT), ::strata::ace::detail::value_key(AllowPartial)));
        return d;
    }
};
template <int NT, bool AllowPartial = false>
inline constexpr ace_kernref_resident_plan_kernel_v0<NT, AllowPartial> ace_kref_resident_plan_kernel_v0{};

struct ace_kernref_resolve_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("resolve_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_resolve_kernel_v0 ace_kref_resolve_kernel_v0{};

struct ace_kernref_rms_quant_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("rms_quant_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_rms_quant_kernel_v0 ace_kref_rms_quant_kernel_v0{};

struct ace_kernref_rms_rep_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("rms_rep_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_rms_rep_kernel_v0 ace_kref_rms_rep_kernel_v0{};

template <bool TAB>
struct ace_kernref_rms_rope_rows_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("rms_rope_rows_kernel",
            ::strata::ace::detail::join_keys(::strata::ace::detail::value_key(TAB)));
        return d;
    }
};
template <bool TAB>
inline constexpr ace_kernref_rms_rope_rows_kernel_v0<TAB> ace_kref_rms_rope_rows_kernel_v0{};

struct ace_kernref_rope_inv_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("rope_inv_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_rope_inv_kernel_v0 ace_kref_rope_inv_kernel_v0{};

struct ace_kernref_rope_table_inv_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("rope_table_inv_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_rope_table_inv_kernel_v0 ace_kref_rope_table_inv_kernel_v0{};

template <int REG>
struct ace_kernref_route_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("route_kernel",
            ::strata::ace::detail::join_keys(::strata::ace::detail::value_key(REG)));
        return d;
    }
};
template <int REG>
inline constexpr ace_kernref_route_kernel_v0<REG> ace_kref_route_kernel_v0{};

template <int NE, int K>
struct ace_kernref_route_topk_logits_w64_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("route_topk_logits_w64",
            ::strata::ace::detail::join_keys(::strata::ace::detail::value_key(NE), ::strata::ace::detail::value_key(K)));
        return d;
    }
};
template <int NE, int K>
inline constexpr ace_kernref_route_topk_logits_w64_v0<NE, K> ace_kref_route_topk_logits_w64_v0{};

struct ace_kernref_sampler_greedy_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("sampler_greedy_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_sampler_greedy_kernel_v0 ace_kref_sampler_greedy_kernel_v0{};

struct ace_kernref_sampler_split_part_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("sampler_split_part_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_sampler_split_part_kernel_v0 ace_kref_sampler_split_part_kernel_v0{};

struct ace_kernref_sampler_split_merge_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("sampler_split_merge_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_sampler_split_merge_kernel_v0 ace_kref_sampler_split_merge_kernel_v0{};

struct ace_kernref_sampler_one_block_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("sampler_one_block_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_sampler_one_block_kernel_v0 ace_kref_sampler_one_block_kernel_v0{};

struct ace_kernref_sampler_greedy_merge_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("sampler_greedy_merge_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_sampler_greedy_merge_kernel_v0 ace_kref_sampler_greedy_merge_kernel_v0{};

struct ace_kernref_sampler_spec_verify_merge_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("sampler_spec_verify_merge_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_sampler_spec_verify_merge_kernel_v0 ace_kref_sampler_spec_verify_merge_kernel_v0{};

struct ace_kernref_sampler_coupled_stage_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("sampler_coupled_stage_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_sampler_coupled_stage_kernel_v0 ace_kref_sampler_coupled_stage_kernel_v0{};

struct ace_kernref_sampler_coupled_penalize_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("sampler_coupled_penalize_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_sampler_coupled_penalize_kernel_v0 ace_kref_sampler_coupled_penalize_kernel_v0{};

struct ace_kernref_sampler_coupled_merge_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("sampler_coupled_merge_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_sampler_coupled_merge_kernel_v0 ace_kref_sampler_coupled_merge_kernel_v0{};

struct ace_kernref_ple_postops_fused_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("ple_postops_fused_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_ple_postops_fused_kernel_v0 ace_kref_ple_postops_fused_kernel_v0{};

template <bool Q4>
struct ace_kernref_select_pair_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("select_pair_kernel",
            ::strata::ace::detail::join_keys(::strata::ace::detail::value_key(Q4)));
        return d;
    }
};
template <bool Q4>
inline constexpr ace_kernref_select_pair_kernel_v0<Q4> ace_kref_select_pair_kernel_v0{};

struct ace_kernref_select_walk_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("select_walk_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_select_walk_kernel_v0 ace_kref_select_walk_kernel_v0{};

struct ace_kernref_sigmoid_scale_rows_vec4_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("sigmoid_scale_rows_vec4_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_sigmoid_scale_rows_vec4_kernel_v0 ace_kref_sigmoid_scale_rows_vec4_kernel_v0{};

struct ace_kernref_swiglu_entries_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("swiglu_entries_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_swiglu_entries_kernel_v0 ace_kref_swiglu_entries_kernel_v0{};

struct ace_kernref_swiglu_il_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("swiglu_il_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_swiglu_il_kernel_v0 ace_kref_swiglu_il_kernel_v0{};

template <bool OUT_BF16 = false>
struct ace_kernref_swiglu_pair4_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("swiglu_pair4_kernel",
            ::strata::ace::detail::join_keys(::strata::ace::detail::value_key(OUT_BF16)));
        return d;
    }
};
template <bool OUT_BF16 = false>
inline constexpr ace_kernref_swiglu_pair4_kernel_v0<OUT_BF16> ace_kref_swiglu_pair4_kernel_v0{};

struct ace_kernref_swiglu_q8_1_entries_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("swiglu_q8_1_entries_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_swiglu_q8_1_entries_kernel_v0 ace_kref_swiglu_q8_1_entries_kernel_v0{};

struct ace_kernref_swiglu_quant_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("swiglu_quant_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_swiglu_quant_kernel_v0 ace_kref_swiglu_quant_kernel_v0{};

struct ace_kernref_tap_rows_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("tap_rows_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_tap_rows_kernel_v0 ace_kref_tap_rows_kernel_v0{};

struct ace_kernref_to_bf16_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("to_bf16_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_to_bf16_kernel_v0 ace_kref_to_bf16_kernel_v0{};

struct ace_kernref_to_f16_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("to_f16_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_to_f16_kernel_v0 ace_kref_to_f16_kernel_v0{};

struct ace_kernref_topk_merge_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("topk_merge_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_topk_merge_kernel_v0 ace_kref_topk_merge_kernel_v0{};

struct ace_kernref_topk_part_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("topk_part_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_topk_part_kernel_v0 ace_kref_topk_part_kernel_v0{};

struct ace_kernref_wait_flag_ge_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("wait_flag_ge_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_wait_flag_ge_kernel_v0 ace_kref_wait_flag_ge_kernel_v0{};

template <int BlockSize>
struct ace_kernref_weighted_rms_norm_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("weighted_rms_norm",
            ::strata::ace::detail::join_keys(::strata::ace::detail::value_key(BlockSize)));
        return d;
    }
};
template <int BlockSize>
inline constexpr ace_kernref_weighted_rms_norm_v0<BlockSize> ace_kref_weighted_rms_norm_v0{};

struct ace_kernref_row_top_prob_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("row_top_prob_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_row_top_prob_kernel_v0 ace_kref_row_top_prob_kernel_v0{};

struct ace_kernref_copy_row_to_first_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("copy_row_to_first_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_copy_row_to_first_kernel_v0 ace_kref_copy_row_to_first_kernel_v0{};

struct ace_kernref_mtp_select_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("mtp_select_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_mtp_select_kernel_v0 ace_kref_mtp_select_kernel_v0{};

struct ace_kernref_force_token_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("force_token_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_force_token_kernel_v0 ace_kref_force_token_kernel_v0{};

struct ace_kernref_map_ids_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("map_ids_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_map_ids_kernel_v0 ace_kref_map_ids_kernel_v0{};

struct ace_kernref_ident_hits_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("ident_hits_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_ident_hits_kernel_v0 ace_kref_ident_hits_kernel_v0{};

struct ace_kernref_or_u32_rows_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("or_u32_rows_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_or_u32_rows_kernel_v0 ace_kref_or_u32_rows_kernel_v0{};

struct ace_kernref_copy_from_mapped_multi_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("copy_from_mapped_multi_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_copy_from_mapped_multi_kernel_v0 ace_kref_copy_from_mapped_multi_kernel_v0{};

struct ace_kernref_gpu_stamp_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("gpu_stamp_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_gpu_stamp_kernel_v0 ace_kref_gpu_stamp_kernel_v0{};

struct ace_kernref_noop_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("noop_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_noop_kernel_v0 ace_kref_noop_kernel_v0{};

struct ace_kernref_wait_flag_ge_stamped_kernel_v0 {
    operator const void*() const {
        static const void* const d = ::strata::ace::detail::lookup_cached("wait_flag_ge_stamped_kernel",
            ::strata::ace::detail::join_keys());
        return d;
    }
};
inline constexpr ace_kernref_wait_flag_ge_stamped_kernel_v0 ace_kref_wait_flag_ge_stamped_kernel_v0{};

} // namespace strata::ace
