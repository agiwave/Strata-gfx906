// src/core/block_types.cpp - 共享块状态类型的宿主辅助实现（非计算内核）。
#include "strata/core/block_types.hpp"

#include "strata/core/layout.hpp"
#include "strata/kernels/qsa.hpp"

namespace strata::core {

strata::kernels::QsaAttnPools qsa_attn_pools(const QsaState& st) {
    strata::kernels::QsaAttnPools pools;
    pools.storage = st.storage;
    pools.page_table = st.page_table;
    if (st.kv_hybrid) {
        pools.k_q = st.k_q;
        pools.k_scale = st.k_scale;
        pools.v_q4 = st.v_q4;
    } else if (st.kv_q4) {
        pools.k_q4 = st.k_q4;
        pools.v_q4 = st.v_q4;
    } else if (st.kv_int8) {
        pools.k_q = st.k_q;
        pools.v_q = st.v_q;
        pools.k_scale = st.k_scale;
        pools.v_scale = st.v_scale;
    } else {
        pools.k_pool = st.k_pool;
        pools.v_pool = st.v_pool;
    }
    return pools;
}

void qsa_kv_resolve(const QsaState& st, const ModelGeometry& g, const int32_t* ids, const int32_t* steps, int64_t n_q,
                    int64_t cap, void* stream) {
    if (st.kv_mode != 1) return;
    strata::kernels::kv_stream_resolve(st.map, qsa_attn_pools(st), st.host, qsa_kv_format(st), ids, steps, n_q, cap,
                                       qsa_shapes(g), stream);
}

}  // namespace strata::core
