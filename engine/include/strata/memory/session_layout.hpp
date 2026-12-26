// include/strata/memory/session_layout.hpp - 会话状态分配的统一布局计划。
//
// session_bytes / session_init / session_kv_host_bytes 都依赖同一份 qsa/gdn 槽位数与 ordinal 计算；
// SessionAllocPlan 把这份计算收口到 memory 层，避免三处各写一遍拓扑遍历与取整规则。
#pragma once

#include "strata/core/geometry.hpp"
#include "strata/model/model.hpp"

#include <algorithm>
#include <cstdint>

namespace strata::memory {

struct SessionAllocPlan {
    int64_t layer_lo = 0;
    int64_t layer_hi = 0;
    int64_t qsa_ord0 = 0;
    int64_t gdn_ord0 = 0;
    int64_t qsa_alloc = 0;
    int64_t gdn_alloc = 0;
    int64_t n_qsa_total = 0;
    int64_t q_range = 0;
    int64_t gdn_range = 0;
    int64_t extra_q = 0;
    int64_t extra_g = 0;
};

inline SessionAllocPlan plan_session_alloc(const strata::core::ModelGeometry& g, int64_t layer_lo, int64_t layer_hi,
                                           int64_t extra_q, int64_t extra_g) {
    if (layer_hi < 0 || layer_hi > g.n_layers) layer_hi = g.n_layers;
    if (layer_lo < 0) layer_lo = 0;
    const strata::model::ModelTopology topo(strata::model::model_spec_from_geometry(g));
    SessionAllocPlan p;
    p.layer_lo = layer_lo;
    p.layer_hi = layer_hi;
    p.extra_q = extra_q;
    p.extra_g = extra_g;
    p.q_range = topo.count_before(layer_hi, strata::model::StateKind::PagedKv) -
                topo.count_before(layer_lo, strata::model::StateKind::PagedKv);
    p.gdn_range = topo.count_before(layer_hi, strata::model::StateKind::Recurrent) -
                  topo.count_before(layer_lo, strata::model::StateKind::Recurrent);
    p.n_qsa_total = topo.layers(strata::model::StateKind::PagedKv);
    p.qsa_ord0 = topo.count_before(layer_lo, strata::model::StateKind::PagedKv);
    p.gdn_ord0 = topo.count_before(layer_lo, strata::model::StateKind::Recurrent);
    p.qsa_alloc = std::max<int64_t>(p.q_range, p.n_qsa_total > 0 ? 1 : 0) + extra_q;
    p.gdn_alloc = std::max<int64_t>(p.gdn_range, 0) + extra_g;
    return p;
}

}  // namespace strata::memory
