// src/core/session_elastic.cpp - STRATA_SLOT_GDN_ELASTIC 的 VMM 弹性 GDN 状态生命周期。
#include "session.hpp"
#include "strata/core/vmm.hpp"
#include "strata/platform/runtime.hpp"
#include "session_internal.hpp"
#include "layer.hpp"

#include <functional>

namespace strata::core::detail {

GdnElasticRegistry& gdn_elastic_registry() noexcept {
    static GdnElasticRegistry registry;
    return registry;
}

}  // namespace strata::core::detail

namespace strata::core {

void session_set_slot_gdn_elastic(bool enabled) { detail::gdn_elastic_registry().slot_enabled = enabled; }

bool session_slot_gdn_elastic() { return detail::gdn_elastic_registry().slot_enabled; }

bool session_gdn_elastic_is_mapped(const SessionState& s) {
    if (s.gdn_vmm_idx < 0) return true;
    const detail::GdnElasticPool* p = detail::gdn_elastic_registry().get(s.gdn_vmm_idx);
    if (!p || p->range.chunks() == 0) return true;
    return p->range.mapped_count() == p->range.chunks();
}

int64_t session_gdn_elastic_need(const SessionState& s) {
    if (s.gdn_vmm_idx < 0) return 0;
    const detail::GdnElasticPool* p = detail::gdn_elastic_registry().get(s.gdn_vmm_idx);
    if (!p) return 0;
    const int64_t tot = p->range.chunks();
    const int64_t cur = p->range.mapped_count();
    return tot > cur ? (tot - cur) : 0;
}

bool session_gdn_elastic_ensure(SessionState& s, const std::function<VmmChunk()>& take, bool sync) {
    if (s.gdn_vmm_idx < 0) return true;
    detail::GdnElasticPool* p = detail::gdn_elastic_registry().get(s.gdn_vmm_idx);
    if (!p || p->range.chunks() == 0) return true;
    if (p->range.mapped_count() == p->range.chunks()) return true;
    auto take_fn = [&]() -> VmmChunk { return take ? take() : 0; };
    if (!p->range.map_range(0, p->range.chunks(), take_fn)) return false;
    if (strata::rt::memset_async(s.gdn_state, 0, (size_t) p->bytes, nullptr) != strata::rt::Ok) return false;
    if (sync && strata::rt::device_sync() != strata::rt::Ok) return false;
    return true;
}

int64_t session_gdn_elastic_shrink(SessionState& s, const std::function<void(VmmChunk)>& give) {
    if (s.gdn_vmm_idx < 0) return 0;
    detail::GdnElasticPool* p = detail::gdn_elastic_registry().get(s.gdn_vmm_idx);
    if (!p) return 0;
    int64_t freed = 0;
    for (int64_t c = p->range.chunks() - 1; c >= 0; --c) {
        const VmmChunk h = p->range.unmap(c);
        if (h != 0) {
            if (give) give(h);
            else vmm_chunk_free(h);
            ++freed;
        }
    }
    return freed;
}

void session_gdn_elastic_release(SessionState& s) {
    if (s.gdn_vmm_idx < 0) return;
    const int32_t idx = s.gdn_vmm_idx;
    s.gdn_vmm_idx = -1;
    s.gdn_vmm_bytes = 0;
    auto& pools = detail::gdn_elastic_registry().pools;
    if ((size_t) idx < pools.size() && pools[(size_t) idx]) {
        pools[(size_t) idx]->range.release();
        pools[(size_t) idx].reset();
    }
    s.gdn_state = nullptr;
}

uint64_t session_gdn_elastic_mapped_bytes(const SessionState& s) {
    if (s.gdn_vmm_idx < 0) return 0;
    const detail::GdnElasticPool* p = detail::gdn_elastic_registry().get(s.gdn_vmm_idx);
    return p ? p->range.mapped_bytes() : 0;
}

uint64_t session_slot_gdn_elastic_mapped_bytes() {
    uint64_t total = 0;
    for (const auto& p : detail::gdn_elastic_registry().pools)
        if (p) total += p->range.mapped_bytes();
    return total;
}

}  // namespace strata::core
