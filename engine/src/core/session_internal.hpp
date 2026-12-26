// src/core/session_internal.hpp - session.cpp / session_elastic.cpp 共享的弹性 GDN 池注册表。
#pragma once

#include "strata/core/vmm.hpp"

#include <cstdint>
#include <memory>
#include <vector>

namespace strata::core::detail {

struct GdnElasticPool {
    VmmRange range;
    uint64_t bytes = 0;
};

/// 进程级 STRATA_SLOT_GDN_ELASTIC 注册表：session_init 分配槽位，session_elastic.cpp 负责映射/回收。
struct GdnElasticRegistry {
    bool slot_enabled = false;
    std::vector<std::unique_ptr<GdnElasticPool>> pools;

    GdnElasticPool* get(int32_t idx) noexcept {
        if (idx < 0 || (size_t) idx >= pools.size()) return nullptr;
        return pools[(size_t) idx].get();
    }
};

GdnElasticRegistry& gdn_elastic_registry() noexcept;

}  // namespace strata::core::detail
