// src/module/module.cpp - 模块框架入口辅助实现。
#include "strata/module/module.hpp"

#include <cstdio>
#include <cstdlib>

namespace strata::module {

const ModuleInterface& require(ModuleId id) {
    const ModuleInterface* m = get(id);
    if (m == nullptr) {
        std::fprintf(stderr, "strata: module '%s' not found\n", id ? id : "(null)");
        std::abort();
    }
    return *m;
}

}  // namespace strata::module
