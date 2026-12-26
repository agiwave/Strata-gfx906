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

std::uint32_t invoke(ModuleId id, const char* op, const void* args, void* stream) noexcept {
    const ModuleInterface* m = get(id);
    if (m == nullptr || op == nullptr) return kNotFound;
    const OpId oid = op_id(m->describe(), op);
    if (oid == 0) return kNotSupported;
    ComputeCall call;
    call.op = oid;
    call.args = args;
    call.stream = stream;
    return m->compute(nullptr, call);
}

}  // namespace strata::module
