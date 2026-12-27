// src/module/module.cpp - 模块框架入口辅助实现。
#include "strata/module/module.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::module {

const ModuleInterface& require(ModuleId id) {
    const ModuleInterface* m = get(id);
    if (m == nullptr) {
        std::fprintf(stderr, "strata: module '%s' not found\n", id ? id : "(null)");
        std::abort();
    }
    return *m;
}

namespace {

// invoke 热路径缓存：直接映射 (module id, op name) -> 模块接口/op 编号。
// 避免每 token/每层重复扫描模块索引与 schema 字符串；线程本地、无锁、按键内容校验。
struct InvokeEntry {
    char id[40] = {};
    char op[48] = {};
    const ModuleInterface* module = nullptr;
    OpId oid = 0;
    bool valid = false;
    bool negative = false;
};

constexpr int kInvokeCacheSize = 64;
thread_local InvokeEntry g_invoke_cache[kInvokeCacheSize];

std::size_t key_hash(ModuleId id, const char* op) noexcept {
    std::uintptr_t h = reinterpret_cast<std::uintptr_t>(id);
    h ^= reinterpret_cast<std::uintptr_t>(op) * 0x9E3779B97F4A7C15ull;
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdull;
    return static_cast<std::size_t>((h ^ (h >> 33)) & (kInvokeCacheSize - 1));
}

bool key_matches(const InvokeEntry& e, ModuleId id, const char* op) noexcept {
    return e.valid && std::strcmp(e.id, id) == 0 && std::strcmp(e.op, op) == 0;
}

}  // namespace

std::uint32_t invoke(ModuleId id, const char* op, const void* args, void* stream) noexcept {
    if (id == nullptr || op == nullptr) return kNotFound;
    InvokeEntry& ce = g_invoke_cache[key_hash(id, op)];
    const ModuleInterface* m = nullptr;
    OpId oid = 0;
    if (key_matches(ce, id, op)) {
        if (ce.negative) return ce.module == nullptr ? kNotFound : kNotSupported;
        m = ce.module;
        oid = ce.oid;
    } else {
        m = get(id);
        if (m == nullptr) {
            ce = InvokeEntry{};
            std::snprintf(ce.id, sizeof ce.id, "%s", id);
            std::snprintf(ce.op, sizeof ce.op, "%s", op);
            ce.valid = true;
            ce.negative = true;
            ce.module = nullptr;
            return kNotFound;
        }
        oid = op_id(m->describe(), op);
        ce = InvokeEntry{};
        std::snprintf(ce.id, sizeof ce.id, "%s", id);
        std::snprintf(ce.op, sizeof ce.op, "%s", op);
        ce.valid = true;
        if (oid == 0) {
            ce.negative = true;
            ce.module = m;
            return kNotSupported;
        }
        ce.module = m;
        ce.oid = oid;
    }
    ComputeCall call;
    call.op = oid;
    call.args = args;
    call.stream = stream;
    return m->compute(nullptr, call);
}

}  // namespace strata::module
