// src/backends/ace/ace_launch.cpp - Strata ACE 唯一计算后端的内核启动运行时。
//
// 各计算模块的内核描述符表位于该模块私有的 kernels/ace_kernel_table.cpp；
// 本文件只保留后端通用的启动适配、描述符惰性注册与 ACE 网关调用，不保存全局内核表。
#include "ace.h"
#include "ace_runtime.h"
#include "strata/ace/kernel_registry.hpp"
#include "strata/platform/runtime.hpp"
#include "strata/core/arch_defaults.hpp"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <mutex>

extern "C" {
void strata_ace_kernels_devlib_pullin(void);
}

namespace strata { namespace ace {

bool ace_prefill_f16_active() {
    static std::atomic<int> cached[64];
    int dev = ::strata::rt::current_device();
    if (dev < 0 || dev >= 64) return true;
    const int c = cached[dev].load(std::memory_order_relaxed);
    if (c != 0) return c == 2;
    const char* e = std::getenv("STRATA_HIP_PROMPT_F16");
    ::strata::rt::DeviceProps p{};
    if (::strata::rt::get_device_properties(&p, dev) != ::strata::rt::Ok) {
        p.arch[0] = 0;
        p.integrated = 0;
    }
#if defined(_WIN32)
    constexpr bool kWin = true;
#else
    constexpr bool kWin = false;
#endif
    const bool on = strata::core::prompt_f16_resolve(e, p.arch, p.integrated != 0, kWin);
    cached[dev].store(on ? 2 : 1, std::memory_order_relaxed);
    return on;
}

struct LookupStat {
    std::atomic<unsigned long long> hit{0};
    std::atomic<unsigned long long> miss{0};
};
static LookupStat g_lookup;

} }  // namespace strata::ace

extern "C" int strata_ace_prefill_f16_active(void) {
    return strata::ace::ace_prefill_f16_active() ? 1 : 0;
}

void strata_ace_runtime_init() {
    static std::once_flag once;
    std::call_once(once, []() {
#ifdef STRATA_ACE_BACKEND_DIR
        if (!std::getenv("ACE_BACKEND_DIR") && STRATA_ACE_BACKEND_DIR[0])
            setenv("ACE_BACKEND_DIR", STRATA_ACE_BACKEND_DIR, 0);
#endif
        strata_ace_kernels_devlib_pullin();
    });
}

void strata_ace_table_register(const strata_ace_kernel_table_t* table) {
    strata_ace_runtime_init();
    if (!table || !table->descs) return;
    for (int i = 0; i < table->desc_count; ++i) {
        const AceKernelDesc& d = table->descs[i];
        ace_kernel_t k = d.get_kernel ? d.get_kernel() : nullptr;
        if (!k) {
            std::fprintf(stderr, "[ACE] kernel getter returned null in module %s desc %d\n",
                         table->name ? table->name : "?", i);
            continue;
        }
        ace_error_t e = ace_gateway_register_kernel((const void*)&table->descs[i], k, d.dtype,
                                                    d.arg_sizes, d.nargs, nullptr);
        if (e != ACE_OK)
            std::fprintf(stderr, "[ACE] register module %s desc %d failed: %s\n",
                         table->name ? table->name : "?", i, ace_error_string(e));
    }
}

const void* strata_ace_table_lookup(const strata_ace_kernel_table_t* table, const char* base,
                                    const char* tkey) {
    if (!table || !base) return nullptr;
    if (!tkey) tkey = "";
    for (int i = 0; i < table->key_count; ++i) {
        if (std::strcmp(table->keys[i].base, base) == 0 &&
            std::strcmp(table->keys[i].tkey, tkey) == 0) {
            strata::ace::g_lookup.hit.fetch_add(1, std::memory_order_relaxed);
            return (const void*)&table->descs[table->keys[i].index];
        }
    }
    strata::ace::g_lookup.miss.fetch_add(1, std::memory_order_relaxed);
    return nullptr;
}

extern "C" void strata_ace_launch_stats(unsigned long long* hit, unsigned long long* miss) {
    if (hit) *hit = strata::ace::g_lookup.hit.load(std::memory_order_relaxed);
    if (miss) *miss = strata::ace::g_lookup.miss.load(std::memory_order_relaxed);
}

extern "C" ace_error_t strata_ace_launch(const void* func,
                                         const size_t grid[3], const size_t block[3],
                                         void** args, size_t shared_mem, void* stream) {
    if (!func) {
        strata::rt::set_error(ACE_ERROR_INVALID);
        return ACE_ERROR_INVALID;
    }
    const AceKernelDesc* d = (const AceKernelDesc*)func;
    if (d->filter && !d->filter(func, grid, block, args, shared_mem, stream)) {
        if (std::getenv("STRATA_ACE_DEBUG"))
            std::fprintf(stderr, "[ACE] filter rejected kernel descriptor (nargs=%d)\n", d->nargs);
        strata::rt::set_error(ACE_ERROR_NOT_SUPPORTED);
        return ACE_ERROR_NOT_SUPPORTED;
    }
    if (d->nargs < 0 || d->nargs > 32) {
        strata::rt::set_error(ACE_ERROR_INVALID);
        return ACE_ERROR_INVALID;
    }
    // 适配器读取的是调用方原始参数列表（runtime 的 LaunchArgs 固定 32 槽并清零），
    // 之后才按描述符的 nargs/arg_sizes 打包成 ACE 内核参数。
    void* raw[32];
    for (int i = 0; i < 32; ++i) raw[i] = args ? args[i] : nullptr;
    alignas(16) unsigned char scratch[8192];
    if (d->adapt) d->adapt(raw, scratch);
    void* local[32];
    for (int i = 0; i < 32; ++i) local[i] = (i < d->nargs) ? raw[i] : nullptr;
    const size_t smem = (d->adapt && d->drop_shared) ? 0 : shared_mem;
    ace_error_t e = ace_gateway_launch_on_stream(func, grid, block, local, smem,
                                                 (ace_stream_t)stream, nullptr);
    if (e != ACE_OK) {
        strata::rt::set_error(e);
        if (std::getenv("STRATA_ACE_DEBUG")) {
            std::fprintf(stderr, "[ACE] launch failed kernel descriptor %p: %s "
                                 "(grid=%zu,%zu,%zu block=%zu,%zu,%zu)\n",
                         func, ace_error_string(e), grid[0], grid[1], grid[2],
                         block[0], block[1], block[2]);
        }
    }
    return e;
}
