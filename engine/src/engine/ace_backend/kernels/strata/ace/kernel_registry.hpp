// ACE 内核描述符注册基础设施（后端通用能力，不保存任何跨模块内核目录）。
//
// 每个计算模块在自己的 kernels/ace_kernel_table.cpp 中维护该模块的全部内核描述符、
// 参数适配器与形状过滤器，并导出唯一的模块内查询入口：
//     extern "C" const void* strata_ace_module_lookup_<module_id>(const char* base, const char* tkey);
// 只有模块自身首次查询时，才把该模块的描述符惰性注册到 ACE 网关；不存在全局内核表。
#pragma once

#include "ace.h"
#include "ace_runtime.h"

#include <mutex>

struct AceKernelDesc {
    ace_kernel_t (*get_kernel)(void);
    ace_dtype_t dtype;
    const int* arg_sizes;
    int nargs;
    void (*adapt)(void** args, void* scratch);
    ace_gateway_filter_fn filter;
    bool drop_shared;
};

struct DescKey {
    const char* base;
    const char* tkey;
    int index;
};

struct strata_ace_kernel_table_t {
    const AceKernelDesc* descs;
    int desc_count;
    const DescKey* keys;
    int key_count;
    const char* name;
};

// 一次性全局初始化（ACE 后端目录环境变量与通用设备库拉入）。
void strata_ace_runtime_init();

// 把一个模块描述符表中的内核注册到 ACE 网关；由模块首次查询时调用一次。
void strata_ace_table_register(const strata_ace_kernel_table_t* table);

// 在已注册的模块表中按 (内核名, 模板实参键) 查找描述符。
const void* strata_ace_table_lookup(const strata_ace_kernel_table_t* table, const char* base, const char* tkey);

// 模块表惰性查询入口的便捷实现。
inline const void* strata_ace_table_lookup_lazy(strata_ace_kernel_table_t* table, std::once_flag* once,
                                                const char* base, const char* tkey) {
    std::call_once(*once, [table]() { strata_ace_table_register(table); });
    return strata_ace_table_lookup(table, base, tkey);
}
