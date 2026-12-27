/* Strata ACE 设备库的 CPU 侧定义头。
 *
 * 同一份设备库源码（device_lib/*.inl）既用于 GPU JIT 注入（CMake 自动生成
 * 字符串注册源），也在此以匿名命名空间展开供 CPU 内核 TU 调用。 */
#pragma once

#include "ace.h"
#include <math.h>

namespace {
using namespace ace::cpu;
#include "device_lib/strata_ace_common.inl"
#include "device_lib/strata_ace_ext.inl"
#include "device_lib/strata_ace_rn.inl"
#include "device_lib/strata_ace_dequant.inl"
#include "device_lib/strata_ace_sampler.inl"
#include "device_lib/strata_ace_prefill_kv.inl"
}  // namespace
