// include/strata/quant/host_blocks.hpp - GGUF block layouts and codebooks for the host side.
// Strata 的量化块 ABI 只依赖公开头文件中的布局定义（与 ACE_KERNEL 共用同一份 ABI）。
#pragma once

#ifndef GGML_COMMON_DECL_CPP
#define GGML_COMMON_DECL_CPP 1
#endif
#ifndef GGML_COMMON_IMPL_CPP
#define GGML_COMMON_IMPL_CPP 1
#endif
#include "strata/quant/strata-quant-common.h"
#include "strata/quant/tq_blocks.hpp"
