// src/engine/runtime/vmm.cpp - 虚拟内存管理由 ACE 运行时统一提供。
//
// Strata 不再按 HIP/CUDA 后端或 GPU 架构编译设备专属 VMM 路径；
// 弹性 KV 等能力通过 strata::rt / ACE 的统一接口获取，未提供的后端返回不可用。
#include "strata/core/vmm.hpp"

namespace strata::core {
bool vmm_available() { return false; }
uint64_t vmm_granularity() { return 0; }
VmmChunk vmm_chunk_new() { return 0; }
void vmm_chunk_free(VmmChunk) {}
bool VmmRange::reserve(uint64_t) { return false; }
void VmmRange::release() {}
int64_t VmmRange::mapped_count() const { return 0; }
bool VmmRange::map_one(int64_t, VmmChunk) { return false; }
bool VmmRange::set_access(int64_t, int64_t) { return false; }
bool VmmRange::commit_run(int64_t, int64_t) { return false; }
VmmChunk VmmRange::unmap(int64_t) { return 0; }
}  // namespace strata::core
