// include/strata/core/device_cpu.hpp - the CPU pool as a DeviceBackend (docs/MULTI_DEVICE_ARCHITECTURE.md 3.2).
// Host memory backend: malloc/free/copy, zero-copy compute (mmap-style host access), warm is a no-op for
// host memory.  Expert and PLE compute are attached by the engine's CPU expert pool in stage C; until then
// compute_experts reports that it is not attached instead of silently dropping results.
#pragma once

#include <cstring>
#include <cstdlib>
#include <string>
#include <vector>

#include "strata/core/device_backend.hpp"

namespace strata::core {

class CpuDevice final : public DeviceBackend {
public:
    explicit CpuDevice(uint64_t mem_total = 0) {
        caps_.kind = DeviceKind::Cpu;
        caps_.ordinal = 0;
        caps_.name = "cpu";
        caps_.mem_total = mem_total;
        caps_.unified = true;
        caps_.features = {"zero_copy"};
    }

    const DeviceCaps& caps() const override { return caps_; }
    uint64_t free_bytes() override {
        const uint64_t used = reserved_;
        return caps_.mem_total > used ? caps_.mem_total - used : 0;
    }
    bool reserve(uint64_t bytes) override {
        if (bytes > free_bytes()) return false;
        reserved_ += bytes;
        return true;
    }
    void release(uint64_t bytes) override { reserved_ = bytes > reserved_ ? 0 : reserved_ - bytes; }

    DeviceBlock alloc(uint64_t bytes) override {
        if (bytes == 0) return nullptr;
        return std::calloc(1, (size_t) bytes);
    }
    void free_block(DeviceBlock b) override { std::free(b); }
    bool copy_h2d(DeviceBlock dst, const void* src, uint64_t bytes) override {
        if (!dst || (!src && bytes)) return false;
        std::memcpy(dst, src, (size_t) bytes);
        return true;
    }
    bool copy_d2h(void* dst, DeviceBlock src, uint64_t bytes) override {
        if (!src || (!dst && bytes)) return false;
        std::memcpy(dst, src, (size_t) bytes);
        return true;
    }
    const void* device_alias(DeviceBlock b) override { return b; }
    bool zero_copy_compute() const override { return true; }
    void warm(const std::vector<DeviceBlock>&) override {}

    bool compute_experts(const ExpertJob&, std::string& err) override {
        err = "CPU expert compute is not attached to the DeviceBackend yet (stage C)";
        return false;
    }
    bool gather_ple_rows(const PleJob&, std::string& err) override {
        err = "CPU PLE gather is not attached to the DeviceBackend yet (stage C)";
        return false;
    }

    void* stream() override { return nullptr; }
    void sync() override {}
    bool record_event(void**) override { return false; }
    bool wait_event(void*) override { return false; }

private:
    DeviceCaps caps_;
    uint64_t reserved_ = 0;
};

}  // namespace strata::core
