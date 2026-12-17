// src/core/hip_peer_helper.cu - a local HIP peer device helper for the device-role policy.
//
// The hot device (for example CUDA GPU 0) keeps its own expert cache.  This process owns a second,
// HIP device (any supported Radeon/MI card): it loads the cold expert blobs and the PLE table into
// that card's VRAM, and serves expert layers and PLE row gathers through a shared-memory region.
// There is no socket and no network traffic: activations, ids and results cross through mapped host
// memory, and the helper copies them to/from its own VRAM over PCIe.
#include "strata/core/peer_helper_ipc.hpp"
#include "strata/core/arch_defaults.hpp"

#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/ple.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/s2_expert_grouped.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <sys/syscall.h>
#include <linux/futex.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace {

using namespace strata::core::peer;
using strata::kernels::PLE_HEAD_DIM;
using strata::kernels::PLE_N_HEADS;
using strata::kernels::PLE_ROW_BYTES;
constexpr int64_t H = strata::kernels::cpu::H;
constexpr int64_t FF = strata::kernels::cpu::FF;
constexpr int CAP = kMaxEntries;

struct HelperMeta {
    unsigned long long ptr[CAP];
    int32_t start[CAP + 1];
    int32_t dst[CAP];
    int32_t tok[CAP];
    int32_t count;
};

__global__ void gather_ple_rows_kernel(const uint8_t* __restrict__ table, uint64_t table_rows, uint32_t row_bytes,
                                       const uint32_t* __restrict__ rows, int n_rows, uint8_t* __restrict__ out) {
    const int i = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n_rows) return;
    uint8_t* o = out + (size_t) i * row_bytes;
    const uint32_t r = rows[i];
    if ((uint64_t) r >= table_rows) {
        for (uint32_t b = 0; b < row_bytes / 18; ++b) {
            uint8_t* blk = o + (size_t) b * 18;
            blk[0] = 0;
            blk[1] = 0;
            for (int j = 0; j < 16; ++j) blk[2 + j] = 0x88;
        }
        return;
    }
    const uint8_t* src = table + (size_t) r * row_bytes;
    for (uint32_t j = 0; j < row_bytes; ++j) o[j] = src[j];
}

// Fused IQ4_NL PLE row gather + dequant: one 160-thread CTA per row reads the table row directly
// and writes the 160 float values, removing the intermediate raw buffer, one kernel launch and one
// pass over pinned host memory.  Bitwise identical to gather_ple_rows_kernel + ple_iq4nl_dequant.
__device__ __constant__ int8_t kPleIq4Nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
__global__ void gather_ple_iq4nl_dequant_kernel(const uint8_t* __restrict__ table, uint64_t table_rows,
                                                const uint32_t* __restrict__ rows, int n_rows,
                                                float* __restrict__ out) {
    const int r = (int) blockIdx.x;
    const int e = (int) threadIdx.x;
    if (r >= n_rows || e >= (int) PLE_HEAD_DIM) return;
    float* o = out + (size_t) r * PLE_HEAD_DIM;
    const uint32_t row = rows[r];
    if ((uint64_t) row >= table_rows) { o[e] = 0.0f; return; }
    const uint8_t* src = table + (size_t) row * (size_t) PLE_ROW_BYTES;
    const int b = e >> 5, j = e & 31;
    const uint8_t* blk = src + b * 18;
    const float d = strata::kernels::f32_from_f16((uint16_t) (blk[0] | (blk[1] << 8)));
    const uint8_t q = blk[2 + (j & 15)];
    o[e] = d * (float) kPleIq4Nl[j < 16 ? (q & 15) : (q >> 4)];
}

bool hip_ok(hipError_t e, const char* what, std::string& err) {
    if (e == hipSuccess) return true;
    err = std::string("HIP peer helper: ") + what + ": " + hipGetErrorString(e);
    return false;
}

std::string dirname_of(const std::string& path) {
    const size_t p = path.find_last_of('/');
    return p == std::string::npos ? std::string() : path.substr(0, p + 1);
}

struct MappedFile {
    void* ptr = nullptr;
    size_t bytes = 0;
    int fd = -1;
    MappedFile() = default;
    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;
    MappedFile(MappedFile&& o) noexcept : ptr(o.ptr), bytes(o.bytes), fd(o.fd) { o.ptr = nullptr; o.bytes = 0; o.fd = -1; }
    MappedFile& operator=(MappedFile&& o) noexcept {
        if (this != &o) {
            release();
            ptr = o.ptr; bytes = o.bytes; fd = o.fd;
            o.ptr = nullptr; o.bytes = 0; o.fd = -1;
        }
        return *this;
    }
    ~MappedFile() { release(); }
    void release() {
        if (ptr) munmap(ptr, bytes);
        if (fd >= 0) ::close(fd);
        ptr = nullptr; bytes = 0; fd = -1;
    }
    /// Give the copied clean pages back to the OS right away instead of holding tens of GiB of
    /// page cache beside the engine's own host memory (the helper copies the blob to VRAM once).
    void drop_cache(uint64_t off = 0, uint64_t len = 0) {
        if (ptr) {
            const uint64_t page = 4096;
            const uint64_t lo = off & ~(page - 1);
            const uint64_t hi = len == 0 ? (uint64_t) bytes : std::min<uint64_t>((uint64_t) bytes, off + len);
            if (hi > lo) {
                madvise((uint8_t*) ptr + lo, (size_t) (hi - lo), MADV_DONTNEED);
#if defined(POSIX_FADV_DONTNEED)
                if (fd >= 0) posix_fadvise(fd, (off_t) lo, (off_t) (hi - lo), POSIX_FADV_DONTNEED);
#endif
            }
        }
    }
};

bool map_file(const std::string& path, MappedFile& out, std::string& err) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        err = "HIP peer helper: cannot open " + path + ": " + std::strerror(errno);
        return false;
    }
    struct stat st{};
    if (fstat(fd, &st) != 0) {
        err = "HIP peer helper: cannot stat " + path;
        ::close(fd);
        return false;
    }
    out.bytes = (size_t) st.st_size;
    out.ptr = mmap(nullptr, out.bytes, PROT_READ, MAP_PRIVATE, fd, 0);
    if (out.ptr == MAP_FAILED) {
        out.ptr = nullptr;
        err = "HIP peer helper: cannot map " + path;
        ::close(fd);
        return false;
    }
    out.fd = fd;   // kept for posix_fadvise(DONTNEED) after the copy
    return true;
}

void helper_sleep() { std::this_thread::sleep_for(std::chrono::microseconds(50)); }

} // namespace

int main() {
    const char* shm_name = std::getenv("STRATA_HIP_HELPER_SHM");
    const char* pack = std::getenv("STRATA_HIP_HELPER_PACK");
    const char* native_path = std::getenv("STRATA_HIP_HELPER_NATIVE");
    const char* ple_path = std::getenv("STRATA_HIP_HELPER_PLE_GGUF");
    const char* ple_env = std::getenv("STRATA_HIP_HELPER_PLE");
    const bool ple_on = !(ple_env != nullptr && ple_env[0] == '0');
    if (!shm_name || !shm_name[0] || !pack || !pack[0] || !native_path || !native_path[0] ||
        (ple_on && (!ple_path || !ple_path[0]))) {
        std::fprintf(stderr, "HIP peer helper: STRATA_HIP_HELPER_SHM/PACK/NATIVE%s are required\n",
                     ple_on ? "/PLE_GGUF" : "");
        return 2;
    }
    const int fd = shm_open(shm_name, O_RDWR, 0600);
    if (fd < 0) {
        std::fprintf(stderr, "HIP peer helper: shm_open(%s): %s\n", shm_name, std::strerror(errno));
        return 2;
    }
    void* p = mmap(nullptr, sizeof(Shm), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    ::close(fd);
    if (p == MAP_FAILED) {
        std::fprintf(stderr, "HIP peer helper: mmap: %s\n", std::strerror(errno));
        return 2;
    }
    Shm* shm = (Shm*) p;
    auto fail = [&](const std::string& msg) {
        shm->status.store(-1, std::memory_order_release);
        std::snprintf(shm->error, sizeof(shm->error), "%s", msg.c_str());
        shm->ready.store(1, std::memory_order_release);
        std::fprintf(stderr, "%s\n", msg.c_str());
        return 1;
    };
    if (shm->magic != kMagic) return fail("HIP peer helper: bad shared-memory magic");
    if (shm->layers <= 0 || shm->layers > kMaxLayers || shm->experts <= 0 || shm->experts > kMaxExperts ||
        shm->n_embd != (int32_t) H || shm->n_ff != (int32_t) FF) {
        return fail("HIP peer helper: model geometry does not match the compiled helper geometry");
    }

    hipDeviceProp_t prop{};
    std::string err;
    if (!hip_ok(hipSetDevice(0), "hipSetDevice", err)) return fail(err);
    if (!hip_ok(hipGetDeviceProperties(&prop, 0), "device query", err)) return fail(err);
    // Apply this card's exact speed defaults before any kernel reads a switch.
    strata::core::apply_arch_defaults(prop.gcnArchName, prop.integrated != 0, 0, true);
    // The helper runs one layer's experts per call: the one-pass SwiGLU + q8_1 kernel removes a
    // launch and a pass over the intermediate rows from every round trip.  A user setting wins.
    setenv("STRATA_HIP_SWIGLU_FUSED", "1", 0);
    std::fprintf(stderr, "HIP peer helper: device %s (%.2f GiB VRAM)\n", prop.name,
                 (double) prop.totalGlobalMem / 1073741824.0);

    std::string lay_err;
    if (!strata::kernels::cpu::expert_layout_load(pack, shm->layers, shm->experts, lay_err)) {
        return fail("HIP peer helper: " + lay_err);
    }
    const auto& lay = strata::kernels::cpu::expert_layout();
    if (!lay.native || lay.gguf_off.size() != (size_t) (3 * shm->layers)) {
        return fail("HIP peer helper: only native GGUF expert packs are supported");
    }

    // ---------------- PLE table ----------------
    uint64_t ple_rows = 0;
    uint8_t* d_ple_table = nullptr;
    if (ple_on) {
        strata::GgufFile gf(ple_path);
        const strata::TensorInfo* t = gf.find("per_layer_token_embd.weight");
        if (t == nullptr) return fail("HIP peer helper: per_layer_token_embd.weight is not in the PLE GGUF");
        if (std::strcmp(t->type_name(), "IQ4_NL") != 0) return fail("HIP peer helper: only IQ4_NL PLE tables are supported");
        if (t->shape.size() != 2 || t->shape[0] != (uint64_t) PLE_HEAD_DIM)
            return fail("HIP peer helper: PLE tensor shape does not match this build's PLE_HEAD_DIM");
        ple_rows = t->shape[1];
        const uint64_t row_bytes = (uint64_t) PLE_ROW_BYTES;
        if (ple_rows > UINT64_MAX / row_bytes) return fail("HIP peer helper: PLE table size overflow");
        const uint64_t table_bytes = ple_rows * row_bytes;
        const uint64_t off = gf.data_start() + t->offset;
        if (off + table_bytes > gf.file_size()) return fail("HIP peer helper: PLE table is past the GGUF end");
        MappedFile mf;
        if (!map_file(ple_path, mf, err)) return fail(err);
        if (!hip_ok(hipMalloc((void**) &d_ple_table, (size_t) table_bytes), "PLE table VRAM", err)) return fail(err);
        if (!hip_ok(hipMemcpy(d_ple_table, (const uint8_t*) mf.ptr + off, (size_t) table_bytes, hipMemcpyHostToDevice),
                    "PLE table copy", err)) return fail(err);
        if (!hip_ok(hipDeviceSynchronize(), "PLE load sync", err)) return fail(err);
        mf.drop_cache(off, table_bytes);   // the table is in VRAM now: do not keep 10+ GiB of page cache
    } else {
        std::fprintf(stderr, "HIP peer helper: PLE stays on the CPU, not loading the PLE table\n");
    }

    // ---------------- cold experts ----------------
    const size_t n_pairs = (size_t) shm->layers * (size_t) shm->experts;
    std::vector<uint64_t> pair_off(n_pairs, ~0ull);
    std::vector<int64_t> pair_layer(n_pairs, -1), pair_expert(n_pairs, -1);
    uint64_t total_expert_bytes = 0;
    size_t n_claimed = 0;
    for (int32_t l = 0; l < shm->layers; ++l) {
        const auto& fm = lay.fmt[(size_t) l];
        if (fm.had_gu || fm.had_d || fm.tail_off != 0) {
            return fail("HIP peer helper: Hadamard-folded / NVFP4-tail experts are not supported yet");
        }
        for (int32_t e = 0; e < shm->experts; ++e) {
            if (!shm->claimed[(size_t) l * (size_t) shm->experts + (size_t) e]) continue;
            const size_t idx = (size_t) l * (size_t) shm->experts + (size_t) e;
            pair_off[idx] = total_expert_bytes;
            pair_layer[idx] = l;
            pair_expert[idx] = e;
            total_expert_bytes += (lay.blob_bytes(l) + 255) & ~(uint64_t) 255;
            ++n_claimed;
        }
    }
    uint8_t* d_experts = nullptr;
    if (total_expert_bytes > 0 && !hip_ok(hipMalloc((void**) &d_experts, (size_t) total_expert_bytes), "expert arena", err))
        return fail(err);

    {
        const std::string dir = dirname_of(native_path);
        std::map<std::string, MappedFile> maps;
        for (int32_t l = 0; l < shm->layers; ++l) {
            const auto& fm = lay.fmt[(size_t) l];
            const uint64_t per[3] = {fm.up_off, fm.up_off, lay.bytes[(size_t) l] - fm.down_off};
            const uint64_t dst_off[3] = {0, fm.up_off, fm.down_off};
            for (int32_t e = 0; e < shm->experts; ++e) {
                const size_t idx = (size_t) l * (size_t) shm->experts + (size_t) e;
                if (pair_off[idx] == ~0ull) continue;
                for (int r = 0; r < 3; ++r) {
                    const size_t ridx = (size_t) (3 * l + r);
                    const std::string path = (lay.gguf_file.size() > ridx && !lay.gguf_file[ridx].empty())
                                                 ? dir + lay.gguf_file[ridx] : native_path;
                    auto it = maps.find(path);
                    if (it == maps.end()) {
                        MappedFile mf;
                        if (!map_file(path, mf, err)) return fail(err);
                        it = maps.emplace(path, std::move(mf)).first;
                    }
                    const uint64_t src = lay.gguf_off[ridx] + (uint64_t) e * per[r];
                    if (src + per[r] > it->second.bytes) return fail("HIP peer helper: expert slice is past the GGUF end");
                    if (!hip_ok(hipMemcpy(d_experts + pair_off[idx] + dst_off[r],
                                          (const uint8_t*) it->second.ptr + src, (size_t) per[r],
                                          hipMemcpyHostToDevice), "expert copy", err)) return fail(err);
                }
            }
        }
        if (!hip_ok(hipDeviceSynchronize(), "expert load sync", err)) return fail(err);
        for (auto& kv : maps) kv.second.drop_cache();
    }

    // ---------------- compute buffers ----------------
    float* d_x = nullptr;
    float* d_out = nullptr;
    void* d_q8 = nullptr;
    void* d_scratch = nullptr;
    HelperMeta* d_meta = nullptr;
    uint32_t* d_ple_rows = nullptr;
    uint8_t* d_ple_raw = nullptr;
    float* d_ple_out = nullptr;
    // Pinned host staging: the shared-memory region is pageable, so copy through pinned buffers and run the
    // uploads, kernels and downloads on one stream with a single synchronize.
    float* h_x_pin = nullptr;
    uint8_t* h_q8_pin = nullptr;
    HelperMeta* h_meta_pin = nullptr;
    float* h_out_pin = nullptr;
    uint32_t* h_ple_rows_pin = nullptr;
    uint8_t* h_ple_raw_pin = nullptr;
    float* h_ple_out_pin = nullptr;
    const size_t scratch = std::max<size_t>((size_t) strata::kernels::moe_hit_grouped_scratch_bytes(CAP, H, FF),
                                            (size_t) strata::kernels::native_expert_scratch_bytes(CAP, FF));
    bool ok = hip_ok(hipMalloc((void**) &d_x, (size_t) kMaxTok * H * sizeof(float)), "x", err) &&
              hip_ok(hipMalloc((void**) &d_out, (size_t) CAP * H * sizeof(float)), "out", err) &&
              hip_ok(hipMalloc(&d_q8, (size_t) kMaxTok * (H / 32) * 36), "q8", err) &&
              hip_ok(hipMalloc(&d_scratch, scratch), "scratch", err) &&
              hip_ok(hipMalloc((void**) &d_meta, sizeof(HelperMeta)), "meta", err) &&
              hip_ok(hipHostMalloc((void**) &h_x_pin, (size_t) kMaxTok * H * sizeof(float), hipHostMallocDefault), "x pin", err) &&
              hip_ok(hipHostMalloc((void**) &h_q8_pin, (size_t) kMaxTok * (H / 32) * 36, hipHostMallocDefault), "q8 pin", err) &&
              hip_ok(hipHostMalloc((void**) &h_meta_pin, sizeof(HelperMeta), hipHostMallocDefault), "meta pin", err) &&
              hip_ok(hipHostMalloc((void**) &h_out_pin, (size_t) CAP * H * sizeof(float), hipHostMallocDefault), "out pin", err) &&
              (!ple_on ||
               (hip_ok(hipMalloc((void**) &d_ple_rows, (size_t) kMaxTok * PLE_N_HEADS * sizeof(uint32_t)), "ple rows", err) &&
                hip_ok(hipMalloc((void**) &d_ple_raw, (size_t) kMaxTok * PLE_N_HEADS * PLE_ROW_BYTES), "ple raw", err) &&
                hip_ok(hipMalloc((void**) &d_ple_out, (size_t) kMaxTok * PLE_N_HEADS * PLE_HEAD_DIM * sizeof(float)), "ple out", err) &&
                hip_ok(hipHostMalloc((void**) &h_ple_rows_pin, (size_t) kMaxTok * PLE_N_HEADS * sizeof(uint32_t), hipHostMallocDefault), "ple rows pin", err) &&
                hip_ok(hipHostMalloc((void**) &h_ple_raw_pin, (size_t) kMaxTok * PLE_N_HEADS * PLE_ROW_BYTES, hipHostMallocDefault), "ple raw pin", err) &&
                hip_ok(hipHostMalloc((void**) &h_ple_out_pin, (size_t) kMaxTok * PLE_N_HEADS * PLE_HEAD_DIM * sizeof(float), hipHostMallocDefault), "ple out pin", err)));
    if (!ok) return fail(err);

    shm->ple_table_rows = ple_on ? (int32_t) ple_rows : 0;
    shm->ple_head_dim = ple_on ? PLE_HEAD_DIM : 0;
    shm->ple_row_bytes = ple_on ? PLE_ROW_BYTES : 0;
    shm->ple_format = ple_on ? 1 : 0;
    shm->status.store(0, std::memory_order_release);
    shm->ready.store(1, std::memory_order_release);
    // Stream sync on ROCm can go through a kernel-driver wait; polling the stream keeps the helper's
    // short round trips on the CPU spin path (STRATA_HIP_HELPER_SPIN=0 restores the blocking sync).
    const bool spin_sync = [] {
        const char* v = std::getenv("STRATA_HIP_HELPER_SPIN");
        return !(v != nullptr && v[0] == '0');
    }();
    const bool evon = std::getenv("STRATA_HIP_HELPER_TIMING") != nullptr;
    hipEvent_t ge0 = nullptr, ge1 = nullptr;
    if (evon) { hipEventCreate(&ge0); hipEventCreate(&ge1); }
    uint64_t ple_calls = 0, ple_tot_us = 0, ple_sync_us = 0, ple_gpu_us = 0;
    std::fprintf(stderr, "HIP peer helper: loaded %zu cold experts (%.2f GiB) and PLE table (%llu rows, %.2f GiB)\n",
                 n_claimed, (double) total_expert_bytes / 1073741824.0, (unsigned long long) ple_rows,
                 (double) ple_rows * PLE_ROW_BYTES / 1073741824.0);

    uint32_t last_seq = 0;
    auto spin_until = std::chrono::steady_clock::now();
    while (!shm->stop.load(std::memory_order_acquire)) {
        const uint32_t seq = shm->cmd_seq.load(std::memory_order_acquire);
        if (seq == last_seq) {
            if (std::chrono::steady_clock::now() < spin_until) {
#if defined(__x86_64__) || defined(__i386__)
                __builtin_ia32_pause();
#endif
                continue;
            }
            helper_sleep();
            continue;
        }
        last_seq = seq;
        spin_until = std::chrono::steady_clock::now() + std::chrono::milliseconds(2);
        const int32_t cmd = shm->cmd.load(std::memory_order_relaxed);
        if (cmd == kCmdQuit) break;
        shm->status.store(0, std::memory_order_relaxed);
        if (cmd == kCmdExperts) {
            const auto t_start = std::chrono::steady_clock::now();
            const int32_t layer = shm->layer;
            const int32_t n_tok = shm->n_tok;
            const int32_t k = shm->k;
            const int n = n_tok * k;
            if (layer < 0 || layer >= shm->layers || n_tok <= 0 || n_tok > kMaxTok || n <= 0 || n > CAP) {
                shm->status.store(-1, std::memory_order_release);
                std::snprintf(shm->error, sizeof(shm->error), "HIP peer helper: invalid expert request");
            } else {
                const auto& fm = lay.fmt[(size_t) layer];
                HelperMeta meta{};
                // Fixed arrays instead of per-call heap vectors: the helper handles this command
                // on every layer-window, and the many small allocations cost a large part of the
                // host-side submit time (~20 us of a ~135 us round trip).
                int32_t own[CAP];
                int32_t slot[CAP];
                int32_t group_ids[CAP];
                int32_t group_head[CAP];
                int32_t group_tail[CAP];
                int32_t next[CAP];
                int ng = 0;
                int own_n = 0;
                for (int i = 0; i < n; ++i) {
                    int32_t o = 0;
                    if (shm->allowed[i]) {
                        const int32_t e = shm->ids[i];
                        if (e >= 0 && e < shm->experts) {
                            const size_t idx = (size_t) layer * (size_t) shm->experts + (size_t) e;
                            if (pair_off[idx] != ~0ull) o = 1;
                        }
                    }
                    own[i] = o;
                    slot[i] = o ? own_n++ : -1;
                    next[i] = -1;
                }
                for (int i = 0; i < n; ++i) {
                    if (!own[i]) continue;
                    const int32_t e = shm->ids[i];
                    int g = -1;
                    for (int j = 0; j < ng; ++j)
                        if (group_ids[j] == e) { g = j; break; }
                    if (g < 0) {
                        g = ng++;
                        group_ids[g] = e;
                        group_head[g] = i;
                        group_tail[g] = i;
                    } else {
                        next[group_tail[g]] = i;
                        group_tail[g] = i;
                    }
                }
                int entries = 0;
                for (int g = 0; g < ng; ++g) {
                    const int32_t e = group_ids[g];
                    const size_t idx = (size_t) layer * (size_t) shm->experts + (size_t) e;
                    meta.ptr[g] = (unsigned long long) (d_experts + pair_off[idx]);
                    meta.start[g] = entries;
                    for (int32_t i = group_head[g]; i >= 0; i = next[i]) {
                        meta.dst[entries] = slot[i];
                        meta.tok[entries] = i / k;
                        ++entries;
                    }
                }
                meta.start[ng] = entries;
                meta.count = ng;
                auto us_since = [](std::chrono::steady_clock::time_point t) {
                    return (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t).count();
                };
                shm->last_us_host = us_since(t_start);
                shm->last_us_gpu = 0;
                if (entries > 0) {
                    const auto t_h0 = std::chrono::steady_clock::now();
                    const bool q8_ready = shm->x_q8_ready != 0;
                    const size_t x_bytes = (size_t) n_tok * H * sizeof(float);
                    const size_t q8_bytes = (size_t) n_tok * (H / 32) * 36;
                    if ((q8_ready && q8_bytes > sizeof(shm->x_q8)) || (!q8_ready && x_bytes > sizeof(shm->x))) {
                        shm->status.store(-1, std::memory_order_release);
                        std::snprintf(shm->error, sizeof(shm->error), "HIP peer helper: activation buffer overflow");
                    } else {
                        // The client normally quantizes the activations on its CPU and sends q8_1 rows:
                        // one launch fewer here and 4x less data over PCIe.  The fp32 upload stays as
                        // a fallback for callers that send the raw rows.
                        std::memcpy(h_meta_pin, &meta, sizeof(meta));
                        if (q8_ready) {
                            std::memcpy(h_q8_pin, shm->x_q8, q8_bytes);
                        } else {
                            std::memcpy(h_x_pin, shm->x, x_bytes);
                        }
                        const bool h2d_ok =
                            q8_ready ? (hip_ok(hipMemcpyAsync(d_q8, h_q8_pin, q8_bytes, hipMemcpyHostToDevice, 0), "q8 H2D", err) &&
                                        hip_ok(hipMemcpyAsync(d_meta, h_meta_pin, sizeof(meta), hipMemcpyHostToDevice, 0), "meta H2D", err))
                                     : (hip_ok(hipMemcpyAsync(d_x, h_x_pin, x_bytes, hipMemcpyHostToDevice, 0), "x H2D", err) &&
                                        hip_ok(hipMemcpyAsync(d_meta, h_meta_pin, sizeof(meta), hipMemcpyHostToDevice, 0), "meta H2D", err));
                        if (!h2d_ok) {
                            shm->status.store(-1, std::memory_order_release);
                            std::snprintf(shm->error, sizeof(shm->error), "%s", err.c_str());
                        } else {
                            const auto t_k0 = std::chrono::steady_clock::now();
                            if (!q8_ready) strata::kernels::quantize_q8_1_rows(d_x, n_tok, H, d_q8, nullptr);
                            auto L = strata::kernels::native_expert_layout(fm.gu_type, fm.d_type, fm.n_embd, fm.n_ff);
                            if (evon) hipEventRecord(ge0, 0);
                            strata::kernels::native_expert_grouped(L, d_meta->ptr, d_meta->start, &d_meta->count,
                                                                   d_meta->dst, d_meta->tok, meta.count, n, d_q8,
                                                                   d_scratch, d_out, nullptr);
                            if (evon) hipEventRecord(ge1, 0);
                            shm->last_us_submit = (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(
                                std::chrono::steady_clock::now() - t_k0).count();
                            const size_t out_bytes = (size_t) own_n * H * sizeof(float);
                            std::string e2;
                            bool ok_sync = hip_ok(hipMemcpyAsync(h_out_pin, d_out, out_bytes, hipMemcpyDeviceToHost, 0), "out D2H", e2);
                            if (ok_sync) {
                                if (spin_sync) {
                                    hipError_t q = hipErrorNotReady;
                                    while ((q = hipStreamQuery(0)) == hipErrorNotReady) {
#if defined(__x86_64__) || defined(__i386__)
                                        __builtin_ia32_pause();
#endif
                                    }
                                    ok_sync = hip_ok(q, "expert compute", e2);
                                } else {
                                    ok_sync = hip_ok(hipStreamSynchronize(0), "expert compute", e2);
                                }
                            }
                            if (!ok_sync) {
                                shm->status.store(-1, std::memory_order_release);
                                std::snprintf(shm->error, sizeof(shm->error), "%s", e2.c_str());
                            } else {
                                const auto t_done = std::chrono::steady_clock::now();
                                shm->last_us_h2d = (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(t_k0 - t_h0).count();
                                shm->last_us_kernel = (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(t_done - t_k0).count();
                                if (evon) {
                                    float ms = 0.0f;
                                    if (hipEventElapsedTime(&ms, ge0, ge1) == hipSuccess)
                                        shm->last_us_gpu = (uint64_t) (ms * 1000.0f);
                                }
                                std::memcpy(shm->out, h_out_pin, out_bytes);
                                shm->last_us_d2h = us_since(t_done);
                            }
                        }
                    }
                } else {
                    shm->last_us_h2d = shm->last_us_submit = shm->last_us_gpu = shm->last_us_kernel = shm->last_us_d2h = 0;
                }
                for (int i = 0; i < n; ++i) shm->owned[i] = (uint8_t) own[i];
            }
        } else if (cmd == kCmdPleF32 || cmd == kCmdPleRaw) {
            const int32_t n_tok = shm->ple_n_tokens;
            const int n = n_tok * PLE_N_HEADS;
            if (!ple_on || d_ple_table == nullptr) {
                shm->status.store(-1, std::memory_order_release);
                std::snprintf(shm->error, sizeof(shm->error), "HIP peer helper: PLE is not on the helper");
            } else if (n_tok <= 0 || n_tok > kMaxTok) {
                shm->status.store(-1, std::memory_order_release);
                std::snprintf(shm->error, sizeof(shm->error), "HIP peer helper: invalid PLE request");
            } else {
                std::memcpy(h_ple_rows_pin, shm->ple_rows, (size_t) n * sizeof(uint32_t));
                if (!hip_ok(hipMemcpyAsync(d_ple_rows, h_ple_rows_pin, (size_t) n * sizeof(uint32_t),
                                           hipMemcpyHostToDevice, 0), "PLE rows H2D", err)) {
                    shm->status.store(-1, std::memory_order_release);
                    std::snprintf(shm->error, sizeof(shm->error), "%s", err.c_str());
                } else {
                    if (cmd == kCmdPleRaw) {
                        const unsigned blocks = (unsigned) ((n + 127) / 128);
                        gather_ple_rows_kernel<<<blocks, 128>>>(d_ple_table, (uint64_t) ple_rows,
                                                                (uint32_t) PLE_ROW_BYTES, d_ple_rows, n, d_ple_raw);
                        const size_t raw_bytes = (size_t) n * PLE_ROW_BYTES;
                        if (!hip_ok(hipMemcpyAsync(h_ple_raw_pin, d_ple_raw, raw_bytes, hipMemcpyDeviceToHost, 0),
                                    "PLE raw D2H", err) ||
                            !hip_ok(hipStreamSynchronize(0), "PLE gather", err)) {
                            shm->status.store(-1, std::memory_order_release);
                            std::snprintf(shm->error, sizeof(shm->error), "%s", err.c_str());
                        } else {
                            std::memcpy(shm->ple_raw, h_ple_raw_pin, raw_bytes);
                        }
                    } else {
                        static_assert(PLE_HEAD_DIM % 32 == 0 && PLE_ROW_BYTES == (PLE_HEAD_DIM / 32) * 18,
                                      "fused PLE kernel assumes IQ4_NL 18-byte blocks and a 32-multiple head dim");
                        const auto tp0 = evon ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                        if (evon) hipEventRecord(ge0, 0);
                        gather_ple_iq4nl_dequant_kernel<<<(unsigned) n, (unsigned) PLE_HEAD_DIM>>>(
                            d_ple_table, (uint64_t) ple_rows, d_ple_rows, n, d_ple_out);
                        const size_t out_bytes = (size_t) n * PLE_HEAD_DIM * sizeof(float);
                        if (!hip_ok(hipMemcpyAsync(h_ple_out_pin, d_ple_out, out_bytes, hipMemcpyDeviceToHost, 0),
                                    "PLE D2H", err)) {
                            shm->status.store(-1, std::memory_order_release);
                            std::snprintf(shm->error, sizeof(shm->error), "%s", err.c_str());
                        } else {
                            const auto ts0 = std::chrono::steady_clock::now();
                            hipError_t se = hipSuccess;
                            if (spin_sync) {
                                while ((se = hipStreamQuery(0)) == hipErrorNotReady) {
#if defined(__x86_64__) || defined(__i386__)
                                    __builtin_ia32_pause();
#endif
                                }
                            } else {
                                se = hipStreamSynchronize(0);
                            }
                            const auto ts1 = std::chrono::steady_clock::now();
                            if (se != hipSuccess) {
                                shm->status.store(-1, std::memory_order_release);
                                std::snprintf(shm->error, sizeof(shm->error), "HIP peer helper: PLE dequant: %s",
                                              hipGetErrorString(se));
                            } else {
                                std::memcpy(shm->ple_out, h_ple_out_pin, out_bytes);
                                if (evon) {
                                    hipEventRecord(ge1, 0);
                                    if (hipEventSynchronize(ge1) == hipSuccess) {
                                        float ms = 0.0f;
                                        if (hipEventElapsedTime(&ms, ge0, ge1) == hipSuccess)
                                            ple_gpu_us += (uint64_t) (ms * 1000.0f);
                                    }
                                    ple_calls++;
                                    ple_tot_us += (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(
                                        std::chrono::steady_clock::now() - tp0).count();
                                    ple_sync_us += (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(
                                        ts1 - ts0).count();
                                }
                            }
                        }
                    }
                }
            }
        } else {
            shm->status.store(-1, std::memory_order_release);
            std::snprintf(shm->error, sizeof(shm->error), "HIP peer helper: unknown command %d", cmd);
        }
        shm->done_seq.store(seq, std::memory_order_release);
    }

    if (evon) {
        if (ple_calls > 0)
            std::fprintf(stderr, "HIP peer helper PLE timing: calls=%llu total=%.1fus sync=%.1fus gpu=%.1fus/call\n",
                         (unsigned long long) ple_calls, (double) ple_tot_us / (double) ple_calls,
                         (double) ple_sync_us / (double) ple_calls, (double) ple_gpu_us / (double) ple_calls);
        hipEventDestroy(ge0); hipEventDestroy(ge1);
    }
    if (d_experts) hipFree(d_experts);
    if (d_ple_table) hipFree(d_ple_table);
    if (d_x) hipFree(d_x);
    if (d_out) hipFree(d_out);
    if (d_q8) hipFree(d_q8);
    if (d_scratch) hipFree(d_scratch);
    if (d_meta) hipFree(d_meta);
    if (d_ple_rows) hipFree(d_ple_rows);
    if (d_ple_raw) hipFree(d_ple_raw);
    if (d_ple_out) hipFree(d_ple_out);
    if (h_x_pin) hipHostFree(h_x_pin);
    if (h_q8_pin) hipHostFree(h_q8_pin);
    if (h_meta_pin) hipHostFree(h_meta_pin);
    if (h_out_pin) hipHostFree(h_out_pin);
    if (h_ple_rows_pin) hipHostFree(h_ple_rows_pin);
    if (h_ple_raw_pin) hipHostFree(h_ple_raw_pin);
    if (h_ple_out_pin) hipHostFree(h_ple_out_pin);
    munmap(p, sizeof(Shm));
    return 0;
}
