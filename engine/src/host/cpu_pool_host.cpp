// 宿主侧 CPU 信息与 ExpertPool 接口。
//
// ACE 是 Strata 的唯一计算后端：这里不再包含任何 native CPU 计算内核。
// CPU/GPU 执行都由 ACE 运行时调度；原 CPU 专家池仅保留拓扑/计划等宿主元数据，
// 计算入口不可用时明确报错退出，避免静默给出错误结果。
#include "strata/host/pool.hpp"
#include "strata/host/expert.hpp"
#include "strata/host/native_expert.hpp"
#include "strata/host/expert_layout.hpp"
#include "strata/quant/types.hpp"
#include "strata/core/q4s_header.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <sched.h>
#include <unistd.h>
#endif

namespace strata::kernels::cpu {
namespace {

[[noreturn]] void cpu_compute_unavailable(const char* what) {
    std::fprintf(stderr,
                 "strata: %s is unavailable: Strata uses ACE as its only compute backend "
                 "(no native CPU kernel backend). Ensure the ACE backend is active.\n",
                 what);
    std::abort();
}

#if defined(__linux__)
std::vector<unsigned long> current_affinity() {
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof(set), &set) != 0) return {};
    std::vector<unsigned long> mask((CPU_SETSIZE + 8 * sizeof(unsigned long) - 1) / (8 * sizeof(unsigned long)), 0);
    for (int c = 0; c < CPU_SETSIZE; ++c)
        if (CPU_ISSET(c, &set)) mask[(size_t) c / (8 * sizeof(unsigned long))] |=
            (1ul << ((size_t) c % (8 * sizeof(unsigned long))));
    return mask;
}
bool allowed_cpus(std::vector<int>& out) {
    out.clear();
    auto mask = current_affinity();
    for (size_t w = 0; w < mask.size(); ++w)
        for (int b = 0; b < (int) (8 * sizeof(unsigned long)); ++b)
            if (mask[w] & (1ul << b)) out.push_back((int) (w * 8 * sizeof(unsigned long) + (size_t) b));
    return !out.empty();
}
long read_topology(int cpu, const char* what) {
    char path[128];
    std::snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/topology/%s", cpu, what);
    long v = -1;
    if (std::FILE* f = std::fopen(path, "r")) {
        if (std::fscanf(f, "%ld", &v) != 1) v = -1;
        std::fclose(f);
    }
    return v;
}
#else
std::vector<unsigned long> current_affinity() { return {}; }
bool allowed_cpus(std::vector<int>& out) {
    out.clear();
    const unsigned n = std::thread::hardware_concurrency();
    for (unsigned i = 0; i < (n ? n : 1); ++i) out.push_back((int) i);
    return true;
}
long read_topology(int, const char*) { return -1; }
#endif

std::atomic<int> g_host_core{(int) HostCore::First};
std::vector<int> g_pool_cores;
NumaSplitPlan g_numa_split;

}  // namespace

void set_host_core(HostCore where) { g_host_core.store((int) where); }
HostCore host_core_setting() { return (HostCore) g_host_core.load(); }
void set_pool_cores(const std::vector<int>& cpus) { g_pool_cores = cpus; }
const std::vector<int>& pool_cores_setting() { return g_pool_cores; }
const NumaSplitPlan& active_numa_split() { return g_numa_split; }

std::vector<LogicalCpuInfo> logical_cpu_layout() {
    std::vector<LogicalCpuInfo> out;
    std::vector<int> allowed;
    allowed_cpus(allowed);
    for (int cpu : allowed) {
        const long pkg = read_topology(cpu, "physical_package_id");
        const long core = read_topology(cpu, "core_id");
        out.push_back({cpu, pkg >= 0 && core >= 0 ? (int) (pkg * 1000000 + core) : -1});
    }
    return out;
}

double container_cpu_quota() {
#if defined(__linux__)
    // Minimal cgroup v2 cpu.max support; 0 when no quota.
    if (std::FILE* f = std::fopen("/sys/fs/cgroup/cpu.max", "r")) {
        char q[64] = {};
        long long period = 0;
        const int n = std::fscanf(f, "%63s %lld", q, &period);
        std::fclose(f);
        if (n == 2 && period > 0 && std::strcmp(q, "max") != 0) {
            const double quota = std::atof(q);
            if (quota > 0) return quota / (double) period;
        }
    }
#endif
    return 0.0;
}

static CpuTopology detect_cpu_topology_impl(bool skip_first, PoolAffinity) {
    CpuTopology topo;
    const auto layout = logical_cpu_layout();
    std::vector<int> allowed;
    allowed_cpus(allowed);
    topo.logical = (int) allowed.size();
    if (topo.logical <= 0) topo.logical = (int) std::thread::hardware_concurrency();

    // one logical processor per physical core (first logical CPU of each core).
    std::vector<int> first_of_core;
    std::vector<int> core_key;
    for (const auto& e : layout) {
        const int key = e.core >= 0 ? e.core : e.cpu;
        if (std::find(core_key.begin(), core_key.end(), key) == core_key.end()) {
            core_key.push_back(key);
            first_of_core.push_back(e.cpu);
        }
    }
    if (first_of_core.empty()) {
        for (int c : allowed) first_of_core.push_back(c);
    }
    topo.p_cores = (int) first_of_core.size();
    topo.p_threads = topo.logical;
    topo.is_hybrid = false;
    if (skip_first && !first_of_core.empty()) {
        topo.host_core = first_of_core.front();
        // SMT sibling of the host core, if any.
        const auto it = std::find_if(layout.begin(), layout.end(), [&](const LogicalCpuInfo& e) { return e.cpu == topo.host_core; });
        if (it != layout.end() && it->core >= 0) {
            for (const auto& e : layout)
                if (e.cpu != topo.host_core && e.core == it->core) { topo.host_sibling = e.cpu; break; }
        }
        topo.worker_cores.assign(first_of_core.begin() + 1, first_of_core.end());
    } else {
        topo.host_core = first_of_core.empty() ? -1 : first_of_core.front();
        topo.worker_cores = first_of_core;
    }
    topo.worker_package.assign(topo.worker_cores.size(), -1);
    for (size_t i = 0; i < topo.worker_cores.size(); ++i) {
        const long pkg = read_topology(topo.worker_cores[i], "physical_package_id");
        topo.worker_package[i] = pkg >= 0 ? (int) pkg : -1;
    }
    topo.host_package = topo.host_core >= 0 ? (int) read_topology(topo.host_core, "physical_package_id") : -1;
    topo.cpu_quota = container_cpu_quota();
    topo.layout_known = true;
    return topo;
}

CpuTopology detect_cpu_topology(bool skip_first, PoolAffinity affinity) {
    CpuTopology topo = detect_cpu_topology_impl(skip_first, affinity);
    if (!pool_cores_setting().empty() && !topo.is_hybrid) {
        std::vector<int> allowed;
        allowed_cpus(allowed);
        std::vector<int> cores;
        for (int c : pool_cores_setting()) {
            if (std::find(allowed.begin(), allowed.end(), c) == allowed.end()) {
                std::fprintf(stderr, "strata: pool core %d is not available to this process, ignored\n", c);
                continue;
            }
            if (c == topo.host_core) {
                std::fprintf(stderr, "strata: pool core %d is the host core, kept as requested\n", c);
            }
            cores.push_back(c);
        }
        if (!cores.empty()) topo.worker_cores = std::move(cores);
    }
    return topo;
}

std::vector<int> physical_cores(bool skip_first, PoolAffinity affinity) {
    return detect_cpu_topology(skip_first, affinity).worker_cores;
}

int planned_host_core(PoolAffinity affinity) { return detect_cpu_topology(true, affinity).host_core; }

PoolPlanInput pool_plan_input(const CpuTopology& topo) {
    PoolPlanInput in;
    in.logical = topo.logical > 0 ? topo.logical : (int) std::thread::hardware_concurrency();
    in.cpu_quota = topo.cpu_quota;
    if (topo.is_hybrid) { in.p_cores = topo.p_cores; in.e_cores = topo.e_cores; }
    if (!topo.layout_known) return in;
    std::vector<std::pair<int, int>> counts;
    auto add = [&](int pkg) {
        for (auto& c : counts)
            if (c.first == pkg) { ++c.second; return; }
        counts.emplace_back(pkg, 1);
    };
    if (topo.host_core >= 0) add(topo.host_package);
    for (size_t i = 0; i < topo.worker_cores.size(); ++i)
        add(i < topo.worker_package.size() ? topo.worker_package[i] : -1);
    if (topo.host_core >= 0) {
        auto it = std::find_if(counts.begin(), counts.end(), [&](const auto& c) { return c.first == topo.host_package; });
        if (it != counts.begin() && it != counts.end()) std::iter_swap(counts.begin(), it);
    }
    for (const auto& c : counts) in.cores_per_package.push_back(c.second);
    return in;
}

ThreadAffinity pin_current_thread(int core) {
    ThreadAffinity prev;
#if defined(__linux__)
    prev.mask = current_affinity();
    prev.valid = !prev.mask.empty();
    if (core < 0) return prev;
    cpu_set_t set;
    CPU_ZERO(&set);
    if (core >= CPU_SETSIZE || sched_getaffinity(0, sizeof(set), &set) != 0) return prev;
    CPU_ZERO(&set);
    CPU_SET(core, &set);
    if (sched_setaffinity(0, sizeof(set), &set) != 0) prev.valid = false;
#else
    (void) core;
#endif
    return prev;
}

void restore_thread_affinity(const ThreadAffinity& previous) {
#if defined(__linux__)
    if (!previous.valid || previous.mask.empty()) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    for (size_t w = 0; w < previous.mask.size(); ++w)
        for (int b = 0; b < (int) (8 * sizeof(unsigned long)); ++b)
            if (previous.mask[w] & (1ul << b)) {
                const int c = (int) (w * 8 * sizeof(unsigned long) + (size_t) b);
                if (c < CPU_SETSIZE) CPU_SET(c, &set);
            }
    sched_setaffinity(0, sizeof(set), &set);
#else
    (void) previous;
#endif
}

// ---- ExpertPool host facade (compute is only via ACE; native CPU pool removed) ----

ExpertPool::ExpertPool(int, bool pin, bool host_works, PoolAffinity affinity, int tasks, bool) {
    n_ = 0;
    explicit_cores_ = false;
    pinned_ = pin;
    host_works_ = host_works;
    affinity_ = affinity;
    tasks_ = tasks;
    topo_.host_core = -1;
    topo_.logical = (int) std::thread::hardware_concurrency();
    plan_limit_ = "ACE-only";
    plan_cores_ = 0;
    plan_logical_ = topo_.logical;
    started_ = false;
    numa_n_ = 0;
    slice_ms_[0] = slice_ms_[1] = 0.0;
    static_slices_ = false;
    per_worker_ = false;
    pf_inflight_ = false;
    pf_epoch_ = 0;
}

ExpertPool::~ExpertPool() = default;

void ExpertPool::ensure_started() { started_ = true; }

std::string ExpertPool::placement_line() const { return {}; }

void ExpertPool::diag(std::FILE* f) const {
    if (f) std::fprintf(f, "cpu expert pool: disabled (ACE-only backend)\n");
}

void ExpertPool::run(ExpertJob*, int) { cpu_compute_unavailable("CPU expert pool"); }
void ExpertPool::run_split(ExpertJob*, int) { cpu_compute_unavailable("CPU expert pool"); }
void ExpertPool::run_split_multi(ExpertJobMulti*, int) { cpu_compute_unavailable("CPU expert pool"); }
void ExpertPool::run_split_multi_native(const NativeFmt&, ExpertJobMulti*, int, NativeArithmetic) {
    cpu_compute_unavailable("native CPU expert path");
}
void ExpertPool::prefetch_next(const L3Prefetch&, const float*, const int32_t*) {}

void ExpertPool::run_range(int n_tasks, void (*fn)(void*, int), void* ctx) {
    for (int i = 0; i < n_tasks; ++i) fn(ctx, i);
}

// ---- Removed native CPU expert/Q2/i8 compute entry points ----

bool native_experts_available() noexcept { return true; }

// 纯宿主几何/元数据计算：由 GGUF/原生格式类型推导每层专家 blob 的布局（行字节数、偏移、激活格式）。
// 实际的矩阵运算全部交给 ACE 内核，这里不执行任何 CPU 数值内核。
bool native_fmt(int gu_type, int d_type, int64_t n_embd, int64_t n_ff, NativeFmt& f, std::string& err) {
#if defined(STRATA_HAVE_Q4S)
    if (gu_type == strata::core::kNativeTypeQ4s || d_type == strata::core::kNativeTypeQ4s) {
        if (gu_type != strata::core::kNativeTypeQ4s || d_type != strata::core::kNativeTypeQ4s) {
            err = "native experts: Q4S type 150 must be used for both gate/up and down";
            return false;
        }
        if (n_embd <= 0 || n_ff <= 0 || (n_embd % 256) != 0 || (n_ff % 256) != 0) {
            err = "native experts: Q4S geometry must be multiples of 256";
            return false;
        }
        f = NativeFmt{};
        f.gu_type = strata::core::kNativeTypeQ4s;
        f.d_type = strata::core::kNativeTypeQ4s;
        f.gu_act = strata::core::kNativeTypeQ4s;
        f.d_act = strata::core::kNativeTypeQ4s;
        f.n_embd = n_embd;
        f.n_ff = n_ff;
        f.act_bytes = (size_t) n_embd * sizeof(float);
        f.h_bytes = (size_t) n_ff * sizeof(float);
        if (f.act_bytes > kNativeActBytes || f.h_bytes > kNativeHBytes) {
            err = "native experts: Q4S float activation larger than the pool's buffers";
            return false;
        }
        return true;
    }
#endif
    const strata::quant::TypeInfo* tg = strata::quant::type_info(gu_type);
    const strata::quant::TypeInfo* td = strata::quant::type_info(d_type);
    if (tg == nullptr || !tg->has_dot) {
        err = "native experts: no dot-support metadata for gate/up type " + std::to_string(gu_type);
        return false;
    }
    if (td == nullptr || !td->has_dot) {
        err = "native experts: no dot-support metadata for down type " + std::to_string(d_type);
        return false;
    }
    const int vdt_g = (int) tg->act;
    const int vdt_d = (int) td->act;
    const strata::quant::TypeInfo* ag = strata::quant::type_info(vdt_g);
    const strata::quant::TypeInfo* ad = strata::quant::type_info(vdt_d);
    if (ag == nullptr || ad == nullptr) {
        err = "native experts: unknown activation format for this layer";
        return false;
    }
    const int64_t b_g = tg->blck, b_d = td->blck, b_ag = ag->blck, b_ad = ad->blck;
    if (n_embd <= 0 || n_ff <= 0 || b_g <= 0 || b_d <= 0 || b_ag <= 0 || b_ad <= 0 ||
        (n_embd % b_g) != 0 || (n_ff % b_d) != 0 || (n_embd % b_ag) != 0 || (n_ff % b_ad) != 0) {
        err = "native experts: expert geometry (" + std::to_string(n_embd) + "x" + std::to_string(n_ff) +
              ") is not whole blocks for types " + std::to_string(gu_type) + "/" + std::to_string(d_type);
        return false;
    }
    f.gu_type = gu_type;
    f.d_type = d_type;
    f.gu_act = vdt_g;
    f.d_act = vdt_d;
    f.n_embd = n_embd;
    f.n_ff = n_ff;
    f.gu_row = (size_t) (n_embd / b_g) * tg->bytes;
    f.d_row = (size_t) (n_ff / b_d) * td->bytes;
    f.up_off = f.gu_row * (size_t) n_ff;
    f.down_off = 2 * f.up_off;
    f.bytes = f.down_off + f.d_row * (size_t) n_embd;
    if (gu_type == kNvfp4Type || d_type == kNvfp4Type) {
        f.tail_off = f.bytes;
        f.bytes += kNvfp4Tail;
    }
    f.act_bytes = (size_t) (n_embd / b_ag) * ag->bytes;
    f.h_bytes = (size_t) (n_ff / b_ad) * ad->bytes;
    if (f.act_bytes > kNativeActBytes || f.h_bytes > kNativeHBytes) {
        err = "native experts: activation larger than the pool's buffers";
        return false;
    }
    return true;
}
void native_quant_act(const NativeFmt&, const float*, void*) { cpu_compute_unavailable("native_quant_act"); }
void native_quant_h(const NativeFmt&, const float*, void*) { cpu_compute_unavailable("native_quant_h"); }
int native_gu_mt_min(int) { return 1; }
void native_gu_rows(const NativeFmt&, const uint8_t*, const void* const*, int, float* const*, int, int) {
    cpu_compute_unavailable("native_gu_rows");
}
void native_down_rows(const NativeFmt&, const uint8_t*, const void* const*, int, float* const*, int, int) {
    cpu_compute_unavailable("native_down_rows");
}
void native_gu_rows_invariant(const NativeFmt&, const uint8_t*, const void* const*, int, float* const*, int, int) {
    cpu_compute_unavailable("native_gu_rows_invariant");
}
void native_down_rows_invariant(const NativeFmt&, const uint8_t*, const void* const*, int, float* const*, int, int) {
    cpu_compute_unavailable("native_down_rows_invariant");
}

bool i8_cpu_avx512_supported(int, int) noexcept { return false; }
void i8_cpu_avx512_quantize(const float*, void*, int) { cpu_compute_unavailable("i8_cpu_avx512_quantize"); }
void i8_cpu_avx512_expert(int, int, int, int, const uint8_t*, size_t, size_t, size_t, size_t, const void* const*, int,
                          float* const*) {
    cpu_compute_unavailable("i8_cpu_avx512_expert");
}
void i8_cpu_avx512_expert_wide(int, int, int, int, const uint8_t*, size_t, size_t, size_t, size_t,
                               const uint8_t* const*, int, float* const*) {
    cpu_compute_unavailable("i8_cpu_avx512_expert_wide");
}

void act_quant_q8_1(const float*, int, ActQ&) { cpu_compute_unavailable("act_quant_q8_1"); }
void act_quant_q8_1_avx1(const float*, int, ActQ&) { cpu_compute_unavailable("act_quant_q8_1_avx1"); }
void act_quant_q8_1_avx2(const float*, int, ActQ&) { cpu_compute_unavailable("act_quant_q8_1_avx2"); }
bool q2_rows_512_ok() { return false; }
void q2_0_gguf_rows_multi(const uint8_t*, size_t, int, const ActQ* const*, int, float* const*, int, int) {
    cpu_compute_unavailable("q2_0_gguf_rows_multi");
}
void q2_0_gguf_rows_multi_avx2(const uint8_t*, size_t, int, const ActQ* const*, int, float* const*, int, int) {
    cpu_compute_unavailable("q2_0_gguf_rows_multi_avx2");
}
void q2_0_gguf_rows_multi_avx2_legacy(const uint8_t*, size_t, int, const ActQ* const*, int, float* const*, int, int) {
    cpu_compute_unavailable("q2_0_gguf_rows_multi_avx2_legacy");
}
void q2_0_gguf_rows_multi_avx2_v(bool, const uint8_t*, size_t, int, const ActQ* const*, int, float* const*, int, int) {
    cpu_compute_unavailable("q2_0_gguf_rows_multi_avx2_v");
}
void q2_0_gguf_rows_multi_avx1(const uint8_t*, size_t, int, const ActQ* const*, int, float* const*, int, int) {
    cpu_compute_unavailable("q2_0_gguf_rows_multi_avx1");
}
void q2_0_gguf_rows_multi_avx1_legacy(const uint8_t*, size_t, int, const ActQ* const*, int, float* const*, int, int) {
    cpu_compute_unavailable("q2_0_gguf_rows_multi_avx1_legacy");
}

}  // namespace strata::kernels::cpu
