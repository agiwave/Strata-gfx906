// strata/platform/vram_guard.hpp: the guard (driver query, WDDM / DXGI query, the throttle). MIT, Copyright (c) 2026 Niko1221 and the Strata contributors.
#include "strata/platform/runtime.hpp"
#include "strata/ace/kernel_refs.hpp"
#include "strata/quant/host_blocks.hpp"
#include "strata/platform/vram_guard.hpp"

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <mutex>


namespace strata::platform {

namespace {

uint64_t steady_ms(void*) {
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(
                                     std::chrono::steady_clock::now().time_since_epoch()).count());
}


bool env_u64(const char* name, uint64_t lo, uint64_t hi, uint64_t* out) {
    const char* v = std::getenv(name);
    if (!v || !*v) return false;
    char* end = nullptr;
    const unsigned long long x = std::strtoull(v, &end, 10);
    if (end == v || x < lo || x > hi) return false;
    *out = x;
    return true;
}

}  // namespace

struct VramGuard::Impl {
    VramGuardConfig cfg;
    VramPolicy policy;
    bool enabled = false;
    const char* status = "not started";
    std::mutex mu;                               // the slow path only
    std::atomic<uint64_t> next_due_ms{0};
    VramSnapshot last;

    uint64_t now() const { return cfg.now_ms ? cfg.now_ms(cfg.clock_ctx) : steady_ms(nullptr); }

    void release() {
    }


    VramSnapshot read() {
        VramSnapshot s;
        size_t f = 0, t = 0;
        bool drv = false;
        if (cfg.driver_mem && cfg.driver_mem(cfg.driver_ctx, &f, &t) && t > 0) {
            drv = true;
            s.driver_free = f > t ? t : f;
            s.driver_total = t;
        }
        bool dx = false, ad = false;
        // the headroom is the smallest of what each source says is left; the budget is the room this process may use (the OS budget when known)
        uint64_t head = ~0ull;
        if (drv) { s.source |= VramSnapshot::Driver; head = std::min(head, s.driver_free); }
        if (dx) {
            s.source |= VramSnapshot::Dxgi;
            head = std::min(head, s.dxgi_budget > s.dxgi_usage ? s.dxgi_budget - s.dxgi_usage : uint64_t{0});
        }
        if (ad) {
            s.source |= VramSnapshot::Adapter;
            head = std::min(head, s.adapter_total > s.adapter_used ? s.adapter_total - s.adapter_used : uint64_t{0});
        }
        if (s.source == VramSnapshot::None) return s;
        s.budget_bytes = dx ? s.dxgi_budget : (ad ? s.adapter_total : s.driver_total);
        s.headroom_bytes = std::min(head, s.budget_bytes);
        s.used_bytes = s.budget_bytes - s.headroom_bytes;
        return s;
    }
};

VramGuard::VramGuard() : p_(new Impl) {}
VramGuard::~VramGuard() { shutdown(); }

bool VramGuard::init(const VramGuardConfig& in) {
    shutdown();
    Impl& m = *p_;
    m.cfg = in;
    VramGuardConfig& c = m.cfg;
    if (c.read_env) {
        const char* on = std::getenv("STRATA_INK_VRAM_GUARD");
        if (on && on[0] == '0') { m.status = "off (STRATA_INK_VRAM_GUARD=0)"; return false; }
        uint64_t v = 0;
        bool moved = false;
        if (env_u64("STRATA_INK_VRAM_LOW_MIB", 64, 4096, &v)) { c.low_mib = v; moved = true; }
        if (env_u64("STRATA_INK_VRAM_HIGH_MIB", 128, 8192, &v)) { c.high_mib = v; moved = true; }
        if (moved && (c.target_mib <= c.low_mib || c.target_mib >= c.high_mib)) c.target_mib = 0;   // the policy takes the middle
    }
    VramPolicyConfig pc;
    pc.low = c.low_mib << 20;
    pc.high = c.high_mib << 20;
    pc.target = c.target_mib << 20;
    pc.chunk = c.chunk_bytes ? c.chunk_bytes : (2ull << 20);
    pc.max_reclaim_step = c.max_reclaim_step_mib << 20;
    pc.reclaim_dwell_ms = c.reclaim_dwell_ms;
    pc.reclaim_step_gap_ms = c.reclaim_step_gap_ms;
    pc.quiet_after_pressure_ms = c.quiet_after_pressure_ms;
    m.policy.configure(pc);
    m.status = c.driver_mem ? "driver only (not Windows or no DXGI)" : "no source";
    const VramSnapshot first = m.read();
    if (first.source == VramSnapshot::None) {
        m.release();
        m.status = "no source (the driver query failed and DXGI has no adapter)";
        return false;
    }
    m.last = first;
    m.next_due_ms.store(0, std::memory_order_relaxed);
    m.enabled = true;
    return true;
}

void VramGuard::shutdown() {
    Impl& m = *p_;
    std::lock_guard<std::mutex> g(m.mu);
    m.release();
    m.enabled = false;
}

bool VramGuard::enabled() const { return p_->enabled; }

VramAdvice VramGuard::poll(uint64_t can_reclaim) {
    Impl& m = *p_;
    if (!m.enabled) return VramAdvice{};
    const uint64_t now = m.now();
    if (now < m.next_due_ms.load(std::memory_order_relaxed)) return VramAdvice{};     // the hot path ends here
    std::lock_guard<std::mutex> g(m.mu);
    if (now < m.next_due_ms.load(std::memory_order_relaxed)) return VramAdvice{};     // another thread sampled meanwhile
    m.next_due_ms.store(now + m.cfg.period_ms, std::memory_order_relaxed);
    m.last = m.read();
    return m.policy.advise(m.last, now, can_reclaim);
}

VramAdvice VramGuard::poll_now(uint64_t can_reclaim) {
    Impl& m = *p_;
    if (!m.enabled) return VramAdvice{};
    std::lock_guard<std::mutex> g(m.mu);
    const uint64_t now = m.now();
    m.next_due_ms.store(now + m.cfg.period_ms, std::memory_order_relaxed);
    m.last = m.read();
    return m.policy.advise(m.last, now, can_reclaim);
}

VramSnapshot VramGuard::sample() {
    Impl& m = *p_;
    if (!m.enabled) return VramSnapshot{};
    std::lock_guard<std::mutex> g(m.mu);
    m.last = m.read();
    return m.last;
}

uint64_t VramGuard::spare_for_growth() {
    Impl& m = *p_;
    if (!m.enabled) return 0;
    std::lock_guard<std::mutex> g(m.mu);
    m.last = m.read();                       // exactly one sample per call
    return m.policy.spare(m.last);
}

void VramGuard::report_applied(uint64_t shed_bytes, uint64_t reclaimed_bytes) {
    Impl& m = *p_;
    if (!m.enabled) return;
    std::lock_guard<std::mutex> g(m.mu);
    m.policy.applied(shed_bytes, reclaimed_bytes, m.now());
}

VramSnapshot VramGuard::last_snapshot() const {
    Impl& m = *p_;
    std::lock_guard<std::mutex> g(m.mu);
    return m.last;
}

const char* VramGuard::status() const { return p_->status; }
uint64_t VramGuard::low_bytes() const { return p_->policy.config().low; }
uint64_t VramGuard::target_bytes() const { return p_->policy.config().target; }
uint64_t VramGuard::high_bytes() const { return p_->policy.config().high; }

}  // namespace strata::platform
