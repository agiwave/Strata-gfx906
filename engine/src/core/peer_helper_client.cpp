// src/core/peer_helper_client.cpp - local shared-memory client for a peer HIP device helper process.
#if defined(_WIN32)
#include "strata/core/peer_helper.hpp"
namespace strata::core::peer {
bool enabled() { return false; }
bool active() { return false; }
bool open(int, int, int, int, int, const std::vector<std::pair<int32_t, int32_t>>&, std::string& err) {
    err = "HIP peer helper: local shared memory is not implemented on Windows yet";
    return false;
}
void close() {}
bool run_experts(int, int, int, int, const float*, const int32_t*, const uint8_t*, uint8_t*, float*, std::string& err) {
    err = "HIP peer helper is not active";
    return false;
}
bool submit_experts(int, int, int, int, const float*, const int32_t*, const uint8_t*, uint8_t*, float*, std::string& err) {
    err = "HIP peer helper is not active";
    return false;
}
bool wait_experts(std::string& err) {
    err = "HIP peer helper is not active";
    return false;
}
bool ple_gather(const uint32_t*, size_t, float*, uint64_t, std::string& err) {
    err = "HIP peer helper is not active";
    return false;
}
bool ple_gather_raw(const uint32_t*, size_t, uint8_t*, uint64_t) { return false; }
} // namespace strata::core::peer
#else
#include "strata/core/peer_helper.hpp"
#include "strata/core/peer_helper_ipc.hpp"
#include "strata/kernels/ngram.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

#include <fcntl.h>
#include <signal.h>
#include <sys/mman.h>
#if defined(__linux__)
#include <sys/prctl.h>
#endif
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#if defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906)
#define STRATA_PEER_HELPER_LABEL "CUDA"
#define STRATA_PEER_HELPER_BIN_ENV "STRATA_CUDA_HELPER_BIN"
#define STRATA_PEER_HELPER_SHM_ENV "STRATA_CUDA_HELPER_SHM"
#define STRATA_PEER_HELPER_PLE_ENV "STRATA_CUDA_HELPER_PLE"
#define STRATA_PEER_HELPER_PLE_GGUF_ENV "STRATA_CUDA_HELPER_PLE_GGUF"
#define STRATA_PEER_HELPER_NAME_PREFIX "/strata-cuda-helper-"
#else
#define STRATA_PEER_HELPER_LABEL "HIP"
#define STRATA_PEER_HELPER_BIN_ENV "STRATA_HIP_HELPER_BIN"
#define STRATA_PEER_HELPER_SHM_ENV "STRATA_HIP_HELPER_SHM"
#define STRATA_PEER_HELPER_PLE_ENV "STRATA_HIP_HELPER_PLE"
#define STRATA_PEER_HELPER_PLE_GGUF_ENV "STRATA_HIP_HELPER_PLE_GGUF"
#define STRATA_PEER_HELPER_NAME_PREFIX "/strata-hip-helper-"
#endif

namespace strata::core::peer {
namespace {
std::recursive_mutex g_mu;
Shm* g_shm = nullptr;
int g_fd = -1;
pid_t g_child = -1;
std::string g_name;
uint32_t g_seq = 0;
bool g_active = false;
struct PendingExperts {
    bool active = false;
    uint32_t seq = 0;
    int n = 0;
    int n_embd = 0;
    uint8_t* owned = nullptr;
    float* out_rows = nullptr;
    std::chrono::steady_clock::time_point t0;
};
PendingExperts g_pending;
uint64_t g_prof_calls = 0, g_prof_us = 0, g_prof_pre = 0, g_prof_host = 0, g_prof_h2d = 0, g_prof_submit = 0, g_prof_gpu = 0, g_prof_kernel = 0, g_prof_d2h = 0, g_prof_ple_calls = 0, g_prof_ple_us = 0;

// Host-side block_q8_1 quantization (36 bytes per 32 values: fp16 d, fp16 sum, int8 qs[32]),
// matching the helper's device quantizer bit for bit on every finite block.  Doing it on the
// host lets the helper skip its own quantize launch on every layer and shrinks the shared-memory
// activation copy from fp32 to q8_1 (4x less data over PCIe as well).
uint16_t float_to_half_scalar(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t abs = x & 0x7fffffffu;
    if (abs >= 0x7f800000u) return (uint16_t) (sign | (abs > 0x7f800000u ? 0x7e00u : 0x7c00u));
    if (abs < 0x38800000u) {
        const uint32_t e = abs >> 23;
        const uint32_t m = (abs & 0x7fffffu) | 0x800000u;
        const uint32_t shift = 126 - e;
        if (shift > 24) return (uint16_t) sign;
        uint32_t r = m >> shift;
        const uint32_t rem = m & ((1u << shift) - 1u);
        const uint32_t halfway = 1u << (shift - 1);
        if (rem > halfway || (rem == halfway && (r & 1u))) ++r;
        return (uint16_t) (sign | r);
    }
    uint32_t r = (((abs >> 23) - 112) << 10) | ((abs & 0x7fffffu) >> 13);
    const uint32_t rem = abs & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (r & 1u))) ++r;
    return (uint16_t) (sign | r);
}

void quantize_q8_1_rows_scalar(const float* x, int n_rows, int n_cols, uint8_t* y) {
    const int nb = n_cols / 32;
    for (int r = 0; r < n_rows; ++r) {
        for (int b = 0; b < nb; ++b) {
            const float* xb = x + (size_t) r * (size_t) n_cols + (size_t) b * 32;
            uint8_t* yb = y + ((size_t) r * (size_t) nb + (size_t) b) * 36;
            float amax = 0.0f, sum = 0.0f;
            for (int j = 0; j < 32; ++j) {
                amax = std::fmax(amax, std::fabs(xb[j]));
                sum += xb[j];
            }
            if (amax == 0.0f) {
                std::memset(yb, 0, 36);
                continue;
            }
            const float d0 = amax / 127.0f;
            const float d = d0 > 65504.0f ? 65504.0f : d0;
            sum = sum > 65504.0f ? 65504.0f : (sum < -65504.0f ? -65504.0f : sum);
            const uint16_t hd = float_to_half_scalar(d), hs = float_to_half_scalar(sum);
            std::memcpy(yb, &hd, 2);
            std::memcpy(yb + 2, &hs, 2);
            for (int j = 0; j < 32; ++j) {
                float q = std::round(xb[j] / d);
                q = q > 127.0f ? 127.0f : (q < -127.0f ? -127.0f : q);
                yb[4 + j] = (uint8_t) (int8_t) q;
            }
        }
    }
}

#if defined(__x86_64__) || defined(__i386__)
__attribute__((target("avx2,f16c")))
void quantize_q8_1_rows_avx2(const float* x, int n_rows, int n_cols, uint8_t* y) {
    const int nb = n_cols / 32;
    const __m256 absmask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const __m256 signmask = _mm256_set1_ps(-0.0f);
    const __m256 half = _mm256_set1_ps(0.5f);
    const __m256 lim = _mm256_set1_ps(127.0f);
    const __m256 nlim = _mm256_set1_ps(-127.0f);
    for (int r = 0; r < n_rows; ++r) {
        for (int b = 0; b < nb; ++b) {
            const float* xb = x + (size_t) r * (size_t) n_cols + (size_t) b * 32;
            uint8_t* yb = y + ((size_t) r * (size_t) nb + (size_t) b) * 36;
            const __m256 v0 = _mm256_loadu_ps(xb), v1 = _mm256_loadu_ps(xb + 8);
            const __m256 v2 = _mm256_loadu_ps(xb + 16), v3 = _mm256_loadu_ps(xb + 24);
            __m256 m = _mm256_max_ps(_mm256_and_ps(v0, absmask), _mm256_and_ps(v1, absmask));
            m = _mm256_max_ps(m, _mm256_max_ps(_mm256_and_ps(v2, absmask), _mm256_and_ps(v3, absmask)));
            __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
            m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
            m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
            const float amax = _mm_cvtss_f32(m4);
            if (amax == 0.0f) {
                std::memset(yb, 0, 36);
                continue;
            }
            const float d0 = amax / 127.0f;
            const float d = d0 > 65504.0f ? 65504.0f : d0;
            __m256 sumv = _mm256_add_ps(_mm256_add_ps(v0, v1), _mm256_add_ps(v2, v3));
            __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(sumv), _mm256_extractf128_ps(sumv, 1));
            s4 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
            s4 = _mm_add_ss(s4, _mm_shuffle_ps(s4, s4, 1));
            float sum = _mm_cvtss_f32(s4);
            sum = sum > 65504.0f ? 65504.0f : (sum < -65504.0f ? -65504.0f : sum);
            const unsigned short hd = _cvtss_sh(d, 0), hs = _cvtss_sh(sum, 0);
            std::memcpy(yb, &hd, 2);
            std::memcpy(yb + 2, &hs, 2);
            const __m256 dvec = _mm256_set1_ps(1.0f / d);
            int8_t* qs = (int8_t*) (yb + 4);
            for (int c = 0; c < 4; ++c) {
                __m256 qf = _mm256_mul_ps(_mm256_loadu_ps(xb + c * 8), dvec);
                qf = _mm256_min_ps(_mm256_max_ps(qf, nlim), lim);
                const __m256 rnd = _mm256_add_ps(qf, _mm256_or_ps(_mm256_and_ps(qf, signmask), half));
                const __m256i qi = _mm256_cvttps_epi32(rnd);
                const __m128i p16 = _mm_packs_epi32(_mm256_castsi256_si128(qi), _mm256_extracti128_si256(qi, 1));
                const __m128i p8 = _mm_packs_epi16(p16, p16);
                _mm_storel_epi64((__m128i*) (qs + c * 8), p8);
            }
        }
    }
}
#endif

void quantize_q8_1_rows_host(const float* x, int n_rows, int n_cols, uint8_t* y) {
#if defined(__x86_64__) || defined(__i386__)
    static const bool avx2 = [] {
        __builtin_cpu_init();
        return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("f16c");
    }();
    if (avx2) {
        quantize_q8_1_rows_avx2(x, n_rows, n_cols, y);
        return;
    }
#endif
    quantize_q8_1_rows_scalar(x, n_rows, n_cols, y);
}

bool env_on(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0';
}

void set_err(std::string& err, const char* fallback) {
    if (g_shm != nullptr && g_shm->error[0] != '\0') err = g_shm->error;
    else err = fallback;
}

void wait_done_seq_locked(uint32_t want) {
    auto t0 = std::chrono::steady_clock::now();
    int spin = 0;
    while (g_shm->done_seq.load(std::memory_order_acquire) < want) {
        if (++spin < 20000) {
#if defined(__x86_64__) || defined(__i386__)
            __builtin_ia32_pause();
#else
            std::this_thread::yield();
#endif
        } else {
            std::this_thread::sleep_for(std::chrono::microseconds(20));
            spin = 0;
        }
        if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > 120.0) {
            g_shm->status.store(-2, std::memory_order_release);
            break;
        }
    }
}

void wait_done_locked() {
    wait_done_seq_locked(g_seq);
}

bool async_experts_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_HIP_ASYNC");
        return !(v != nullptr && v[0] == '0');
    }();
    return on;
}

// Waits for the pending expert request, checks its status and copies the helper's owned rows
// into the caller's buffers.  g_pending was filled by submit_experts().
bool collect_pending_locked(std::string& err) {
    if (!g_pending.active) return true;
    wait_done_seq_locked(g_pending.seq);
    g_prof_us += (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now() - g_pending.t0).count();
    g_prof_host += g_shm->last_us_host;
    g_prof_h2d += g_shm->last_us_h2d;
    g_prof_submit += g_shm->last_us_submit;
    g_prof_gpu += g_shm->last_us_gpu;
    g_prof_kernel += g_shm->last_us_kernel;
    g_prof_d2h += g_shm->last_us_d2h;
    if (g_shm->status.load(std::memory_order_acquire) != 0) {
        set_err(err, "HIP peer helper: expert request failed");
        g_pending.active = false;
        return false;
    }
    std::memcpy(g_pending.owned, g_shm->owned, (size_t) g_pending.n);
    const size_t row_bytes = (size_t) g_pending.n_embd * sizeof(float);
    // The helper downloads only its owned rows, packed in ascending entry order into shm->out.
    int slot = 0;
    for (int i = 0; i < g_pending.n; ++i)
        if (g_pending.owned[i])
            std::memcpy(g_pending.out_rows + (size_t) i * g_pending.n_embd,
                        g_shm->out + (size_t) slot++ * g_pending.n_embd, row_bytes);
    g_pending.active = false;
    g_pending.owned = nullptr;
    g_pending.out_rows = nullptr;
    return true;
}

bool hook_gather(const uint32_t* rows, size_t n_tokens, float* out, uint64_t /*table_rows*/, int format, void*) {
    if (format != 1) return false;
    std::string err;
    if (!ple_gather(rows, n_tokens, out, 0, err)) return false;
    return true;
}

bool hook_raw(const uint32_t* rows, size_t n_tokens, uint8_t* out, uint64_t /*table_rows*/, void*) {
    return ple_gather_raw(rows, n_tokens, out, 0);
}

} // namespace

bool enabled() {
    return env_on(STRATA_PEER_HELPER_BIN_ENV);
}

bool active() {
    std::lock_guard<std::recursive_mutex> lk(g_mu);
    return g_active;
}

bool open(int layers, int experts, int n_embd, int n_ff, int k,
          const std::vector<std::pair<int32_t, int32_t>>& pairs, std::string& err) {
    std::lock_guard<std::recursive_mutex> lk(g_mu);
    close();
    if (!enabled()) {
        err = "HIP peer helper: STRATA_HIP_HELPER_BIN is not set";
        return false;
    }
    if (layers <= 0 || layers > kMaxLayers || experts <= 0 || experts > kMaxExperts ||
        n_embd <= 0 || n_embd > kMaxH || k <= 0 || k > kMaxK) {
        err = "HIP peer helper: model geometry is outside the local protocol limits";
        return false;
    }
    g_name = std::string(STRATA_PEER_HELPER_NAME_PREFIX) + std::to_string((long long) getpid());
    shm_unlink(g_name.c_str());
    g_fd = shm_open(g_name.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
    if (g_fd < 0) {
        err = std::string("HIP peer helper: shm_open failed: ") + std::strerror(errno);
        return false;
    }
    if (ftruncate(g_fd, (off_t) sizeof(Shm)) != 0) {
        err = std::string("HIP peer helper: ftruncate failed: ") + std::strerror(errno);
        close();
        return false;
    }
    void* p = mmap(nullptr, sizeof(Shm), PROT_READ | PROT_WRITE, MAP_SHARED, g_fd, 0);
    if (p == MAP_FAILED) {
        err = std::string("HIP peer helper: mmap failed: ") + std::strerror(errno);
        close();
        return false;
    }
    g_shm = new (p) Shm();
    g_shm->magic = kMagic;
    g_shm->layers = layers;
    g_shm->experts = experts;
    g_shm->n_embd = n_embd;
    g_shm->n_ff = n_ff;
    g_shm->k = k;
    g_shm->ple_format = 1;
    for (const auto& pr : pairs) {
        if (pr.first < 0 || pr.first >= layers || pr.second < 0 || pr.second >= experts) continue;
        g_shm->claimed[(size_t) pr.first * (size_t) experts + (size_t) pr.second] = 1;
    }
    if (setenv(STRATA_PEER_HELPER_SHM_ENV, g_name.c_str(), 1) != 0) {
        err = STRATA_PEER_HELPER_LABEL " peer helper: cannot set " STRATA_PEER_HELPER_SHM_ENV;
        close();
        return false;
    }
    const char* bin = std::getenv(STRATA_PEER_HELPER_BIN_ENV);
    g_child = fork();
    if (g_child < 0) {
        err = std::string("HIP peer helper: fork failed: ") + std::strerror(errno);
        close();
        return false;
    }
    if (g_child == 0) {
#ifdef PR_SET_PDEATHSIG
        prctl(PR_SET_PDEATHSIG, SIGTERM);
#endif
        execl(bin, bin, (char*) nullptr);
        std::fprintf(stderr, "HIP peer helper: cannot exec %s: %s\n", bin, std::strerror(errno));
        _exit(127);
    }
    std::fprintf(stderr, "strata: device policy uses local HIP/HIP peer helper (shared memory %s, pid %d)\n",
                 g_name.c_str(), (int) g_child);
    auto t0 = std::chrono::steady_clock::now();
    for (;;) {
        if (g_shm->ready.load(std::memory_order_acquire) != 0) break;
        int st = 0;
        pid_t r = waitpid(g_child, &st, WNOHANG);
        if (r == g_child) {
            err = "HIP peer helper exited before it was ready";
            if (g_shm->error[0] != '\0') err += std::string(": ") + g_shm->error;
            g_child = -1;
            close();
            return false;
        }
        if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > 300.0) {
            err = "HIP peer helper did not become ready within 300 s";
            close();
            return false;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    if (g_shm->status.load(std::memory_order_acquire) != 0) {
        set_err(err, "HIP peer helper failed to load its tables");
        close();
        return false;
    }
    g_shm->cmd_seq.store(0, std::memory_order_relaxed);
    g_shm->done_seq.store(0, std::memory_order_relaxed);
    g_seq = 0;
    g_active = true;
    const char* use_ple = std::getenv(STRATA_PEER_HELPER_PLE_ENV);
    const bool ple_on = !(use_ple != nullptr && use_ple[0] == '0');
    if (ple_on) strata::kernels::ple_set_remote_hooks(hook_gather, hook_raw, nullptr);
    std::fprintf(stderr, "strata: HIP peer helper ready: %zu cold experts; PLE on peer=%s\n", pairs.size(), ple_on ? "yes" : "no");
    return true;
}

void close() {
    std::lock_guard<std::recursive_mutex> lk(g_mu);
    g_pending.active = false;
    g_pending.owned = nullptr;
    g_pending.out_rows = nullptr;
    strata::kernels::ple_set_remote_hooks(nullptr, nullptr, nullptr);
    if (g_shm != nullptr && g_active && g_child > 0) {
        g_shm->stop.store(1, std::memory_order_release);
        g_shm->cmd.store(kCmdQuit, std::memory_order_relaxed);
        g_shm->cmd_seq.store(g_seq + 1, std::memory_order_release);
        for (int i = 0; i < 100; ++i) {
            int st = 0;
            if (waitpid(g_child, &st, WNOHANG) == g_child) { g_child = -1; break; }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        if (g_child > 0) {
            kill(g_child, SIGTERM);
            int st = 0;
            waitpid(g_child, &st, 0);
        }
    }
    if (g_prof_calls > 0 || g_prof_ple_calls > 0) {
        if (std::getenv("STRATA_PEER_PROFILE") != nullptr) {
            const double c = (double) std::max<uint64_t>(1, g_prof_calls);
            std::fprintf(stderr, "strata: peer helper profile: calls=%llu total=%.1fus/call pre=%.1f host=%.1f h2d=%.1f submit=%.1f gpu=%.1f wait=%.1f d2h=%.1f; PLE calls=%llu total=%.1fus/call\n",
                         (unsigned long long) g_prof_calls, (double) g_prof_us / c, (double) g_prof_pre / c,
                         (double) g_prof_host / c,
                         (double) g_prof_h2d / c, (double) g_prof_submit / c, (double) g_prof_gpu / c,
                         (double) std::max<uint64_t>(0, g_prof_kernel > g_prof_submit ? g_prof_kernel - g_prof_submit : 0) / c,
                         (double) g_prof_d2h / c,
                         (unsigned long long) g_prof_ple_calls,
                         g_prof_ple_calls ? (double) g_prof_ple_us / (double) g_prof_ple_calls : 0.0);
        }
        g_prof_calls = g_prof_us = g_prof_pre = g_prof_host = g_prof_h2d = g_prof_submit = g_prof_gpu = g_prof_kernel = g_prof_d2h = g_prof_ple_calls = g_prof_ple_us = 0;
    }
    g_child = -1;
    g_active = false;
    if (g_shm != nullptr) {
        munmap(g_shm, sizeof(Shm));
        g_shm = nullptr;
    }
    if (g_fd >= 0) {
        ::close(g_fd);
        g_fd = -1;
    }
    if (!g_name.empty()) {
        shm_unlink(g_name.c_str());
        unsetenv(STRATA_PEER_HELPER_SHM_ENV);
        g_name.clear();
    }
}

bool submit_experts(int layer, int n_tok, int k, int n_embd, const float* x, const int32_t* ids,
                    const uint8_t* allowed, uint8_t* owned, float* out_rows, std::string& err) {
    std::lock_guard<std::recursive_mutex> lk(g_mu);
    if (!g_active || g_shm == nullptr) {
        err = "HIP peer helper is not active";
        return false;
    }
    if (g_pending.active) {   // keep shm->out of the earlier request intact before staging a new one
        if (!collect_pending_locked(err)) return false;
    }
    const int n = n_tok * k;
    if (layer < 0 || layer >= g_shm->layers || n_tok <= 0 || n_tok > kMaxTok || n <= 0 || n > kMaxEntries ||
        n_embd != g_shm->n_embd) {
        err = "HIP peer helper: invalid expert request";
        return false;
    }
    const size_t x_bytes = (size_t) n_tok * (size_t) n_embd * sizeof(float);
    const size_t q8_bytes = (size_t) n_tok * (size_t) (n_embd / 32) * 36;
    if (x_bytes > sizeof(g_shm->x) || (n_embd % 32) != 0 || q8_bytes > sizeof(g_shm->x_q8)) {
        err = "HIP peer helper: activation buffer overflow";
        return false;
    }
    g_shm->layer = layer;
    g_shm->n_tok = n_tok;
    static const bool host_q8 = [] {
        const char* v = std::getenv("STRATA_HIP_HOST_Q8");
        return !(v != nullptr && v[0] == '0');
    }();
    if (host_q8) {
        const auto q0 = std::chrono::steady_clock::now();
        quantize_q8_1_rows_host(x, n_tok, n_embd, g_shm->x_q8);
        g_prof_pre += (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - q0).count();
        g_shm->x_q8_ready = 1;
    } else {
        std::memcpy(g_shm->x, x, x_bytes);
        g_shm->x_q8_ready = 0;
    }
    std::memcpy(g_shm->ids, ids, (size_t) n * sizeof(int32_t));
    std::memcpy(g_shm->allowed, allowed, (size_t) n);
    g_shm->error[0] = '\0';
    g_shm->status.store(0, std::memory_order_relaxed);
    g_seq += 1;
    g_pending.active = true;
    g_pending.seq = g_seq;
    g_pending.n = n;
    g_pending.n_embd = n_embd;
    g_pending.owned = owned;
    g_pending.out_rows = out_rows;
    g_pending.t0 = std::chrono::steady_clock::now();
    g_shm->cmd.store(kCmdExperts, std::memory_order_relaxed);
    g_shm->cmd_seq.store(g_seq, std::memory_order_release);
    g_prof_calls++;
    if (!async_experts_on()) return collect_pending_locked(err);
    return true;
}

bool wait_experts(std::string& err) {
    std::lock_guard<std::recursive_mutex> lk(g_mu);
    if (!g_active || g_shm == nullptr) {
        err = "HIP peer helper is not active";
        return false;
    }
    return collect_pending_locked(err);
}

bool run_experts(int layer, int n_tok, int k, int n_embd, const float* x, const int32_t* ids,
                 const uint8_t* allowed, uint8_t* owned, float* out_rows, std::string& err) {
    if (!submit_experts(layer, n_tok, k, n_embd, x, ids, allowed, owned, out_rows, err)) return false;
    return wait_experts(err);
}

bool ple_gather(const uint32_t* rows, size_t n_tokens, float* out, uint64_t /*table_rows*/, std::string& err) {
    std::lock_guard<std::recursive_mutex> lk(g_mu);
    if (!g_active || g_shm == nullptr) {
        err = "HIP peer helper is not active";
        return false;
    }
    if (n_tokens == 0) return true;
    // The shared-memory protocol carries one command at a time: finish an async expert request before
    // writing this command into the same slot (the helper would otherwise see only the newer seq).
    if (g_pending.active && !collect_pending_locked(err)) return false;
    const size_t head_dim = (size_t) g_shm->ple_head_dim;
    for (size_t off = 0; off < n_tokens; off += (size_t) kMaxTok) {
        const size_t chunk = std::min<size_t>((size_t) kMaxTok, n_tokens - off);
        const size_t n = chunk * kPleHeads;
        std::memcpy(g_shm->ple_rows, rows + off * kPleHeads, n * sizeof(uint32_t));
        g_shm->ple_n_tokens = (int32_t) chunk;
        g_shm->error[0] = '\0';
        g_shm->status.store(0, std::memory_order_relaxed);
        g_seq += 1;
        const auto prof_t0 = std::chrono::steady_clock::now();
        g_shm->cmd.store(kCmdPleF32, std::memory_order_relaxed);
        g_shm->cmd_seq.store(g_seq, std::memory_order_release);
        wait_done_locked();
        g_prof_ple_calls++;
        g_prof_ple_us += (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - prof_t0).count();
        if (g_shm->status.load(std::memory_order_acquire) != 0) {
            set_err(err, "HIP peer helper: PLE gather failed");
            return false;
        }
        const size_t elems = n * head_dim;
        if (elems > sizeof(g_shm->ple_out) / sizeof(float)) {
            err = "HIP peer helper: PLE output buffer overflow";
            return false;
        }
        std::memcpy(out + off * kPleHeads * head_dim, g_shm->ple_out, elems * sizeof(float));
    }
    return true;
}

bool ple_gather_raw(const uint32_t* rows, size_t n_tokens, uint8_t* out, uint64_t /*table_rows*/) {
    std::lock_guard<std::recursive_mutex> lk(g_mu);
    if (!g_active || g_shm == nullptr) return false;
    if (n_tokens == 0) return true;
    if (g_pending.active) {
        std::string ignored;
        if (!collect_pending_locked(ignored)) return false;
    }
    const size_t rb = (size_t) g_shm->ple_row_bytes;
    if (rb == 0) return false;
    for (size_t off = 0; off < n_tokens; off += (size_t) kMaxTok) {
        const size_t chunk = std::min<size_t>((size_t) kMaxTok, n_tokens - off);
        const size_t n = chunk * kPleHeads;
        if (n * rb > sizeof(g_shm->ple_raw)) return false;
        std::memcpy(g_shm->ple_rows, rows + off * kPleHeads, n * sizeof(uint32_t));
        g_shm->ple_n_tokens = (int32_t) chunk;
        g_shm->error[0] = '\0';
        g_shm->status.store(0, std::memory_order_relaxed);
        g_seq += 1;
        const auto prof_t0 = std::chrono::steady_clock::now();
        g_shm->cmd.store(kCmdPleRaw, std::memory_order_relaxed);
        g_shm->cmd_seq.store(g_seq, std::memory_order_release);
        wait_done_locked();
        g_prof_ple_calls++;
        g_prof_ple_us += (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - prof_t0).count();
        if (g_shm->status.load(std::memory_order_acquire) != 0) return false;
        std::memcpy(out + off * kPleHeads * rb, g_shm->ple_raw, n * rb);
    }
    return true;
}

} // namespace strata::core::peer
#endif  // !_WIN32
