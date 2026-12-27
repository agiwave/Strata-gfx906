// src/program/generate_support.cpp - generate.cpp 拆分出的 helper 实现（从 generate.cpp 拆出）。
#include "generate_internal.hpp"

namespace strata::program::generate_detail {


// STRATA_DF2_TAP_DUMP=FILE (research, off by default): every prompt tap batch the DFlash2 context takes is appended to FILE as
// int64 pos0, int64 rows, then rows x floats_per_row float32 (the tap rows [rows][taps][n_embd]), for the layer-major / chunk-major
// equivalence test (DF-08).  Nothing runs without the variable.
void df2_tap_dump(const float* dev, int64_t rows, int64_t pos0, int64_t floats_per_row) {
    static const char* path = ::strata::program::RuntimeConfig::value("STRATA_DF2_TAP_DUMP");
    if (path == nullptr || path[0] == '\0' || rows <= 0) return;
    std::vector<float> h((size_t) (rows * floats_per_row));
    if (strata::rt::memcpy(h.data(), dev, h.size() * sizeof(float), strata::rt::CopyDeviceToHost) != strata::rt::Ok) return;
    if (std::FILE* f = std::fopen(path, "ab")) {
        std::fwrite(&pos0, 8, 1, f);
        std::fwrite(&rows, 8, 1, f);
        std::fwrite(h.data(), sizeof(float), h.size(), f);
        std::fclose(f);
    }
}

// logprobs=K / allowed=...: one `LP` line for the token just emitted, from `ver`'s head
// logits for the window row it came from (before sampling, penalties and temperature).
// Format matches the SYCL port's LP line so one server-side reader serves both.
// Called only when the request asked (`req_logprobs >= 0`): a request without logprobs never reaches it, so the
// default path does no work for this and prints exactly what it printed before.
void print_lp_line(const std::vector<float>& row, int32_t token, int k,
                          const std::vector<int32_t>& allowed) {
    if (token < 0 || (size_t) token >= row.size()) {
        std::printf("LP nan\n");
        return;
    }
    float mx = -INFINITY;
    for (const float v : row) mx = std::max(mx, v);
    double se = 0.0;
    for (const float v : row) se += std::exp((double) v - (double) mx);
    const double lse = (double) mx + std::log(se);
    std::printf("LP %.6f", (double) row[(size_t) token] - lse);
    if (!allowed.empty()) {
        // Only the ids the caller named; the server renormalises over them, which is what allowed_token_ids means.
        // The server refuses an id past the vocabulary with a 400 only when it can read the vocabulary size from the
        // tokenizer.  The engine's own vocab() is the authority: an id past it is left off the line, so the logits
        // are never read out of bounds.
        for (const int32_t id : allowed) {
            if (id == token || id < 0 || (size_t) id >= row.size()) continue;
            std::printf(" %d:%.6f", (int) id, (double) row[(size_t) id] - lse);
        }
        std::printf("\n");
        return;
    }
    if (k > 0) {
        static std::vector<int32_t> ord;
        ord.resize(row.size());
        for (size_t v = 0; v < row.size(); ++v) ord[v] = (int32_t) v;
        const int kk = std::min<int>(k, (int) row.size());
        std::partial_sort(ord.begin(), ord.begin() + kk, ord.end(),
                          [&](int32_t a, int32_t b) { return row[(size_t) a] > row[(size_t) b]; });
        for (int j = 0; j < kk; ++j)
            std::printf(" %d:%.6f", ord[(size_t) j], (double) row[(size_t) ord[(size_t) j]] - lse);
    }
    std::printf("\n");
}
// Windows' WDDM driver model: native Windows, or WSL2 (its GPU goes through /dev/dxg to the Windows driver).  There,
// pinning a large arena into two CUDA contexts leaves WDDM refusing every later allocation (the 5080 + 3090 rig);
// a Linux driver has no such limit (#253: the 8 GiB cap cost a 4090 + 3060 split 3x of its prompt speed).
bool under_wddm() {
    static const bool dxg = std::filesystem::exists("/dev/dxg");
    return dxg;
}

// The expert layout is Q4S (a .strata tier's experts read in place, the "sk" layout).  `ExpertLayout::sk` exists only in a build with Q4S
// (STRATA_HAVE_Q4S: the CUDA / HIP q4_lite shape and the SYCL engine); a Metal, CPU-only or Flash-Next build has no Q4S layout.
bool q4s_layout() {
    return false;
}



// May a start short of VRAM be moved off the GPU (strata/core/spill_gate.hpp)?  A discrete card only: not Metal, not an integrated GPU (Strix Halo and the other APUs share the host's RAM).
bool spill_discrete_gpu() {
    static const bool ok = [] {
        int d = 0;
        strata::rt::DeviceProps pr{};
        if (strata::rt::get_device(&d) != strata::rt::Ok || strata::rt::get_device_properties(&pr, d) != strata::rt::Ok) { (void) strata::rt::last_error(); return false; }
        return strata::spill_allowed(false, pr.integrated != 0);
    }();
    return ok;
}

std::string vram_free_note() {
    (void) strata::rt::last_error();
    size_t free_b = 0, total_b = 0;
    if (strata::rt::memory_info(&free_b, &total_b) != strata::rt::Ok) {
        (void) strata::rt::last_error();
        return {};
    }
    char buf[96];
    std::snprintf(buf, sizeof buf, " (%llu MiB of %llu MiB VRAM free on this GPU)", (unsigned long long) (free_b >> 20),
                  (unsigned long long) (total_b >> 20));
    return buf;
}

// The plain reason for an out-of-memory in the loads that follow the request slots' sessions (the draft layer, the native head): with --batch N
// those N sessions came out of the card before the cache was sized, and a card that is short for them has nothing left for these.
std::string vram_batch_hint(const std::string& err, int batch) {
    if (batch < 2 || err.find("out of memory") == std::string::npos) return {};
    char buf[320];
    std::snprintf(buf, sizeof buf, "; this start keeps %d request slots (--batch %d), each a session of its own, so the card is too small for them at this context: "
                  "use a smaller --max-context or fewer --batch slots", batch, batch);
    return buf;
}
void crash_bt_handler(int sig) {
    void* frames[48];
    const int n = backtrace(frames, 48);
    const char msg[] = "strata: fatal signal, call stack:\n";
    int fd = 2;
    if (g_crash_path[0] != '\0') {
        const int f = open(g_crash_path, O_WRONLY | O_CREAT | O_APPEND, 0644);
        if (f >= 0) fd = f;
    }
    (void) !write(fd, msg, sizeof msg - 1);
    backtrace_symbols_fd(frames, n, fd);
    signal(sig, SIG_DFL);
    raise(sig);
}

// EXIT (kfd_quiet.hpp), integrated gfx11 under Linux only: SIGTERM / SIGINT / SIGHUP no longer end the process with kernels in flight
// and the arena registered (the kernel's exit then evicts busy queues: reset 45 on p2006).  The handler only writes the signal's
// number into a pipe; a thread of its own stops the request, releases the verify windows' GPU waits, waits at most 3 s for the
// device, drops the arena's registration only when the device finished, and then ends the process by the same signal (the same
// wait status as before).  Installed only once the card is known to be of that class, only for a signal whose action is still the
// default (nohup's ignored SIGHUP stays ignored); no signal mask is changed.  A second signal during the stop ends it at once.
namespace kfdq_exit {

void handler(int sig) {
    if (strata::core::kfd_quiet::on_signal((int) g_count) == strata::core::kfd_quiet::OnSignal::DefaultAction) {
        signal(sig, SIG_DFL);
        raise(sig);
        return;
    }
    g_count = g_count + 1;
    const unsigned char b = (unsigned char) sig;
    (void) !write(g_pipe[1], &b, 1);
}

[[noreturn]] void stop_and_end(int sig) {
    using clk = std::chrono::steady_clock;
    const clk::time_point base = clk::now();
    auto now = [&] { return std::chrono::duration<double>(clk::now() - base).count(); };
    auto stop = [] { if (std::atomic<bool>* f = g_stop.load()) f->store(true); };
    auto release = [](int ms) { return strata::core::release_gpu_waits_within(ms); };
    auto drain = [](int ms) {
        struct Shared { std::mutex mu; std::condition_variable cv; bool done = false, ok = false; };
        auto sh = std::make_shared<Shared>();
        std::thread([sh] {   // may never return on a GPU that hangs: the wait below is bounded, the process ends anyway
            (void) strata::rt::set_device(g_dev);
            const bool ok = strata::rt::device_sync() == strata::rt::Ok;
            std::lock_guard<std::mutex> lk(sh->mu);
            sh->done = true;
            sh->ok = ok;
            sh->cv.notify_all();
        }).detach();
        std::unique_lock<std::mutex> lk(sh->mu);
        sh->cv.wait_for(lk, std::chrono::milliseconds(ms), [&] { return sh->done; });
        return sh->done && sh->ok;
    };
    int ranges = 0;
    auto unreg = [&] { ranges = strata::core::unregister_arena_ranges(); };
    const strata::core::kfd_quiet::TeardownResult r =
        strata::core::kfd_quiet::teardown(stop, release, drain, unreg, now, strata::core::kfd_quiet::kExitBoundS);
    if (::strata::program::RuntimeConfig::value("STRATA_TRACE") != nullptr)
        std::fprintf(stderr, "strata trace: kfd quiet: signal %d: waits released %s, device drained %s, %d arena ranges unregistered, %.0f ms\n",
                     sig, r.released ? "yes" : "no", r.drained ? "yes" : "no", ranges, now() * 1000.0);
    std::fflush(stdout);
    std::fflush(stderr);
    signal(sig, SIG_DFL);
    raise(sig);
    _exit(128 + sig);
}

void install(int dev) {
    g_dev = dev;
    if (pipe2(g_pipe, O_CLOEXEC) != 0) return;
    std::thread([] {
        strata::platform::name_this_thread("strata-stop");
        unsigned char b = 0;
        for (;;) {
            const ssize_t n = read(g_pipe[0], &b, 1);
            if (n == 1) stop_and_end((int) b);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) return;
        }
    }).detach();
    for (int sig : {SIGTERM, SIGINT, SIGHUP}) {
        struct sigaction old{};
        if (sigaction(sig, nullptr, &old) != 0 || (old.sa_flags & SA_SIGINFO) || old.sa_handler != SIG_DFL) continue;
        struct sigaction sa{};
        sa.sa_handler = handler;
        sigemptyset(&sa.sa_mask);
        sa.sa_flags = SA_RESTART;
        (void) sigaction(sig, &sa, nullptr);
    }
}
}  // namespace kfdq_exit


// STRATA_PIPE_BYIELD_NODRAIN=1 (read once; off by default): with the pipelined groups, a BYIELD that reaches the main
// loop is dropped without draining the groups first.  A pipelined read never gives way (batch_read_piece), so the
// BYIELD is for a read that has ended, and the drain (and the refill after it) did nothing for it
bool pipe_byield_nodrain_env() {
    static const bool on = [] {
        const char* v = ::strata::program::RuntimeConfig::value("STRATA_PIPE_BYIELD_NODRAIN");
        return v && v[0] != '0';
    }();
    return on;
}
// STRATA_ADMIT_MERGE_FIRST=1 (read once; off by default): a batch admission reads the last prompt tokens of its last
// windowed part (up to a window's max_t, the last prompt token included) and its first token in ONE window instead of
// the part's last windows and a window of the last token alone.  A row computes what it computes in any window while
// every expert is in VRAM, and row T-1 is the first window's position with its history and its Philox draw, so the
// token and the state are the same; the rows before it commit as the prompt windows commit them
bool admit_merge_first_env() {
    static const bool on = [] {
        const char* v = ::strata::program::RuntimeConfig::value("STRATA_ADMIT_MERGE_FIRST");
        return v && v[0] != '0';
    }();
    return on;
}
// STRATA_CKPT_POOL=1 (read once; off by default): the serve loop keeps the running-state vectors of the conversation
// checkpoints it drops (evicted, pruned, a batch slot's old one) and saves the next checkpoint into them, so a save
// resizes nothing (no zero-fill of ~118 MB of fresh vectors) and a slot's copy reuses their pages.  Every byte is
// overwritten by the copy, so the checkpoints are the same
bool park_async_env() {   // STRATA_PARK_ASYNC (strata/core/conversation_snapshot.hpp)
    static const bool on = [] { const char* v = ::strata::program::RuntimeConfig::value("STRATA_PARK_ASYNC"); return v != nullptr && v[0] == '1'; }();
    return on;
}
// STRATA_CKPT_POOL: unset = the engine's default (on in a single-stage serve with a conversation cache: park_pool_plan), 0 = off, any
// other value = on.  -1 unset, 0 off, 1 on (read once)
int ckpt_pool_env_state() {
    static const int state = [] {
        const char* v = ::strata::program::RuntimeConfig::value("STRATA_CKPT_POOL");
        return v ? (v[0] != '0' ? 1 : 0) : -1;
    }();
    return state;
}
bool ckpt_pool_env() { return ckpt_pool_env_state() == 1; }
// STRATA_CKPT_POOL_READY=N (opt-in, N = 1..16, read once; only with the pool on, STRATA_CKPT_POOL): the pool keeps N ready
// checkpoints, each a running-state image with its pages in (~118 MB on Qwen3.8-Flash-Next), allocated on a background
// thread after any take.  Unset: the pool holds the dropped checkpoints only, as with STRATA_CKPT_POOL=1 before - that
// variable alone allocates nothing ahead of time and its value is not a count.
// The engine's own count when STRATA_CKPT_POOL_READY is unset (park_pool_plan, set once at the start of a serve with a cache)
std::atomic<size_t>& ckpt_pool_ready_default() { static std::atomic<size_t> n{0}; return n; }
size_t ckpt_pool_ready_env() {
    static const long env = [] {
        const char* v = ::strata::program::RuntimeConfig::value("STRATA_CKPT_POOL_READY");
        return v ? std::atol(v) : -1L;
    }();
    if (env < 0) return ckpt_pool_ready_default().load();
    return env >= 1 ? (size_t) std::min(16L, env) : (size_t) 0;
}
// how many dropped checkpoints the pool keeps (a batch admission drops and takes about two): 2, or more when STRATA_CKPT_POOL_READY asks
size_t ckpt_pool_cap_env() { return std::max<size_t>(2, ckpt_pool_ready_env()); }
// STRATA_PARK_SEGPOOL_MIB=N (read once; Linux only, inert where the OS layer is not written - Windows, macOS): the host buffers of parked
// conversations (K/V segments of 512 KiB and more) come from one arena of N MiB (at most a quarter of the conversation cache) that a
// background thread makes resident, so a park's first touch of fresh pages is paid once at start instead of at every park (include/
// strata/core/conversation_segment_pool.hpp).  Unset: the engine's default, min(2 GiB, a quarter of the cache) in 64 MiB steps
// (park_pool_policy.hpp); 0: off (a diagnostic switch).  Its idle bytes count against --conversation-cache-mib and are given back
// before any parked conversation is evicted and before the RAM floor is reached.  Every byte a park writes is the same; only where
// the buffers live differs.  -1: unset.
long long park_segpool_env_mib() {
    static const long long mib = [] {
        const char* v = ::strata::program::RuntimeConfig::value("STRATA_PARK_SEGPOOL_MIB");
        if (v == nullptr) return -1LL;
        const long long n = std::atoll(v);
        return n > 0 ? n : 0LL;
    }();
    return mib;
}
// STRATA_CKPT_THREADS=1 (read once; off by default): a layer split's checkpoint saves every stage's part at once, the
// first on the calling thread and each later stage's on a thread of its own device (kept for the process: the copies'
// private streams are per thread), instead of one stage after the other.  Each part is the same copy of the same state
bool ckpt_threads_env() {
    static const bool on = [] {
        const char* v = ::strata::program::RuntimeConfig::value("STRATA_CKPT_THREADS");
        return v && v[0] != '0';
    }();
    return on;
}
// STRATA_SLOT_CKPT_MOVE=1 (read once; off by default): a batch admission MOVES its own turn checkpoint into the slot
// instead of copying it (~112 MB of host vectors).  The main session's chain no longer holds it, so the request path
// looks for it in the slots' checkpoints too: while the main session's cells still hold its tokens it is restored there
// as before (no K/V copy), else an active slot holding it gives it back like an idle one (a second request with the
// same history).  The same bytes are restored from another container, so the tokens are the same.  It keeps the
// dropped checkpoints' storage as STRATA_CKPT_POOL does (the slot's old checkpoint is the next save's)
bool slot_ckpt_move_env() {
    static const bool on = [] {
        const char* v = ::strata::program::RuntimeConfig::value("STRATA_SLOT_CKPT_MOVE");
        return v && v[0] != '0';
    }();
    return on;
}
// STRATA_SLOT_COPY_BATCHSYNC=1 (read once; off by default): the direct slot copy (STRATA_SLOT_COPY_DIRECT) only queues
// its copies on each device's private copy stream and synchronizes every device once at the end, instead of waiting
// for each of its ~116 copies.  A streamed K/V state's residency refresh waits for its copies through an event.  The
// same copies in the same order on one stream, so the slot holds the same bytes
// STRATA_SLOT_CKPT_CARRY_MIB=N (read once; N = MiB; 0 = no limit): how much of the checkpoint chain a batch admission
// copies into the slot.  #6533 carries EVERY prefix checkpoint of the chain into the slot, and a checkpoint is a
// running-state image (~118 MB on Qwen3.8-Flash-Next) plus its token ids and every stage's copy of them: a chain of a
// thousand checkpoints is tens of gigabytes copied per admission, inside the batch loop, so every request of the
// engine waits while the GPUs sit idle (the work is host memory, not the SMs).  With a limit the most recently used
// checkpoints are carried (a rewritten history diverges at a recent turn) and a pinned prefix first of all; 0 carries
// every one of them, as #6533 does.
size_t slot_ckpt_carry_mib_env() {
    static const size_t n = [] {
        const char* v = std::getenv("STRATA_SLOT_CKPT_CARRY_MIB");
        if (v == nullptr) return (size_t) 0;
        const long long r = std::atoll(v);
        return r > 0 ? (size_t) r : (size_t) 0;
    }();
    return n;
}
// STRATA_SLOT_CKPT_CHAIN_MIB=N (read once; N = MiB; 0 = no limit): how much host memory one conversation's checkpoint
// chain may hold.  The count budget (--prompt-cache) bounds how many checkpoints the chain holds, not how much memory
// that is: a checkpoint's size depends on the model, on the layer split and on the conversation.  The chain is what a
// parked conversation's image carries, so this is what decides how much memory the serve holds; with the count budget
// alone a long agent session parked tens of gigabytes per conversation.  0: only the count budget applies.
size_t slot_ckpt_chain_mib_env() {
    static const size_t n = [] {
        const char* v = std::getenv("STRATA_SLOT_CKPT_CHAIN_MIB");
        if (v == nullptr) return (size_t) 0;
        const long long r = std::atoll(v);
        return r > 0 ? (size_t) r : (size_t) 0;
    }();
    return n;
}
bool slot_copy_batchsync_env() {
    static const bool on = [] {
        const char* v = ::strata::program::RuntimeConfig::value("STRATA_SLOT_COPY_BATCHSYNC");
        return v && v[0] != '0';
    }();
    return on;
}

// perf-review D-4: the lent slots are refilled with queued copies and one wait; STRATA_REFILL_BLOCKING=1 waits on each
// A file-backed arena on AMD (STRATA_ARENA_MMAP; the engine raises ROCclr's pin-in-place threshold, see main): an
// adaptive swap copies one expert straight from the mapped file.  Through ROCclr's staging that copy blocks the host
// (decode windows of 150+ ms); instead the batch's pages are locked here for the async copies and unlocked when they
// have landed (unpin_blobs), so the release that follows can hand them back.  Neighbouring experts share a page and
// a copy from a range only PART of which is registered fails ("invalid argument"), so the page ranges are merged
// first and each merged span is registered once.  A span that does not register is copied through the staging
// path.  Portable: a layer split copies to either card.
// Whether pin_blobs locks anything (AMD on Linux with STRATA_ARENA_MMAP=1): the callers only gather the swaps' spans
// then - `blob()` is not free (it counts reads, and the file tier may assemble the blob), so the default runs skip it.
bool pin_blobs_on() {
    static const bool on = ::strata::program::RuntimeConfig::value("STRATA_ARENA_MMAP") && ::strata::program::RuntimeConfig::value("STRATA_ARENA_MMAP")[0] == '1';
    return on;
}
// #884 (HIP, opt-in STRATA_HIP_ADAPT_KERNEL_COPY=1): an adaptive swap's host-to-device copy as a kernel on the refill stream
// instead of a copy-engine (SDMA) memcpy.  2x RX 6900 XT hung after a long prompt only with the MMQ prompt path, adaptive swaps
// AND SDMA together (any one off avoids it; the barrier packet that never passes is a ROCm-side problem, #884).  This keeps
// the swaps off SDMA without turning SDMA off for the prompt read (HSA_ENABLE_SDMA=0 costs 10-24% of it).  Needs the source to
// be mapped, 16-byte aligned memory (the registered arena); anything else takes the normal cudaMemcpyAsync.
strata::rt::Error adapt_copy_h2d(void* dst, const void* src, size_t bytes, strata::rt::Stream st) {
    static const bool kernel = [] {
        const char* e = ::strata::program::RuntimeConfig::value("STRATA_HIP_ADAPT_KERNEL_COPY");
        const bool on = e != nullptr && e[0] == '1';
        if (on) std::fprintf(stderr, "strata: STRATA_HIP_ADAPT_KERNEL_COPY=1: adaptive swaps copy with a kernel, not SDMA (#884)\n");
        return on;
    }();
    if (kernel && bytes % 16 == 0 && ((uintptr_t) src & 15) == 0 && ((uintptr_t) dst & 15) == 0) {
        void* dsrc = nullptr;
        if (strata::rt::host_get_device_pointer(&dsrc, const_cast<void*>(src), 0) == strata::rt::Ok && dsrc != nullptr) {
            strata::kernels::copy_from_mapped((float*) dst, (const float*) dsrc, (int64_t) (bytes / 4), (void*) st);
            return strata::rt::last_error();
        }
        (void) strata::rt::last_error();   // not registered / not mapped: the ordinary copy
    }
    return strata::rt::memcpy_async(dst, src, bytes, strata::rt::CopyHostToDevice, st);
}
int pin_blobs(std::vector<std::pair<uintptr_t, uintptr_t>> r, std::vector<void*>& live) {
    int failed = 0;   // ranges left pageable (a copy from them still works, through the driver's staging)
    if (!pin_blobs_on() || r.empty()) return 0;
    for (auto& [a, e] : r) { a &= ~(uintptr_t) 4095; e = (e + 4095) & ~(uintptr_t) 4095; }
    std::sort(r.begin(), r.end());
    size_t k = 0;
    for (size_t i = 1; i < r.size(); ++i) {
        if (r[i].first <= r[k].second) r[k].second = std::max(r[k].second, r[i].second);
        else r[++k] = r[i];
    }
    r.resize(k + 1);
    for (const auto& [a, e] : r) {
        if (strata::rt::host_register((void*) a, (size_t) (e - a), strata::rt::HostRegisterReadOnly | strata::rt::HostRegisterPortable) ==
            strata::rt::Ok)
            live.push_back((void*) a);
        else {
            (void) strata::rt::last_error();
            ++failed;
        }
    }
    return failed;
}
void unpin_blobs(std::vector<void*>& v) {
    for (void* p : v) (void) strata::rt::host_unregister(p);
    (void) strata::rt::last_error();
    v.clear();
}

// STRATA_RSS_TRACE=1: the process's mapped file pages (the arena) at a startup step - who reads the arena back
void rss_probe(const char* where) {
    static const bool on = ::strata::program::RuntimeConfig::value("STRATA_RSS_TRACE") != nullptr;
    if (!on) return;
    FILE* f = std::fopen("/proc/self/status", "r");
    if (!f) return;
    char line[256];
    long long kb = -1;
    while (std::fgets(line, sizeof line, f))
        if (std::strncmp(line, "RssFile:", 8) == 0) { kb = std::atoll(line + 8); break; }
    std::fclose(f);
    std::fprintf(stderr, "strata rss: %s: RssFile %.2f GiB\n", where, (double) kb / (1024.0 * 1024.0));
    std::fflush(stderr);
}

bool refill_blocking() {
    static const bool v = ::strata::program::RuntimeConfig::value("STRATA_REFILL_BLOCKING") != nullptr;
    return v;
}

// --pipeline-windows: every STRATA_PIPELINE_* test and tuning variable (THETA, FORCE_MISS, SWITCH, LOG, TRACE, DOOM_SKIP,
// LOOKUP_PON, PRESTAGE, AGREE, SNAP_OVERLAP, SPEC_DEPTH) is read only with STRATA_PIPELINE_DEBUG=1; without it the
// defaults apply.
const char* pipe_dbg_env(const char* name) {
    static const bool on = [] { const char* v = ::strata::program::RuntimeConfig::value("STRATA_PIPELINE_DEBUG"); return v != nullptr && v[0] != 0 && v[0] != '0'; }();
    return on ? ::strata::program::RuntimeConfig::value(name) : nullptr;
}

void usage() {
    std::fputs(
                 "strata generate --pack DIR --tokens \"1,2,3\" [options]\n"
                 "\n"
                 "  --pack DIR           the pack directory (default pack/full)\n"
                 "  --device-policy P     hot-cold[-ple] roles: cuda-cpu, cuda-ram, cuda-hip, hip-cpu, hip-ram;\n"
                 "                       --cold-device and --ple-device override one role (cpu | ram | hip)\n"
                 "  --device-order LIST   device priority list, e.g. cuda:0,hip:0,cpu (earlier devices hold the hottest\n"
                 "                       blocks and overflow to later ones); overrides --device-policy when both are given\n"
                 "  --device-budget LIST  exact byte budgets per device, e.g. cuda:0=10737418240,hip:0=21474836480;\n"
                 "                       integer bytes or KiB/MiB/GiB suffixes (no floats); the engine allocates PLE and\n"
                 "                       experts from these budgets\n"
                 "  --scheduler NAME      layered (default) | parallel | hybrid; all use the same placement table\n"
                 "  --tokens LIST        the prompt as comma-separated token IDS (required)\n"
                 "  --tokens-file PATH   pretokenized prompt, commas or whitespace (alternative to --tokens)\n"
                 "  --gpu LIST           run on these GPUs, comma-separated nvidia-smi/PCI indices (default: every\n"
                 "                       visible one); sets CUDA_VISIBLE_DEVICES/CUDA_DEVICE_ORDER inside the engine,\n"
                 "                       so a caller never has to export environment variables\n"
                 "  --ple-gguf PATH      required PLE table (original second GGUF shard); with --native, the model's\n"
                 "                       shard that holds per_layer_token_embd.weight when not given\n"
                 "  --no-ple             explicit diagnostic ablation of the PLE layer\n"
                 "  --ple-io direct|mmap|ram|anon  n-gram table reads (plan v0.3 P2). direct (default): unbuffered SSD\n"
                 "                       reads, the table never enters RAM or the file cache; mmap: A/B arm;\n"
                 "                       ram: the whole table locked in RAM at start (VirtualLock on Windows,\n"
                 "                       mlock elsewhere), so no SSD read sits on the prompt or token path\n"
                 "                       anon: read the whole table sequentially into swappable anonymous memory at startup\n"
                 "  --ple-row-cache N    bounded cache of fetched rows, 90 B each (default 1048576; 0 = off)\n"
                 "  --ple-inflight N     outstanding SSD reads (default 256)\n"
                 "  --ple-delay-us U     fault injection: each row read completes no earlier than U us\n"
                 "  --ple-sync-submit    A/B arm: submit table reads on the token thread (default: an I/O thread)\n"
                 "  --kv fp16|int8       KV storage (plan v0.3 P7): int8 codes + fp16 scale per 64 values, half the\n"
                 "                       VRAM; default fp16 until gate G-C accepts int8\n"
                 "  --kv q4_0            4-bit K/V after a Hadamard rotation (PR #21): half of int8's memory,\n"
                 "                       slightly lower precision (see bench/results/2026-09-27-kv-q4)\n"
                 "  --kv fp8             E4M3 K and V with one fp16 scale per 64 values (int8's bytes, CUDA-tested; prompt attention on fp16 tensor cores)\n"
                 "  --kv k8v4            hybrid: INT8 K (exact attention scores) + rotated Q4_0 V, 816 B/cell\n"
                 "                       (vs int8's 1,056); streams with --kv-resident too\n"
                 "  --kv-resident N      KV streaming: keep N cells of each QSA layer in VRAM (min 20480) and the\n"
                 "                       whole K/V in pinned RAM; the freed VRAM goes to expert slots. 0 (default):\n"
                 "                       all of it in VRAM. A context of N cells or fewer is not streamed\n"
                 "  --kv-grow            the K/V takes VRAM only for the cells the requests reach and the expert\n"
                 "                       cache holds the rest, giving slots back as the context grows (one GPU, with\n"
                 "                       --expert-profile; STRATA_KV_GROW=1/0 also). Default: the whole --max-context\n"
                 "                       allocated at start\n"
                 "  --stream-token       enqueue token work on the session stream (experimental)\n"
                 "  --check-logits       copy and check all logits in the stream-token path\n"
                 "  --gr-fp32-activations  experimental CUDA-oracle GR activation precision\n"
                 "  --gr-native-mmvf      experimental pinned GR norm/projections; implies FP32 activations\n"
                 "  --native-bf16         experimental CUDA-oracle SSM/router/indexer BF16 projections\n"
                 "  --native-bf16-extra   experimental CUDA-oracle PLE/shared gate BF16 projections\n"
                 "  --native-ple-key      experimental native PLE key; requires --native-dense-gguf\n"
                 "  --native-moe-combine  experimental pinned CUDA routed/shared combination\n"
                 "  --native-gdn          experimental pinned CUDA GDN norms/gates/recurrence\n"
                 "  --native-flash-attn-short  diagnostic pinned vector attention; --max-context <=256\n"
                 "  --native-qsa-indexer  experimental pinned indexer key cache and pooling\n"
                 "  --native-qsa          experimental pinned QSA normalization and output gate\n"
                 "  --native-rope         experimental pinned text-only CUDA rotary arithmetic\n"
                 "  --native-ple-postops  experimental pinned PLE postprojection arithmetic\n"
                 "  --native-router       experimental pinned CUDA 512-expert top-10 routing\n"
                 "  --cpu-oracle-q8-0     experimental pinned CPU expert quantization and dot reduction\n"
                 "  --native SHARD1      every full-context native path at once (plan v0.3 P1): stream-token,\n"
                 "                       GR MMVF, BF16, head, dense + PLE key, MoE combine, GDN, router, QSA,\n"
                 "                       indexer, RoPE, PLE postops, and the CPU q8_0 contract unless the\n"
                 "                       expert cache is on. Individual --native-* flags stay for A/B.\n"
                 "  --native-head-gguf PATH  the output head on the native kernels (its GGUF type), from model shard 1; requires --stream-token\n"
                 "  --embd-gguf PATH     the token embedding from this GGUF instead of --native's (tools/embd_bf16_pack.py:\n"
                 "                       BF16 as the checkpoint ships it; mapped host memory, no VRAM)\n"
                 "  --native-dense-gguf PATH native GDN/QSA/shared projections; repeat for each source model shard\n"
                 "  --expert-cache-cpu-order  experimental GPU expert reduction matching CPU order\n"
                 "  --max-new N          tokens to generate (default 16)\n"
                 "  --max-context N      KV/state capacity (default 4096)\n"
                 "  --rope-scaling T     extend the context past the trained one: none, linear\n"
                 "                       (position interpolation) or yarn - llama.cpp's types and names.\n"
                 "                       Default: the model file's rope keys, else none. Fixed at startup:\n"
                 "                       K in the cache is post-RoPE, so one run one scaling\n"
                 "  --rope-scale F       the extension factor for linear/yarn (default: the model file's\n"
                 "                       factor, else 1 = off)\n"
                 "  --rope-freq-base N   the raw ggml knobs: the frequency base (0 = the model's 1e7) and\n"
                 "  --rope-freq-scale F  the angle shrink (0 = 1/--rope-scale)\n"
                 "  --yarn-orig-ctx N    the trained context the correction targets (0 = the model file's\n"
                 "                       original_context_length, else its context_length, else 262144)\n"
                 "  --yarn-ext-factor F --yarn-attn-factor F --yarn-beta-fast F --yarn-beta-slow F\n"
                 "                       YaRN's knobs; defaults: -1 (auto: 1 for yarn), 1, 32, 1\n"
                 "  --greedy             argmax (the default)\n"
                 "  --seed S             enable sampling with this Philox seed\n"
                 "  --top-k N --top-p F --temperature F\n"
                 "  --dump-logits PATH   write one line of raw logits per position\n"
                 "  --logits-stride N    store every Nth row plus final input (default 1); N>1 requires --max-new 1\n"
                 "  --dump-residual PATH write the final R (hc x n_embd, f32) for head bisection\n"
                 "  --dump-layers PATH   write R after EVERY layer, per position: the C1 bisection ladder\n"
                 "  --dump-halves PATH   write both halves' block_out and inject per layer: the half bisection\n"
                 "  --dump-routing PATH  write the routed expert ids and weights per layer per position (P0.S8)\n"
                 "  --no-capture         run the layers directly instead of replaying graphs\n"
                 "  --shared-late        A/B: shared expert after the CPU pool (default: overlapped with it)\n"
                 "  --keep-canonical     A/B: also load canonical copies of natively served tensors (more VRAM)\n"
                 "  --vision             --serve takes images too (GENI requests; embeddings from strata-vision)\n"
                 "  --prompt-cache N     --serve: keep N conversation checkpoints between requests (default 6, ~118 MB\n"
                 "                       of RAM each; 0 = read every prompt from the start)\n"
                 "  --conversation-cache-mib N  --serve: RAM budget for parked conversations (default: sized from the free RAM, up to 8192; 0 = off)\n"
                 "  --conversation-cache-slots N  --serve: at most N parked conversations (default 4)\n"
                 "  --conversation-cache-swap-block-mib N  --serve: host K/V exchange block, 0..256 MiB (default 0: off)\n"
                 "  --conversation-cache-min-free-mib N  --serve: RAM floor (under MemAvailable, the cgroup limits and\n"
                 "                       --memory-limit-mib) when parking, saving or restoring a session (default 2560)\n"
                 "  --memory-limit-mib N  --serve: the total RAM (MiB) this engine's container or cgroup may use, when\n"
                 "                       the container cannot see its real limit (also STRATA_MEMORY_LIMIT_MIB; the flag\n"
                 "                       wins; 0 = none). Parking and session save/restore keep their floor under it\n"
                 "  --conversation-cache-min-tokens N  --serve: park only conversations of at least N tokens, so\n"
                 "                       short side requests do not take the slots a long one needs (default 0 = park any)\n"
                 "  --conversation-cache-park-gain N  --serve: park only after the conversation advanced N tokens past\n"
                 "                       the copy it would supersede, so a turn that grew by a few hundred tokens does not\n"
                 "                       write a whole snapshot that the next turn drops (default 0 = park every turn)\n"
                 "  --conversation-cache-rewind-keep N  --serve: when a request resumes this conversation and at most N\n"
                 "                       of its live tokens are past that point (the answer a client that strips reasoning\n"
                 "                       did not send back), skip parking it (default 0 = park; the suffix is re-read only\n"
                 "                       if that branch is revisited)\n"
                 "  --session-min-free-mib N  --serve: disk space a SAVE must leave free (default 4096; 0 = no check)\n"
                 "  --session-save-reclaim  --serve: reclaim unpinned host caches if SAVE needs RAM (opt-in)\n"
                 "  --vram-elastic       --serve (#533, opt-in, NVIDIA): the expert cache in segments (--vram-segment-mib,\n"
                 "                       default 512), so the command `VRAM <reserve_mib>` (the server's POST /v1/vram) can\n"
                 "                       give VRAM back to other programs between requests and take it back later\n"
                 "  --batch N / --slots N  --serve (opt-in): up to N requests decode together in batch slots (2..8\n"
                 "                       normally; --batch-mtp waves more through eight-row windows),\n"
                 "                       each slot with its own session (VRAM like the main one); docs/BATCHING.md\n"
                 "  --batch-mtp          --batch (opt-in, needs --mtp and --spec): each slot also verifies one MTP proposal per\n"
                 "                       window (STRATA_BATCH_MTP=1 does the same); works on one GPU and on a layer split (the\n"
                 "                       slot drafters sit on the last stage's GPU; not with --batch-groups); needs VRAM per slot\n"
                 "  --batch-groups G     --batch with a layer split: the slots in G groups pipelined through the GPUs\n"
                 "  --pipeline-windows N --serve with a layer split on two GPUs (on by default for 2+ stages on AMD gfx12;\n"
                 "                       STRATA_PIPELINE_AUTO=0 or N=0 turns it off): one conversation's verify windows\n"
                 "                       with the GPUs overlapped - 1 = the prompt's short reads, 2 = decode as well\n"
                 "                       (stage 0 runs the next window while stage 1 verifies this one); docs/MULTI_GPU.md\n"
                 "  --trim-stage-weights a layer split (the default): each GPU loads only its own layers' dense weights\n"
                 "  --prompt-cache-every N  --serve: also checkpoint every N fresh prompt tokens (default 16384, 0 = off)\n"
                 "  --prompt-cache-tail  --serve, single GPU: one extra checkpoint near the prompt's end, at an existing\n"
                 "                       chunk boundary (default off; requires --prompt-cache and --prompt-cache-every > 0)\n"
                 "  --prompt-cache-spread  --serve: keep the checkpoints spread back from the conversation's end (dense\n"
                 "                       near it, thinner further back) instead of the most recently used: a client that\n"
                 "                       rewrites its history N tokens back reads about N again, not the whole conversation\n"
                 "  --turn-token ID      --serve: the token that opens a chat turn (default 248045, <|im_start|>)\n"
                 "  --tail-role-token ID --serve: a turn of this role right before the last turn is left out of\n"
                 "                       the conversation checkpoint (a trailing effort turn; default -1 = off)\n"
                 "  --short-read N       --serve: read at most N fresh text tokens through the decode windows instead\n"
                 "                       of the batched prompt path (default 64, or 24 on Windows Strix Halo with a\n"
                 "                       UD-Q4_K_XL set, where the batched path is quicker from 26 tokens; 0 = off).\n"
                 "                       A reused prefix above 8,192 tokens shrinks N by 1 token per 32 prefix tokens\n"
                 "                       (at least 256): the batched path's ~2 s expert stream stays worth it sooner\n"
                 "                       at a long context (measured: 4.3 ms a token at 16K, about 6 ms at 150K)\n"
                 "  --prefill-yield-tokens N  --serve --batch: a prompt read beside decoding slots goes in pieces of N\n"
                 "                       tokens (on the prompt chunk grid) with ONE decode step for every slot between\n"
                 "                       two (default: STRATA_PREFILL_YIELD_TOKENS, unset = off; 0 = off)\n"
                 "  --prefill-head-alias --serve: unload the native output head while each fresh prompt is read,\n"
                 "                       then release prompt buffers and reload it before decode\n"
                 "  --suffix-draft N     prompt lookup: draft from an earlier repeat of the last N+ tokens of context\n"
                 "                       when it pays (default 3; 0 = MTP only)\n"
                 "  --mtp-max-t M        cap the MTP's windows at M tokens (0 = --spec; longer ones come from suffixes)\n"
                 "  --lookup-max-t N     prompt-lookup windows up to N (<= 16) tokens (default 12 on one GPU in the 8-row CUDA build, not Metal; 0 = off);\n"
                 "                       copy-heavy edits gain, each extra window size costs a graph (~20-35 MiB of VRAM)\n"
                 "  --lookup-sizes A,B   the lookup window sizes past the MTP's (default: MTP+1, MTP+2 and N)\n"
                 "  --spec N             the MTP drafter's verify window: how many tokens it proposes per check (setup\n"
                 "                       writes 4; --suffix-draft lets it grow by 2, up to 8, where a repeat is likely)\n"
                 "  --spec-min-p P       how sure the draft layer must be to extend a verify window by another guess\n"
                 "                       (setup writes 0.5; --calibrate measures it on this PC, see docs/DETAILS.md)\n"
                 "  --spec-long-ctx N    a request whose prompt has N tokens or more drafts one token per check whatever\n"
                 "                       --spec says (a deeper window pays at a short context, costs at a long one); 0 = off\n"
                 "  --lookup-chain K     opt-in: after the MTP's drafts, add up to K prompt-lookup drafts that continue\n"
                 "                       them (the window grows to at most 8; default 0 = off)\n"
                 "  --lookup-chain-min M  the shortest context match --lookup-chain extends on (default 3)\n"
                 "  --mtp-hnorm pooled|stream  the draft layer's hidden-input norm: one RMS over all four streams\n"
                 "                       (default) or one per stream (llama.cpp's MTP graph)\n"
                 "  --mtp-q4 all|proj|head  opt-in: the draft layer's projections and/or draft head as 4-bit copies\n"
                 "                       (head/all need the draft head's subset: --mtp-draft-vocab / rt/draft_vocab.bin)\n"
                 "  --mtp-draft-vocab FILE  opt-in: the draft head's token subset (default <mtp>/draft_vocab.bin)\n"
                 "  --draft mtp|dflash2  the draft source (default mtp); dflash2 needs --draft-model PACK (tools/dflash2_pack.py)\n"
                 "                       and loads no MTP layer (--draft-fallback mtp keeps it as the fallback) (opt-in, Flash-Next, CUDA / HIP)\n"
                 "  --draft-tap output|block-input  which tensor of each target layer PACK reads (default auto: block-input\n"
                 "                       for Qwen4 / cfg tap block-input packs, output for Flash-Next and other packs;\n"
                 "                       passing --draft-tap output or block-input always overrides) (CUDA / HIP)\n"
                 "  --draft-fallback mtp|none  with --draft dflash2 (default none): none = the MTP layer is not loaded at all, DFlash2 is the only drafter and a DFlash2 that cannot start is an error;\n"
                 "                       mtp = load both, the MTP drafts if DFlash2 cannot start (--draft auto always loads both)\n"
                 "                       (the MTP layer's ~0.9 GiB of VRAM goes to the expert cache; --mtp DIR is still needed for DIR/draft_vocab.bin)\n"
                 "  --draft-conf P       with --draft dflash2: end the window where the product of the selector's probabilities falls below P (default 0.35 on q4_lite desktop Blackwell cc 12.0 (15 GB+) and Ampere cc 8.6, else 0 = --spec-min-p)\n"
                 "  --draft auto         (serve) both drafters stay current; a request picks one: draft=mtp|dflash2, else --draft-rule df2|mtp|learn;\n"
                 "                       MTP requests use --draft-mtp-spec N (default 4) and --draft-mtp-min-p P\n"
                 "  --draft-cap N        the widest verify window with --draft dflash2 (default by card: 8 on Strix Halo / iGPU and on desktop Blackwell cc 12.0 with 15 GB or more, 6 on other Blackwell, --spec as given elsewhere)\n"
                 "  --control-vector-scaled FILE:SCALE[,...]  a control vector GGUF on the residual stream (llama.cpp's\n"
                 "                       format; --control-vector FILE = scale 1).  --serve: requests switch it (cvec=0|1)\n"
                 "  --control-vector-layer-range A B  the layers it follows (inclusive; default 1 .. the last)\n"
                 "  --cvec-mode add|project  h += s v (default) or h -= s (h.v) v with v unit\n"
                 "  --cvec-dir per-layer|single:L  each layer's own direction (default) or layer L's everywhere (project)\n"
                 "  --loop-adapter FILE  Looped Qwen3.8-Flash-Next recurrent adapter (.safetensors + optional sibling .json)\n"
                 "  --loop-passes N      recurrent core passes T when --loop-adapter is set (default 2; supports 2..8; 2..3 for the Qwen4 dual-coda file)\n"
                 "  --loop-coda SET      Qwen4-35B-A3B-Loop.safetensors only: universal (Ultra / Balanced / GGUF, default) or compact (the Compact tier)\n"
                 "  --loop-cd-omega F    optional ratio-preserving LoopCD-Hidden weight after final pass (default 0.0)\n"
                 "  --loop-cd-thinking   opt-in: gate LoopCD-Hidden to active <think>...</think> spans only\n"
                 "  --loop-cd-think-ids START END  <think> and </think> token IDs (default 248068 248069; implies --loop-cd-thinking)\n"
                 "  --no-token-graph     A/B: two graphs per layer (the host launches each) instead of one per token\n"
                 "  --no-fused-gr        A/B: the six-kernel hyper-connection read and a separate write (native)\n"
                 "  --prefill CHUNK      batched prompt processing in chunks of CHUNK tokens (needs --native); auto =\n"
                 "                       the largest chunk up to 8192 whose buffers the expert cache can lend;\n"
                 "                       auto:16384 / auto:32768 (or STRATA_PREFILL_AUTO_MAX) allow bigger ones\n"
                 "  --prefill-pipe R     opt-in, a layer split: prompt chunks sized so the stages read at once - R is\n"
                 "                       this PC's b/a in tokens (setup's --calibrate measures it); 1 only evens out\n"
                 "                       the buffers' chunk count (STRATA_PREFILL_EQUAL's rule); 0 off (default; or\n"
                 "                       STRATA_PREFILL_PIPE)\n"
                 "  --no-pool            skip the CPU expert pool (the GPU-only floor)\n"
                 "  --sync-every-layer   debug: synchronise after every layer\n"
                 "  --ple-gguf PATH      the n-gram/PLE shard.  WITHOUT IT LAYER 1's PLE IS SILENTLY SKIPPED,\n"
                 "                       which changes every number downstream - pass it for any real run\n"
                 "  --dump-mixed PATH    write the post-attention residual (n_embd, f32)\n"
                 "  --stage-timing       per-stage KERNEL-COUNT shares.  NOT a time profile: an uncaptured\n"
                 "                       event interval includes host gaps, so run with --gpu-only-full first\n"
                 "  --graph-only         MEASURE: replay the 48 `pre` graphs only.  OMITS the 48 `post` graphs\n"
                 "                       and the LM head, so it is NOT the GPU floor (R0.3, Memory/ERRORS.md A4)\n"
                 "  --gpu-only-full      MEASURE: replay pre+post for all 48 layers plus the LM head, no pool.\n"
                 "                       THE TRUE PER-TOKEN GPU FLOOR.  Quote this one, not --graph-only.\n"
                 "  --stats              print the per-stage breakdown\n"
                 "  --spec-follow PATH   benchmarks: emit this continuation (token ids) instead of the argmax and\n"
                 "                       accept the drafts that match it, so speculation settings compare on the\n"
                 "                       same text (with --spec; not --serve)\n"
                 "  --window-hashes PATH per verify window, a line with its index, position, size, a 64-bit hash of\n"
                 "                       its final residual rows and its argmaxes: two builds that do the same\n"
                 "                       arithmetic write the same file (use with --spec-follow, --adapt-every 0)\n"
                 "  --deterministic      (or STRATA_DETERMINISTIC=1; off by default) the same prompt and settings give the\n"
                 "                       same answer on every run: every missed expert is computed on the GPU (--pcie-frac 1\n"
                 "                       when you give none) and the prompt does not use CPU experts\n"
                 "                       (STRATA_PREFILL_CPU_SHARE=0). Decode about 3% slower with the model mostly cached\n"
                 "  --gpu-stages         R0.9: capture the layer as three graphs (mixer / ffn+router / post)\n"
                 "                       and time them from OUTSIDE the capture.  The per-stage table on the\n"
                 "                       real graph that --stage-timing cannot give.  Prints and exits.\n"
                 "  --expert-profile P   R4.2e: pre-load the VRAM tier from a `profile.bin` (see\n"
                 "                       tools/make_profile.py) instead of admitting on first use.\n"
                 "  --expert-profile-save P  --serve, #477: save what the adaptive tier learned (the experts in\n"
                 "                       VRAM, then the routing counted since the start) as a profile at P, on\n"
                 "                       QUIT and every --expert-profile-save-every MIN minutes (default 10;\n"
                 "                       0 = on QUIT only) between requests; start from it with --expert-profile P\n"
                 "  --no-hit-poke        R4.2d's A/B arm.  The hit path pokes the driver once right after its\n"
                 "                       launch so the GPU starts while the CPU pool runs; without it the work\n"
                 "                       waits for the next driver entry and does not overlap at all.\n"
                 "  --no-ple-prefetch     A/B arm: read the PLE table's sixteen rows one at a time, instead of\n"
                 "                       issuing them in one PrefetchVirtualMemory call.\n"
                 "  --expert-cache N     R4: keep N expert blobs resident in VRAM and compute their rows on the\n"
                 "                       GPU via `moe_hit_grouped_s2`.  DEFAULT 0.  Measured at 4096 slots\n"
                 "                       with --expert-cache-per-layer: 54.4% hits, CPU pool drain 19.1 -> 10.3\n"
                 "                       ms/token, -2.7 ms/token end to end.\n"
                 "  --expert-cache-device1 N|auto  fill CUDA1 with N experts or as many as fit\n"
                 "  --expert-cache-device2 N|auto  fill CUDA2 with more experts\n"
                 "  --expert-cache-device3 N|auto  fill CUDA3 with more experts\n"
                 "  --remote-expert-opt   enable remote-expert decode optimizations (serve mode)\n"
                 "  --expert-cache-remote-placement stripe|layer  distribute expert ranks or whole\n"
                 "                       layers across CUDA1..3 (default: stripe)\n"
                 "  --peer-device N      a second GPU as an adaptive expert-cache tier (rows over P2P; it also\n"
                 "                       computes its experts' prompt rows).  Not with --layer-split or\n"
                 "                       --expert-cache-device1..3.  Default output unchanged without it.\n"
                 "  --peer-reserve-mib N  VRAM the peer tier leaves free on its card (default 600)\n"
                 "  --peer-slots N       expert slots on the peer (default: what fits)\n"
                 "  --peer-adapt-swaps N  peer cache swaps per adaptation step (default: --adapt-swaps)\n"
                 "  --peer-prefill-rows N  prompt rows per layer the peer computes (default half of chunk x top-k;\n"
                 "                       0 = the prompt path stays on the primary)\n"
                 "  --expert-cache-per-layer  R4.2g: give each layer its OWN slots instead of letting the first\n"
                 "                       position take all of them.  The default policy fills in arrival order\n"
                 "                       from one shared counter, so 256 slots went to ~26 layers of position 0\n"
                 "                       and measured **2.97%**.  Per-layer, the same routing gives 21.4% at 8\n"
                 "                       slots/layer and 70.4% at 64.  On a native pack, N is still the budget of N\n"
                 "                       largest blobs; each layer's slots are that layer's own blob.\n"
                 "  --no-host-worker     R2.2: the A/B arm.  By default the HOST THREAD joins the drain, so the\n"
                 "                       pool is six threads on six cores instead of five plus an idle core;\n"
                 "                       this flag restores the five-worker form for comparison on `pool phases`.\n"
                 "  --pool-workers N     R2.2: CPU expert pool worker count.  Default 0 = every physical core\n"
                 "                       except the one the host loop spins on (with --pool-affinity auto or\n"
                 "                       p-cores on a hybrid CPU: P-cores minus 1).  A sweep is how the pool's\n"
                 "                       deviation from `cpu_s2` is attributed.\n"
                 "  --pool-tasks N       Batched CPU expert tasks per GU/Down phase (0..4096). Default 0 =\n"
                 "                       3 per participating thread; positive counts are capped by row count.\n"
                 "  --host-core WHERE    The host thread's core: first (the default: the first physical core, as always) or\n"
                 "                       last (the last physical core, the workers on the others).  Windows sends a GPU's\n"
                 "                       interrupts to one logical processor, usually the first, and every copy that lands\n"
                 "                       raises one: a spinning host there waits for them.  Moves threads only, never a\n"
                 "                       result.  Not on hybrid CPUs.  sibling: the first core's other hardware thread\n"
                 "                       (SMT), so the interrupts keep the first logical processor and the workers keep\n"
                 "                       every core; hybrid CPUs too, first without SMT (STRATA_HOST_CORE sets it too).\n"
                 "  --pool-cores LIST    Experimental, off by default: pin the CPU workers to exactly these logical\n"
                 "                       processors (0,2,4,6 or 2-14:2; the numbers Task Manager and lscpu show).  The\n"
                 "                       default is one worker per physical core, which the start-up line names.  Two\n"
                 "                       entries on one core, or the host's own, are kept with a warning; processors the\n"
                 "                       process may not use are left out.  The worker count is the list's length unless\n"
                 "                       --pool-workers says otherwise.  Moves threads only, never a result.\n"
                 "                       STRATA_POOL_CORES sets it too.\n"
                 "  --aux-cpus SET       Where the threads that are neither pool workers nor the host thread run (the\n"
                 "                       adaptive tier's job thread, the prefill helpers, the CUDA driver's threads, ...):\n"
                 "                       off (the default: wherever they were created), auto (the SMT siblings of the host's\n"
                 "                       core, then physical cores with no worker; never a CPU that shares a core with a\n"
                 "                       worker; nothing is done when none is spare) or a CPU list such as 24,26 (Linux; the\n"
                 "                       host's and the workers' CPUs are dropped from it).  Moves threads only, never a\n"
                 "                       result.  STRATA_AUX_CPUS sets it too; a request's strata_tune aux_cpus=0|1 beats it.\n"
                 "  --no-trim-stage-weights  a layer split: every card keeps the dense weights of all the layers,\n"
                 "                       as before.  By default each card keeps only those of the layers it runs\n"
                 "                       and the VRAM this frees goes to its expert cache.\n"
                 "  --pool-affinity MODE Worker CPU affinity: all (default: one worker per physical core, as\n"
                 "                       always), auto (hybrid CPUs: P-cores first, then their SMT siblings,\n"
                 "                       then E-cores) or p-cores (P-cores and their siblings only).  measure (opt-in,\n"
                 "                       hybrid CPUs, native packs): all and p-cores are timed on the pack's own experts\n"
                 "                       at start (about a second) and the faster one is taken\n"
                 "  --coupled-draft      enable coupled draft sampling for MTP drafter under sampling (STRATA_SPEC_COUPLED)\n"
                 "  --no-coupled-draft   disable coupled draft sampling (propose argmax drafts)\n"
                 "  --mmap-experts       R2.1: opt OUT of the resident expert arena, back to MapViewOfFile.\n"
                 "                       The A/B arm: the mmap's rate depends on the OS page cache holding\n"
                 "                       34 GB, and measured 71.97 vs 34.78 ms/token cold vs warm.\n"
                 "  --shared-expert-arena FILE  Linux: back the resident arena with one MAP_SHARED file.\n"
                 "                       Put this file on /dev/shm, not ordinary SSD storage.\n"
                 "                       A small header binds an existing backing file to the same pack.\n"
                 "  --resident-cpu-experts  with mmap and a static profile, keep the experts the GPU cache does not\n"
                 "                       hold resident in ordinary RAM (and the prompt path's lend region as far as\n"
                 "                       RAM allows); adaptive swaps exchange them, so none is read from the file again.\n"
                 "  --resident-experts   the low-RAM PC's resident mode (setup): --mmap-experts --resident-cpu-experts\n"
                 "                       with the copy page-locked when possible, 4 GiB headroom, plain mmap if it\n"
                 "                       does not fit.  Same answers as --mmap-experts for the same placement.\n"
                 "  --ram-keep-gib W     RAM to leave free for your own work, in GiB (default 0; STRATA_RAM_KEEP_GIB is the\n"
                 "                       same).  The expert arena is used only if W GiB stay available after it; otherwise\n"
                 "                       the hottest experts are kept in a RAM copy that leaves max(W, 8 GiB on Windows /\n"
                 "                       4 GiB elsewhere) free and the rest are read from the files.  0 = the arena whenever\n"
                 "                       it fits.  STRATA_RESIDENT_HEADROOM_GIB, when set, decides the headroom instead.\n"
                 "  --adapt-min-gain F  the adaptive tier swaps an expert in only when its decayed routing count beats\n"
                 "                       the one it replaces by more than F (default 1.5; higher = fewer, surer swaps)\n"
                 "  --adapt-async 0|1    --serve with the resident RAM mode or the arena (one GPU): the adaptive\n"
                 "                       tier's swaps advance between verify windows instead of a window waiting for a\n"
                 "                       whole round (the arena: copy-in only).  Not bit-exact run to run.  Without the flag,\n"
                 "                       the expert arena on one CUDA GPU (no --batch) starts blocking and tries it for a\n"
                 "                       while when the swaps hold the windows up, keeping it only if it is faster; 0 = the\n"
                 "                       blocking tier always (also STRATA_ADAPT_ASYNC=0); 1 = always on.\n", stderr);
}

LookupMask lookup_size_mask(const Options& o) {
    if (o.lookup_max_t <= 0) return {~0ull, ~0ull};
    const int s_mtp = o.mtp_max_t > 0 ? std::min(o.mtp_max_t, o.spec) : o.spec;
    LookupMask m;
    for (int t = 1; t <= s_mtp && t < 128; ++t) m.set(t);
    if (o.lookup_sizes.empty()) {
        for (int t : {s_mtp + 1, s_mtp + 2, o.spec})
            if (t <= o.spec && t < 128) m.set(t);
    } else {
        size_t at = 0;
        while (at < o.lookup_sizes.size()) {
            const int t = std::atoi(o.lookup_sizes.c_str() + at);
            if (t >= 2 && t <= o.spec && t < 128) m.set(t);
            const size_t c = o.lookup_sizes.find(',', at);
            if (c == std::string::npos) break;
            at = c + 1;
        }
    }
    return m;
}

std::string size_list(uint64_t m, int max_t, uint64_t m_hi) {
    std::string r;
    for (int t = 1; t <= max_t; ++t) {
        const bool on = t < 64 ? (((m >> t) & 1ull) != 0) : (((m_hi >> (t - 64)) & 1ull) != 0);
        if (on) r += (r.empty() ? "" : ",") + std::to_string(t);
    }
    return r;
}

int chain_tail(const strata::spec::SuffixDrafter& sfx, const int32_t* pending, int n_pending, std::vector<int32_t>& tail) {
    const std::vector<int32_t>& h = sfx.history();
    const int keep = std::max(0, std::min((int) h.size(), 64 - n_pending));
    tail.assign(h.end() - keep, h.end());
    tail.insert(tail.end(), pending, pending + n_pending);
    return (int) tail.size();
}

// --lookup-chain: the registered extra draft sources (strata/spec/draft_source.hpp) see the committed context too
void extra_sources_reset() {
    for (auto& src : strata::spec::extra_draft_sources()) src->reset();
}
void extra_sources_append(const int32_t* t, size_t n) {
    for (auto& src : strata::spec::extra_draft_sources()) src->append(t, n);
}

bool parse_i64_list(const char* s, std::vector<int64_t>& out, std::string& err) {
    out.clear();
    if (s == nullptr) { err = "token list was empty"; return false; }
    // Scan in place with identical comma/whitespace delimiters and [0, INT32_MAX] validation
    // as istringstream, without duplicating a multi-megabyte prompt line on the heap.
    const size_t slen = std::strlen(s);
    if (slen >= 64) out.reserve(slen / 5);
    const char* p = s;
    const char* const end = s + slen;
    auto is_delim = [](unsigned char c) {
        return c == ',' || c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
    };
    while (p < end) {
        while (p < end && is_delim((unsigned char) *p)) ++p;
        if (p >= end) break;
        const char* tok_start = p;
        while (p < end && !is_delim((unsigned char) *p)) ++p;
        int32_t id = 0;
        const auto parsed = std::from_chars(tok_start, p, id);
        if (parsed.ec != std::errc{} || parsed.ptr != p || id < 0) {
            err = "invalid token id: expected an integer in [0, 2147483647]";
            out.clear();
            return false;
        }
        out.push_back(id);
    }
    if (out.empty()) { err = "token list was empty"; return false; }
    return true;
}

void drive_pool(void* user, const float* x_f, const int32_t* ids, const float* weights, int64_t n_embd, int64_t k,
                float* out) {
    Drive* t = (Drive*) user;
    const Clock::time_point a = Clock::now();
    strata::core::expert_pool_dispatch(&t->d, x_f, ids, weights, n_embd, k, out);
    t->cpu_ms += std::chrono::duration<double, std::milli>(Clock::now() - a).count();
    ++t->calls;
    // THE ROUTING TRACE.  Written AFTER the dispatch so the layer index is still this layer's: `d.layers` is
    // advanced by the adapter as it consumes the blob, and reading it after the call is the same value the
    // dispatch used.  Record = int32 layer, int32 k, k int32 ids, k float weights.
    if (t->routing != nullptr) {
        // **`d.layers` HAS ALREADY BEEN ADVANCED BY THE TIME THIS RUNS, AND THE FIRST TRACE WAS OFF BY ONE
        // BECAUSE OF IT.**  The adapter walks the blob by incrementing `d.layers` as it consumes each layer's
        // experts, so after the dispatch it holds the NEXT layer's index.  `tools/make_profile.py` caught it
        // with a bounds check when the trace turned out to span 1..48 instead of 0..47.  The hit-rate CURVE was
        // unaffected - it is a per-layer split, and shifting every layer by one preserves both metrics - but
        // anything keyed on the layer index, which is exactly what a cache profile is, would have been wrong.
        const int32_t layer_idx = (int32_t) (t->d.layers - 1);
        if (layer_idx < 0 || layer_idx >= strata::core::kCompiledGeometry.n_layers) {
            std::fprintf(stderr, "strata generate: the routing trace saw layer %d, outside 0..47\n", layer_idx);
            return;
        }
        const int32_t rec[2] = {layer_idx, (int32_t) k};
        std::fwrite(rec, sizeof rec, 1, t->routing);
        std::fwrite(ids, sizeof(int32_t), (size_t) k, t->routing);
        std::fwrite(weights, sizeof(float), (size_t) k, t->routing);
    }
}

/// Plan v0.3 P6: the pool for a verify window.
void drive_pool_multi_impl(void* user, const float* x_f, const int32_t* ids, int64_t n_tok, int64_t k, float* out,
                           int64_t layer, strata::kernels::cpu::NativeArithmetic arithmetic) {
    Drive* t = (Drive*) user;
    t->d.layers = layer;
    const Clock::time_point a = Clock::now();
    strata::core::expert_pool_dispatch_multi(t->d, x_f, ids, n_tok, k, out, arithmetic);
    t->cpu_ms += std::chrono::duration<double, std::milli>(Clock::now() - a).count();
    ++t->calls;
    // STRATA_L3_PF: while the GPU runs the next layer's attention, the workers read the experts its router is likely to
    // pick from the RAM copy into their caches (a prediction moves no data the plan depends on)
    if (!t->l3_routers.empty() && !t->d.failed && t->d.host_res != nullptr && layer + 1 < (int64_t) t->l3_routers.size()) {
        const int64_t nl = layer + 1;
        strata::kernels::cpu::ExpertPool::L3Prefetch q;
        q.router = t->l3_routers[(size_t) nl].data();
        q.n_expert = (int) t->d.n_expert;
        q.n_embd = (int) (t->l3_routers[(size_t) nl].size() / (size_t) t->d.n_expert);
        q.nt = (int) n_tok;
        q.k = (int) k;
        q.top = t->l3_top;
        q.fmt = strata::kernels::cpu::expert_layout().fmt[(size_t) nl];
        strata::core::FileExpertSource* fsrc = t->l3_src;
        const strata::core::ArenaExpertSource* asrc = t->l3_arena;
        if (fsrc != nullptr) q.blob = [fsrc, nl](int e) { return fsrc->resident_blob(nl, e); };
        else q.blob = [asrc, nl](int e) { return asrc->blob_at(nl, e); };
        t->d.pool->prefetch_next(q, x_f, t->d.host_res + (size_t) nl * (size_t) t->d.n_expert);
    }
    // the routing trace for the serve path: the same record format drive_pool writes (layer, k, ids, weights),
    // one record per token.  The multi dispatch fuses the router weights into the kernel and does not surface
    // them, so records carry unit weights: tools/make_profile.py ranks pairs by routed frequency, which is the
    // signal that matters; a one-shot --dump-routing run records true weights if a weighted ranking is wanted.
    if (t->routing != nullptr && layer >= 0 && layer < strata::core::kCompiledGeometry.n_layers) {
        for (int64_t tok = 0; tok < n_tok; ++tok) {
            const int32_t rec[2] = {(int32_t) layer, (int32_t) k};
            std::fwrite(rec, sizeof rec, 1, t->routing);
            std::fwrite(ids + tok * k, sizeof(int32_t), (size_t) k, t->routing);
            static const float one[64] = {};   // k <= 64 in a verify window; zeros read as unit weights
            std::fwrite(one, sizeof(float), (size_t) k, t->routing);
        }
    }
}

/// The verify window's pool as every decode has always run it (Default arithmetic), and the same with the window-invariant native
/// arithmetic that a probabilistic (STRATA_SPEC_PROB) decode uses, so a row's target distribution does not depend on the window.
void drive_pool_multi(void* u, const float* x, const int32_t* ids, int64_t n, int64_t k, float* out, int64_t l) {
    drive_pool_multi_impl(u, x, ids, n, k, out, l, strata::kernels::cpu::NativeArithmetic::Default);
}
void drive_pool_multi_invariant(void* u, const float* x, const int32_t* ids, int64_t n, int64_t k, float* out, int64_t l) {
    drive_pool_multi_impl(u, x, ids, n, k, out, l, strata::kernels::cpu::NativeArithmetic::WindowInvariant);
}
void drive_pool_split_impl(void* user, const float* x_f, const int32_t* ids, int64_t n_tok, int64_t k, float* out,
                           int64_t layer, strata::kernels::cpu::NativeArithmetic arithmetic) {
    SplitDrive* s = (SplitDrive*) user;
    int st = 0;
    while (st + 1 < s->n && layer >= s->end[st]) ++st;
    Drive& d = *s->base;
    d.d.plan = s->plan[st];
    d.d.cache_base = s->cache_base[st];
    d.d.cache_slot_off = s->cache_slot_off[st];
    d.d.pcie_num = s->pcie_num[st];
    drive_pool_multi_impl(s->base, x_f, ids, n_tok, k, out, layer, arithmetic);
}
void drive_pool_split(void* u, const float* x, const int32_t* ids, int64_t n, int64_t k, float* out, int64_t l) {
    drive_pool_split_impl(u, x, ids, n, k, out, l, strata::kernels::cpu::NativeArithmetic::Default);
}
void drive_pool_split_invariant(void* u, const float* x, const int32_t* ids, int64_t n, int64_t k, float* out, int64_t l) {
    drive_pool_split_impl(u, x, ids, n, k, out, l, strata::kernels::cpu::NativeArithmetic::WindowInvariant);
}

// what a refusal on the RAM guard says it had: "900 MiB available, source cgroup" (the smallest of MemAvailable, the
// cgroup limits above the engine and --memory-limit-mib; see strata/core/conversation_memory.hpp)
std::string ram_note(const std::optional<strata::core::HostMemoryReading>& mem) {
    if (!mem) return "RAM telemetry unavailable";
    return std::to_string(mem->available >> 20) + " MiB available, source " + strata::core::memory_source_name(mem->source);
}
MemSample mem_sample() {
    MemSample m;
    if (std::FILE* f = std::fopen("/proc/self/stat", "r")) {
        char buf[4096];
        const size_t n = std::fread(buf, 1, sizeof buf - 1, f);
        buf[n] = 0;
        std::fclose(f);
        const char* s = std::strrchr(buf, ')');   // fields after the command name: 3 state ... 12 majflt
        for (int field = 2; s && field < 12; ++field) s = std::strchr(s + 1, ' ');
        if (s) m.faults = std::strtoull(s + 1, nullptr, 10);
    }
    auto kb = [](const char* path, const char* key) -> unsigned long long {
        unsigned long long v = 0;
        if (std::FILE* f = std::fopen(path, "r")) {
            char line[256];
            const size_t kl = std::strlen(key);
            while (std::fgets(line, sizeof line, f))
                if (std::strncmp(line, key, kl) == 0) { v = std::strtoull(line + kl, nullptr, 10); break; }
            std::fclose(f);
        }
        return v;
    };
    m.rss_mib = kb("/proc/self/status", "VmRSS:") >> 10;
    m.commit_mib = kb("/proc/self/status", "VmSwap:") >> 10;
    m.avail_mib = kb("/proc/meminfo", "MemAvailable:") >> 10;
    return m;
}

// the stage the watchdog names: "<where> <detail>", and the prompt chunk a batched read is in (#251)
// #1407: the file tier's activity as the OS counts it (Linux: major page faults and bytes read from storage). The #29
// watchdog treats a growing count as "the step is slow, not stuck": a prompt layer whose experts are re-read from the
// pack (low RAM, mmap experts) can take minutes while the heartbeat stands still. Zero where unavailable.
uint64_t file_tier_activity() {
    uint64_t total = 0;
    if (FILE* f = std::fopen("/proc/self/stat", "r")) {
        char buf[1024] = {};
        const size_t n = std::fread(buf, 1, sizeof(buf) - 1, f);
        std::fclose(f);
        const char* p = std::strrchr(buf, ')');
        if (p != nullptr && n > 0) {
            // after "(comm)": state ppid pgrp session tty tpgid flags minflt cminflt majflt
            unsigned long long majflt = 0;
            if (std::sscanf(p + 2, "%*c %*d %*d %*d %*d %*d %*u %*u %*u %llu", &majflt) == 1) total += majflt;
        }
    }
    if (FILE* f = std::fopen("/proc/self/io", "r")) {
        char line[256];
        while (std::fgets(line, sizeof(line), f) != nullptr) {
            unsigned long long v = 0;
            if (std::sscanf(line, "read_bytes: %llu", &v) == 1) total += v >> 20;   // MiB
        }
        std::fclose(f);
    }
    return total;
}

std::string stage_text() {
    const strata::core::Progress& p = strata::core::progress();
    std::string s = std::string(p.where.load()) + " " + std::to_string((long long) p.detail.load());
    if (const int64_t c = p.chunk.load(); c >= 0) s += " of the prompt chunk from token " + std::to_string((long long) c);
    return s;
}

// #605: whether `path` is on a rotational disk (1), not (0) or unknown (-1), from sysfs; `dev` is the disk's name
int on_rotational_disk(const std::string& path, std::string& dev) {
    struct stat st{};
    if (::stat(path.c_str(), &st) != 0) return -1;
    char sys[64];
    std::snprintf(sys, sizeof sys, "/sys/dev/block/%u:%u", (unsigned) major(st.st_dev), (unsigned) minor(st.st_dev));
    std::error_code ec;
    std::filesystem::path p = std::filesystem::canonical(sys, ec);
    for (int up = 0; !ec && up < 2; ++up, p = p.parent_path()) {   // a partition has its disk's queue
        std::ifstream q(p / "queue" / "rotational");
        int r = -1;
        if (q >> r) {
            dev = p.filename().string();
            return r;
        }
    }
    return -1;
}

// #605: the engine's threads in uninterruptible sleep (state D - almost always waiting for the disk), and where
// (wchan): 16 threads in blk_io_schedule is a disk that cannot keep up, not a deadlock in the engine
void disk_wait_threads(std::FILE* f) {
    std::map<std::string, int> where;
    int waiting = 0, threads = 0;
    std::error_code ec;
    for (const auto& e : std::filesystem::directory_iterator("/proc/self/task", ec)) {
        ++threads;
        std::ifstream st(e.path() / "stat");
        std::string line;
        std::getline(st, line);
        const size_t rp = line.rfind(')');
        if (rp == std::string::npos || rp + 2 >= line.size() || line[rp + 2] != 'D') continue;
        ++waiting;
        std::ifstream w(e.path() / "wchan");
        std::string wc;
        std::getline(w, wc);
        ++where[wc.empty() || wc == "0" ? "?" : wc];
    }
    if (threads == 0) return;
    std::string list;
    for (const auto& [name, n] : where) list += (list.empty() ? " (" : ", ") + name + " x" + std::to_string(n);
    if (!list.empty()) list += ")";
    std::fprintf(f, "  threads waiting on the disk (state D): %d of %d%s%s\n", waiting, threads, list.c_str(),
                 waiting > 0 ? " - the engine is waiting for the drive: a rotational or failing disk with --ple-io "
                               "direct (#605: --ple-io ram), or a drive too slow for the reads asked of it" : "");
}

// #2824: what the drive under `path` reads at, GB/s, for the prompt planner (it prices the file set a chunk re-reads).  Linux:
// rotational disk 0.15, NVMe 2.5, other 0.45 (SATA); elsewhere 1.5.  STRATA_SSD_GBPS overrides.  `why` says where it came from.
double drive_read_gbps(const std::string& path, std::string& why) {
    if (const char* e = ::strata::program::RuntimeConfig::value("STRATA_SSD_GBPS"); e != nullptr && std::atof(e) > 0.0) {
        why = "STRATA_SSD_GBPS";
        return std::atof(e);
    }
    std::string dev;
    const int rot = on_rotational_disk(path, dev);
    if (rot == 1) { why = dev + " is a rotational disk"; return 0.15; }
    if (rot == 0 && dev.rfind("nvme", 0) == 0) { why = dev + " is NVMe"; return 2.5; }
    if (rot == 0) { why = dev + " is a SATA-class SSD (assumed)"; return 0.45; }
    why = "assumed";
    return 1.5;
}
void pl_diag_print(std::FILE* f) {
    PlDiag& d = g_pl_diag;
    auto bits = [](int b, char* o) {
        std::snprintf(o, 16, "%c%c%c%c%c%c", b & 1 ? 'R' : '-', b & 2 ? 'L' : '-', b & 4 ? 'F' : '-', b & 8 ? 'C' : '-',
                      b & 16 ? 'S' : '-', b & 32 ? 'V' : '-');
        return (const char*) o;
    };
    char ba[16], bb[16], bd[16];
    std::fprintf(f, "  pipelined loop: %lld iterations; A seq %d [%s] B [%s] D [%s] (Ready Launched Finished Committed "
                    "S1-launched S1-done); chain kind %d live %d; doomed %d ending %d\n", d.iters.load(), d.a_seq.load(),
                 bits(d.a_bits.load(), ba), bits(d.b_bits.load(), bb), bits(d.d_bits.load(), bd), d.chain_kind.load(),
                 d.chain_live.load(), d.doomed.load(), d.ending.load());
    const char* names[2][2] = {{"stage 0 even", "stage 0 odd"}, {"stage 1 even", "stage 1 odd"}};
    for (int st = 0; st < 2; ++st)
        for (int par = 0; par < 2; ++par)
            if (d.v[st][par] != nullptr) d.v[st][par]->diag_pipelined(f, names[st][par]);
}

// #1341 #964: CUDA_LAUNCH_BLOCKING=1 in the environment.  A verify window's graph waits on the GPU for flags the host
// raises once cudaGraphLaunch has returned, and a blocking launch returns only when the graph has finished, so the
// first window never ends (the batched prompt path has no such wait and runs).  HIP's own switches are not checked.
bool launch_blocking() {
    return false;
}
int64_t gpu_pause_now() {
    return strata::core::gpu_pause_ms_self();
}


void stall_report(std::FILE* f, uint64_t layers_during) {
    strata::core::Progress& p = strata::core::progress();
    std::fprintf(f, "strata serve: stall report (engine %s): stage \"%s\" for %lld s; %llu layers served since the "
                    "last finished step (0 = stopped, more = slow)\n", STRATA_VERSION, stage_text().c_str(),
                 (long long) ((strata::core::progress_now_ms() - p.since_ms.load()) / 1000),
                 (unsigned long long) layers_during);
    if (const int64_t vf = g_req_vram_free_mib.load(); vf >= 0) {
        std::fprintf(f, "  VRAM free when this request began: %lld MiB%s\n", (long long) vf,
                     vf >= kVramSafeMib ? "" : " - LOW: a card this full can page GPU memory to system RAM (decode "
                     "falls to a few tok/s, then a window never finishes, #2065); a larger --vram-reserve-mib, a "
                     "smaller --max-context, or 'Prefer No Sysmem Fallback' for the engine in the NVIDIA control panel "
                     "(docs/DETAILS.md) leaves room");
    }
    int64_t pause_before = -1;   // the GPU pause counter at the first pass, for the change over the 2 s
    for (int pass = 0; pass < 2; ++pass) {
        if (pass == 1) {
            std::this_thread::sleep_for(std::chrono::seconds(2));
            std::fprintf(f, "  2 s later:\n");
        }
        // #5718 follow-up: the streams a host may be blocked on (the prompt path's), asked without blocking - before the
        // release below, so "finished" here means the GPU was done and the waiting host was not woken
        strata::core::stream_watch().report(f, [](void* s, int dev, std::string& why) {
            const strata::core::OnDevice on(dev);
            const strata::rt::Error e = strata::rt::stream_query((strata::rt::Stream) s);
            if (e == strata::rt::Ok) return strata::core::StreamState::finished;
            if (e == strata::rt::ErrorNotReady) return strata::core::StreamState::working;
            why = strata::rt::error_string(e);
            (void) strata::rt::last_error();
            return strata::core::StreamState::failed;
        });
        if (auto fn = strata::core::diag_pool_fn().load()) fn(f);
        if (auto fn = strata::core::diag_verify_fn().load()) fn(f);
        if (auto fn = strata::core::diag_pipeline_fn().load()) fn(f);
        disk_wait_threads(f);
        const MemSample m = mem_sample();
        std::fprintf(f, "  memory: %llu MiB resident, %llu MiB %s, %llu MiB RAM available; %llu %s\n", m.rss_mib,
                     m.commit_mib,
                     "in swap", m.avail_mib, m.faults, "major page faults so far"
        );
        // AMD on Linux: how long the driver kept the GPU work paused (no line where the counter cannot be read)
        const int64_t pause_now = gpu_pause_now();
        const std::string pause_line = strata::core::gpu_pause_stall_line(pause_now, g_req_gpu_pause_ms.load(),
                                                                           pass == 1 ? pause_before : -1);
        if (!pause_line.empty()) std::fprintf(f, "%s\n", pause_line.c_str());
        pause_before = pause_now;
        std::fflush(f);
    }
}

/// One more launch with the prompt path's buffers in place: a 64 MiB allocation, a stream, a fill and a wait.  On an integrated GPU whose pool is full the driver cannot
/// build the command buffer ("PAL failed to submit CMD") and every later launch fails with "unspecified launch failure"; this finds it before the prompt is read.
bool uma_launch_probe(std::string& why) {
    (void) strata::rt::last_error();
    void* p = nullptr;
    if (strata::rt::malloc(&p, 64ull << 20) != strata::rt::Ok) { why = "a 64 MiB allocation failed"; (void) strata::rt::last_error(); return false; }
    strata::rt::Stream st = nullptr;
    bool ok = strata::rt::stream_create(&st, strata::rt::StreamNonBlocking) == strata::rt::Ok;
    if (!ok) why = "a stream could not be created";
    if (ok) ok = strata::rt::memset_async(p, 0, 64ull << 20, st) == strata::rt::Ok && strata::rt::stream_sync(st) == strata::rt::Ok && strata::rt::last_error() == strata::rt::Ok;
    if (!ok && why.empty()) why = "a launch failed";
    if (st != nullptr) strata::rt::stream_destroy(st);
    strata::rt::free(p);
    if (!ok) (void) strata::rt::last_error();
    return ok;
}

/// Integrated GPU (Strix Halo), the prompt path's own buffers, a chunk above the 16384 default that the person or the environment named: the unified pool reads 0 MiB free
/// on a start that works, so how much room is left cannot be read, and 32768 on a UD-Q4_K_XL cache that fills the pool takes the last of it (the driver then cannot create a
/// stream, and the context is unusable from then on: HIP 719 at the first launch, after the prompt was read).  So once the buffers are in place one stream, fill and wait are
/// tried; if they fail the engine says so in one line and ends, before any prompt is read, instead of dying after the prefill.  It cannot step down in the same process (the
/// failed context aborts on the first call that touches it).  Never for the 16384 default, a chunk that borrows cache slots, or a discrete GPU.  STRATA_PF_OWN_PROBE_OFF=1 skips it.
void uma_refuse_chunk_if_full(int64_t chunk, bool borrows, double cache_gib) {
    if (borrows || chunk <= 16384 || spill_discrete_gpu() || ::strata::program::RuntimeConfig::value("STRATA_PF_OWN_PROBE_OFF") != nullptr) return;
    std::string why;
    if (uma_launch_probe(why)) {
        if (::strata::program::RuntimeConfig::value("STRATA_TRACE") != nullptr) std::fprintf(stderr, "strata trace: the launch probe passed with a %lld-token chunk\n", (long long) chunk);
        return;
    }
    const int64_t next = strata::core::gfx12_chunk_step_down(chunk);
    std::fprintf(stderr, "strata generate: a %lld-token prompt chunk does not fit beside the %.1f GiB expert cache on this GPU (%s): use --prefill auto:%lld, or a smaller --expert-cache\n",
                 (long long) chunk, cache_gib, why.c_str(), (long long) next);
    std::fflush(stderr);
    std::_Exit(2);
}

/// STRATA_TRACE=1: the VRAM left at a step of the startup (finds what fills the card after the cache is sized)
void mem_mark(const char* where) {
    static const char* const env = ::strata::program::RuntimeConfig::value("STRATA_TRACE");
    if (env == nullptr) return;
    size_t free_b = 0, total_b = 0;
    strata::rt::memory_info(&free_b, &total_b);
    std::fprintf(stderr, "strata trace: %lld MiB free after %s\n", (long long) (free_b >> 20), where);
    // STRATA_TRACE=2: also wait for the device here and name the first step after which it reports an error.  A
    // "sticky" failure (#2013: unspecified launch failure surfacing in a later, unrelated call) is then pinned to
    // the step that ran the faulting work.  Only a diagnostic: it adds a synchronisation per mark.
    if (env[0] == '2') {
        const strata::rt::Error sync_e = strata::rt::device_sync();
        const strata::rt::Error last_e = strata::rt::last_error();
        std::fprintf(stderr, "strata trace: device %s after %s (sync: %s, last error: %s)\n",
                     sync_e == strata::rt::Ok && last_e == strata::rt::Ok ? "ok" : "ERROR", where, strata::rt::error_string(sync_e),
                     strata::rt::error_string(last_e));
    }
}

/// #463's A/B: STRATA_ADAPT_NOWAIT=1 lets a verify window start before the adaptive tier's copies have landed (0.1.37)
bool adapt_nowait() {
    static const bool v = [] { const char* e = ::strata::program::RuntimeConfig::value("STRATA_ADAPT_NOWAIT"); return e && e[0] == '1'; }();
    return v;
}

/// #463 without the stall: a verify window takes the adaptive tier's previous swaps only once they are this many windows
/// old, and then waits for their copies (which have landed by then).  The window that first computes a swapped-in expert on
/// the GPU depends only on the window count, as with #463's wait, so the answers are as reproducible.  Default 1 = #463 and
/// 0.1.39 (the very next window waits for the copies: ~4.6 ms per window on an RTX 2060 SUPER over PCIe 3.0 x8); lag 2 is
/// opt-in (STRATA_ADAPT_LAG=2).  The batch paths, --pipeline-windows and the peer tier are not lagged.  (#764)
int adapt_lag() {
    static const int v = [] { const char* e = ::strata::program::RuntimeConfig::value("STRATA_ADAPT_LAG"); return e ? std::max(1, std::atoi(e)) : 1; }();
    return v;
}
bool adapt_overlap() {
    static const bool v = [] {
        const char* e = ::strata::program::RuntimeConfig::value("STRATA_ADAPT_OVERLAP");
        // Opt-in on every backend (#2010).  Windows CUDA since 0.1.43: an RTX 5070 decoded Q2_0 2.6% slower with it
        // (story decode, -2.1% code), IQ3_XXS no faster.  Linux CUDA was on by default from 0.1.43 (same tokens, +5.5..8.3%
        // decode on an A4000, +4.4% on a P100) until an RTX 5090 Laptop (WSL2, Core Ultra 9 275HX, native IQ3_XXS pack,
        // --expert-cache-per-layer) decoded 21% slower with it: 84.6 vs 106.6 tok/s medians of 5 generations of 256
        // tokens from one build, the slowest of the fast run above the fastest of the slow one.
        const bool asked = e && e[0] == '1';
        // Windows with an AMD card: refused unless STRATA_WIN_HIP_RISKY=1 (a gfx1030 card ended its first request with a GPU fault and a display-driver
        // timeout; only checked on CUDA).  include/strata/core/win_hip_risky.hpp
        const auto verdict = strata::core::win_hip_risky_decide(asked, kWinHip, kHipBuild, ::strata::program::RuntimeConfig::value("STRATA_WIN_HIP_RISKY"));
        if (verdict == strata::core::WinHipRisky::Refuse) {
            std::fprintf(stderr, "%s\n", strata::core::win_hip_refused_line("STRATA_ADAPT_OVERLAP=1").c_str());
            return false;
        }
        if (verdict == strata::core::WinHipRisky::AllowWithWarning) std::fprintf(stderr, "%s\n", strata::core::win_hip_warning_line("STRATA_ADAPT_OVERLAP=1").c_str());
        return asked;
    }();
    return v;
}

/// --draft-costs: what a learned draft cost table is valid for.  The engine version and backend, every visible card (name, compute
/// capability, memory), the driver and runtime versions, the adaptive tier's timing switches and the cost-aware window, and the
/// engine's own command line (a file argument by its name and size, so a moved install keeps its table and another model file does
/// not), without the table's own flags.  Any change re-learns the table once; nothing in it changes from start to start.
std::string draft_costs_key(int argc, char** argv, const std::string& extra, bool spec_cost) {
    std::string k = "engine " STRATA_VERSION;
    k += "|cuda";
    int n = 0;
    if (strata::rt::get_device_count(&n) != strata::rt::Ok) { n = 0; (void) strata::rt::last_error(); }
    k += "|cards " + std::to_string(n);
    for (int d = 0; d < n; ++d) {
        strata::rt::DeviceProps prop{};
        if (strata::rt::get_device_properties(&prop, d) != strata::rt::Ok) { (void) strata::rt::last_error(); continue; }
        k += std::string("|") + prop.name + " cc " + std::to_string(prop.major) + "." + std::to_string(prop.minor) + " " +
             std::to_string((unsigned long long) (prop.totalGlobalMem >> 20)) + " MiB";
    }
    k += std::string("|nowait ") + (adapt_nowait() ? "1" : "0") + " lag " + std::to_string(adapt_lag()) + " spec_cost " + (spec_cost ? "1" : "0");
    k += "|args";
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--draft-costs" || a == "--draft-costs-key") { ++i; continue; }
        std::error_code ec;
        const std::filesystem::path p(std::u8string(a.begin(), a.end()));
        const size_t cut = a.find_last_of("/\\");
        std::string base = cut == std::string::npos ? a : a.substr(cut + 1);
        if (base.empty() && cut != std::string::npos) base = a;   // a path ending in a separator: keep it whole
        if (a.size() > 1 && a[0] != '-' && std::filesystem::is_regular_file(p, ec)) {
            const auto sz = std::filesystem::file_size(p, ec);
            k += " " + base + ":" + std::to_string(ec ? 0ull : (unsigned long long) sz);
        } else if (a.size() > 1 && a[0] != '-' && std::filesystem::is_directory(p, ec)) {
            k += " " + base + "/";
        } else {
            k += " " + a;
        }
    }
    if (!extra.empty()) k += "|server " + extra;
    return k;
}

/// STRATA_ADAPT_FETCH (opt-in; 2 is the default of a compute capability 12.x card with 16 GiB or less, see nv_defaults.hpp): 1 = the PCIe share also admits into the VRAM tier (ExpertDispatch::fetch_admit), beside
/// the tier's own copies from RAM; 2 = instead of them (the tier's counts still decay).  STRATA_ADAPT_FETCH_MIN and
/// STRATA_ADAPT_FETCH_MARGIN: the admission's thresholds (default 1 and 0.5).
int adapt_fetch() {
    static const int v = [] { const char* e = ::strata::program::RuntimeConfig::value("STRATA_ADAPT_FETCH"); return e ? std::max(0, std::min(2, std::atoi(e))) : 0; }();
    return v;
}

/// STRATA_ADAPT_FETCH_DMA (opt-in, default 0): allow DMA copy engine (pcie_mode=0) to write admitted experts directly
/// into VRAM cache slots via dst2; when unset/0, --pcie-mode auto and --pcie-mode dma keep upstream behavior.
bool adapt_fetch_dma() {
    static const bool v = [] { const char* e = std::getenv("STRATA_ADAPT_FETCH_DMA"); return e != nullptr && std::atoi(e) != 0; }();
    return v;
}

/// ExpertDispatch::evict_sync where the tier does not wait for its copies; STRATA_ADAPT_EVICT_SYNC=0 turns it off.
bool adapt_evict_sync() {
    static const bool v = [] { const char* e = ::strata::program::RuntimeConfig::value("STRATA_ADAPT_EVICT_SYNC"); return e == nullptr || std::atoi(e) != 0; }();
    return v;
}

/// STRATA_ADAPT_CHECKRES=1: before a verify window, the device's residency table read back into `back` and
/// compared with the host's (the pool's plan); the mismatched entries, the first ones reported.
int64_t res_check(const int32_t* d_res, const std::vector<int32_t>& host_res, std::vector<int32_t>& back,
                  int64_t n_expert, int64_t window) {
    if (strata::rt::memcpy(back.data(), d_res, host_res.size() * sizeof(int32_t), strata::rt::CopyDeviceToHost) != strata::rt::Ok) {
        std::fprintf(stderr, "strata: res check: the read-back failed: %s\n", strata::rt::error_string(strata::rt::last_error()));
        return 0;
    }
    static int printed = 0;
    int64_t bad = 0;
    for (size_t i = 0; i < host_res.size(); ++i)
        if (back[i] != host_res[i]) {
            ++bad;
            if (printed < 20) {
                ++printed;
                std::fprintf(stderr, "strata: res check: window %lld layer %lld expert %lld: host %d, device %d\n",
                             (long long) window, (long long) (i / (size_t) n_expert), (long long) (i % (size_t) n_expert),
                             (int) host_res[i], (int) back[i]);
            }
        }
    return bad;
}

/// #3797: when the engine cannot start for lack of GPU memory, the cards' free and total memory and the largest other
/// programs that hold some, as a warning added to the message that says it (program/gpu_report.hpp). Best effort: a
/// card that cannot be asked, or a driver that does not list its programs, is left out or said so; it never changes the
/// failure and never throws. `devices`: the CUDA ordinals to report (duplicates are skipped).
void print_startup_gpu_report(const std::vector<int>& devices) {
    namespace gr = strata::program::gpu_report;
    std::vector<gr::Card> cards;
    int count = 0, prev = 0;
    if (strata::rt::get_device_count(&count) != strata::rt::Ok) { (void) strata::rt::last_error(); return; }
    if (strata::rt::get_device(&prev) != strata::rt::Ok) { (void) strata::rt::last_error(); prev = 0; }
    std::vector<int> seen;
    for (const int d : devices) {
        if (d < 0 || d >= count || std::find(seen.begin(), seen.end(), d) != seen.end()) continue;
        seen.push_back(d);
        if (strata::rt::set_device(d) != strata::rt::Ok) { (void) strata::rt::last_error(); continue; }   // no context fits there either
        size_t free_b = 0, total_b = 0;
        if (strata::rt::memory_info(&free_b, &total_b) != strata::rt::Ok) { (void) strata::rt::last_error(); continue; }
        gr::Card c;
        c.index = d;
        c.free_mib = (uint64_t) (free_b >> 20);
        c.total_mib = (uint64_t) (total_b >> 20);
        strata::rt::DeviceProps prop{};
        if (strata::rt::get_device_properties(&prop, d) == strata::rt::Ok) c.name = prop.name;
        else (void) strata::rt::last_error();
        cards.push_back(std::move(c));
    }
    if (prev >= 0 && prev < count) (void) strata::rt::set_device(prev);
    (void) strata::rt::last_error();
    if (cards.empty()) return;
    const uint32_t self = (uint32_t) getpid();
    std::fprintf(stderr, "strata generate: GPU memory right now (best effort):\n%s\n",
                 gr::format_gpu_memory_report(cards, self).c_str());
}

/// The pre-launch hook's patch: the changed entries of the host's residency table (`idx`) as (index, entry) pairs into
/// the mapped `pairs` (room for `cap`); their count, or -1 when they do not fit (then the whole table goes up).
int64_t res_patch_pairs(const std::vector<int32_t>& idx, const std::vector<int32_t>& host_res, int32_t* pairs, size_t cap) {
    if (pairs == nullptr || idx.size() > cap) return -1;
    for (size_t k = 0; k < idx.size(); ++k) {
        pairs[2 * k] = idx[k];
        pairs[2 * k + 1] = host_res[(size_t) idx[k]];
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    return (int64_t) idx.size();
}

/// Mapped host memory for res_patch_pairs (portable: every card of a layer split reads it), or null.  The kernels read
/// it at the host's address: each of `devs` (-1: the current device) must map it there, else the whole table goes up.
int32_t* res_pairs_alloc(size_t cap, const std::vector<int>& devs) {
    void* p = nullptr;
    if (strata::rt::host_alloc(&p, cap * 2 * sizeof(int32_t), strata::rt::HostAllocMapped | strata::rt::HostAllocPortable) != strata::rt::Ok) {
        (void) strata::rt::last_error();
        return nullptr;
    }
    for (int dev : devs) {
        const strata::core::OnDevice on(dev);
        void* d = nullptr;
        if (strata::rt::host_get_device_pointer(&d, p, 0) != strata::rt::Ok || d != p) {
            (void) strata::rt::last_error();
            strata::rt::free_host(p);
            return nullptr;
        }
    }
    return (int32_t*) p;
}

uint64_t fnv1a(const void* data, size_t n, uint64_t h) {
    const uint8_t* p = (const uint8_t*) data;
    for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ull; }
    return h;
}

ConvStateSizes conv_state_sizes(const strata::core::ModelGeometry& g, const strata::core::SessionState& ss) {
    ConvStateSizes z;
    std::string error;
    // a split stage's session owns only its layer range's state (see SessionState's carve note); the geometry
    // and the carve have already passed engine validation
    strata::core::conversation_session_sizes(g, ss, z, error);
    return z;
}

/// Copies the running state out (this session's carve only).  The caller has synchronized the device.
bool checkpoint_save(ConvCheckpoint& c, const strata::core::SessionState& ss, const strata::core::ModelGeometry& g) {
    std::string error;
    if (strata::core::conversation_checkpoint_save(c, ss, g, error)) return true;
    std::fprintf(stderr, "strata serve: checkpoint save: %s\n", error.c_str());   // the caller's ERR has no reason
    return false;
}

/// #3350: a conversation checkpoint is an optimization, like parking.  After a failed save: true when the failure was
/// only the copy's memory (a host or driver allocation, which does not stick), so the caller goes on without that
/// checkpoint; false when the GPU itself is unwell (a sticky error comes back from the synchronize), which still ends
/// the request as before.
bool checkpoint_failure_is_survivable() {
    (void) strata::rt::last_error();   // clears a failed allocation; a sticky error is not cleared and is returned again below
    return strata::rt::device_sync() == strata::rt::Ok;
}

/// Puts a checkpoint's running state back; the positional cells below it are the caller's to guarantee.
bool checkpoint_restore(const ConvCheckpoint& c, strata::core::SessionState& ss, const strata::core::ModelGeometry& g) {
    std::string error;
    if (strata::core::conversation_checkpoint_restore(c, ss, g, error)) return true;
    std::fprintf(stderr, "strata serve: checkpoint restore: %s\n", error.c_str());
    return false;
}

// --control-vector-scaled: llama.cpp's `common_control_vector_load` (every file's `direction.<l>` times its scale,
// summed; layer 0 has none) and `llama_adapter_cvec::apply` with the projection-mode patch (project: the unit
// direction and its norm as the scale), into the tables `cvec_upload` takes.  `summary` is what INFO reports;
// `digest` identifies the uploaded tables, mode and range exactly (a session file is bound to it).
bool load_control_vectors(const Options& o, const strata::core::ModelGeometry& g, std::string& summary,
                          uint64_t& digest, std::string& err) {
    const int64_t L = g.n_layers, N = g.n_embd;
    std::vector<float> data((size_t) (L * N), 0.0f);
    std::vector<bool> have((size_t) L, false);
    for (const auto& [path, scale] : o.cvec_files) {
        try {
            strata::GgufFile f(path);
            const strata::MetaValue* arch = f.get("general.architecture");
            if (arch == nullptr || arch->s != "controlvector") {
                err = path + ": not a control vector GGUF (general.architecture is not 'controlvector')";
                return false;
            }
            const strata::MetaValue* hint = f.get("controlvector.model_hint");
            if (hint != nullptr && hint->s != "qwen4exp")
                std::fprintf(stderr, "strata generate: %s was made for '%s', not qwen4exp\n", path.c_str(), hint->s.c_str());
            int found = 0;
            for (const strata::TensorInfo& t : f.tensors()) {
                if (t.name.rfind("direction.", 0) != 0) continue;
                const long l = std::strtol(t.name.c_str() + 10, nullptr, 10);
                if (l < 1 || l >= L) continue;   // layer 0 has no vector; past the model is ignored, as in llama.cpp
                if (t.type != 0 || t.elements() != (uint64_t) N) {
                    err = path + ": " + t.name + " must be " + std::to_string((long long) N) + " f32";
                    return false;
                }
                // #6493: validate tensor offset and payload bytes against mapped file bounds before reading.
                const uint64_t need = (uint64_t) N * sizeof(float);
                const uint64_t payload = f.file_size() >= f.data_start() ? f.file_size() - f.data_start() : 0;
                if (t.offset > payload || need > payload - t.offset) {
                    err = path + ": " + t.name + " is truncated";
                    return false;
                }
                const float* src = reinterpret_cast<const float*>(f.tensor_data(t));
                for (int64_t j = 0; j < N; ++j) data[(size_t) (l * N + j)] += scale * src[j];
                have[(size_t) l] = true;
                ++found;
            }
            if (found == 0) { err = path + ": no direction.<layer> tensors"; return false; }
        } catch (const std::exception& e) {
            err = e.what();
            return false;
        }
    }
    const int first = o.cvec_first <= 0 ? 1 : o.cvec_first;
    const int last = (o.cvec_last <= 0 || o.cvec_last >= L) ? (int) L - 1 : o.cvec_last;
    const int single = o.cvec_mode == 0 ? o.cvec_single : -1;
    if (single >= 0 && (single >= L || !have[(size_t) single])) {
        err = "--cvec-dir single:" + std::to_string(single) + ": the vector has no direction for that layer";
        return false;
    }
    std::vector<float> dir((size_t) (L * N), 0.0f), s((size_t) L, 0.0f);
    int steered = 0;
    for (int64_t l = first; l <= last; ++l) {
        const int64_t src = single >= 0 ? single : l;
        if (!have[(size_t) src]) continue;
        const float* d = data.data() + (size_t) (src * N);
        if (o.cvec_mode == 0) {
            double nrm = 0.0;
            for (int64_t j = 0; j < N; ++j) nrm += (double) d[j] * d[j];
            nrm = std::sqrt(nrm);
            if (nrm <= 0.0) continue;
            s[(size_t) l] = (float) nrm;
            for (int64_t j = 0; j < N; ++j) dir[(size_t) (l * N + j)] = (float) (d[j] / nrm);
        } else {
            s[(size_t) l] = 1.0f;
            std::copy(d, d + N, dir.begin() + (size_t) (l * N));
        }
        ++steered;
    }
    if (steered == 0) { err = "the control vector has no direction in layers " + std::to_string(first) + ".." + std::to_string(last); return false; }
    if (!strata::kernels::cvec_upload(dir, s, o.cvec_mode, first, last, N, g.hc, err)) return false;
    {
        strata::core::SessionIdentityBuilder b(0x43564543ull);   // "CVEC"
        b.i64("mode", o.cvec_mode);
        b.i64("first", first);
        b.i64("last", last);
        b.i64("single", single);
        b.bytes("dir", dir.data(), dir.size() * sizeof(float));
        b.bytes("scale", s.data(), s.size() * sizeof(float));
        digest = b.digest();
        if (digest == 0) digest = 1;   // 0 means "none loaded"
    }
    summary = std::string(o.cvec_mode == 0 ? "project" : "add") + ":" + std::to_string(first) + "-" + std::to_string(last) +
              (single >= 0 ? ":single" + std::to_string(single) : "");
    // the line llama.cpp's patched build prints, so a log shows the same thing
    std::fprintf(stderr, "strata generate: control vector mode = %s, dir = %s, layers %d..%d (%d steered)\n",
                 o.cvec_mode == 0 ? "project" : "add", single >= 0 ? "single" : "per-layer", first, last, steered);
    return true;
}

/// 0.1.43: PcieAuto also refines a layer split's shares, each stage by its own probed link.  0.2.10.1: on by default for a discrete CUDA card
/// (strata/core/pcie_share_rule.hpp), STRATA_PCIE_AUTO_SPLIT=0 restores the fixed probe share; HIP stays opt-in (=1), as does an integrated GPU.
bool pcie_auto_split_ok() {
    static const bool on = [] {
        const bool hip = true;
        return strata::pcie_auto_split_default(hip, spill_discrete_gpu(), strata::qwen_defaults_026(), ::strata::program::RuntimeConfig::value("STRATA_PCIE_AUTO_SPLIT"));
    }();
    return on;
}

// 0.1.43: the HIP defaults of the decode speed push (route tail skip, measured PCIe share) were measured on gfx1201 (Radeon AI PRO
// R9700) and apply on gfx1200 / gfx1201 only; every other AMD part (gfx11, gfx906, ...) keeps its earlier behaviour.  CUDA: always true.
[[maybe_unused]] bool decode_defaults_arch_ok() {
    int dev = 0;
    strata::rt::DeviceProps p{};
    return strata::rt::get_device(&dev) == strata::rt::Ok && strata::rt::get_device_properties(&p, dev) == strata::rt::Ok &&
           strata::kernels::gfx_arch_is_gfx12_wmma(p.gcnArchName);
}

/// 0.1.44: the pipelined decode puts the drafter on the first stage's card by default where it was measured (gfx12; the HIP builds
/// only).  STRATA_MTP_STAGE0=0 / 1 decides either way.
[[maybe_unused]] bool mtp_first_default_on() {
    return decode_defaults_arch_ok();
}

/// 0.2.7: gfx12 native packs start their decode miss split at 0.15 instead of the x16 share 0.55.  Measured on an R9700
/// (p620, IQ3_S, 24576 expert pairs of which 13207 resident): --pcie-frac 0.15 decodes 94.6 tok/s at 8K against 86.1 and
/// 84.4 against 67.2 at 32K (rotated pairs; at 64K the window is attention-bound and it is +4.7%); under serve/server.py a
/// short chat decodes 93.2 against 84.4.  The CPU lane rounds a missing expert's FP32 rows differently from the GPU lane,
/// so this changes bits; the first-token KL of 0.0 against 0.55 is 0.0013 mean with the same top-1 in 12 of 12 prompts
/// (below the engine's own implementation-noise scale).  An explicit --pcie-frac always wins, and
/// STRATA_PCIE_FRAC_DEFAULT=old restores the old share; the HIP-only gate keeps every CUDA build on its own measured
/// values.
[[maybe_unused]] bool pcie_share_gfx12_default() {
    if (decode_defaults_arch_ok()) return true;
    int dev = 0;
    strata::rt::DeviceProps p{};
    const bool ok11 = strata::rt::get_device(&dev) == strata::rt::Ok && strata::rt::get_device_properties(&p, dev) == strata::rt::Ok &&
                      !p.integrated && strata::kernels::gfx_arch_is_discrete_rdna3(p.gcnArchName) &&
                      !strata::core::gfx11_defaults_disabled(false);
    (void) strata::rt::last_error();
    return ok11;
}

// HIP outside gfx12: the same refinement, opt-in with STRATA_PCIE_FRAC_DEFAULT=auto (#2224), and on by default on discrete
// gfx103x (#4007) and discrete RDNA3 (gfx1100 / gfx1101 / gfx1102; STRATA_GFX11_DEFAULTS=0 or STRATA_PCIE_FRAC_DEFAULT=old turns it off).
[[maybe_unused]] bool pcie_auto_fork_arch_ok() {
    static const bool on = [] {
        int dev = 0;
        strata::rt::DeviceProps p{};
        const char* arch = nullptr;
        if (strata::rt::get_device(&dev) == strata::rt::Ok && strata::rt::get_device_properties(&p, dev) == strata::rt::Ok) arch = p.gcnArchName;
        else (void) strata::rt::last_error();
        const char* pfd = ::strata::program::RuntimeConfig::value("STRATA_PCIE_FRAC_DEFAULT");
        if ((pfd == nullptr || pfd[0] == '\0') && strata::kernels::gfx_arch_is_discrete_rdna3(arch) &&
            strata::core::gfx11_defaults_disabled(false))
            return false;
        return strata::pcie_auto_hip_default(arch, spill_discrete_gpu(), strata::qwen_defaults_026(), pfd);
    }();
    return on;
}
double probe_pcie_h2d_gbps(std::string* samples) {
    constexpr size_t kBytes = 32ull << 20;
    constexpr int kBursts = 6;
    constexpr int kWakeCopies = 8;   // 8 x 32 MiB = 256 MiB continuous DMA train (0 extra VRAM) to wake ASPM / P8 links
    void* h = nullptr;
    void* d = nullptr;
    if (strata::rt::malloc_host(&h, kBytes) != strata::rt::Ok) return -1.0;
    if (strata::rt::malloc(&d, kBytes) != strata::rt::Ok) {
        strata::rt::free_host(h);
        return -1.0;
    }
    std::memset(h, 0, kBytes);   // fault the pages in before timing
    strata::rt::memcpy_async(d, h, kBytes, strata::rt::CopyHostToDevice);   // warmup: context up, copy engine primed
    float ms[kBursts] = {};
    int ran = 0;
    // Light 32 MiB bursts (~1-2 ms on PCIe 4/5 x16; OOM-safe on 8 GB cards). When a cold P8/ASPM link reads
    // < 10 GB/s (e.g. Gen1/Gen2 1.7-3.4 GB/s on laptop dGPUs), sleeping idly lets the link stay downclocked;
    // pumping a continuous 256 MiB DMA train on the same 32 MiB buffer wakes P-state / PCIe Gen4 cleanly.
    strata::rt::Event ev0 = nullptr, ev1 = nullptr;
    bool ok = strata::rt::event_create(&ev0) == strata::rt::Ok && strata::rt::event_create(&ev1) == strata::rt::Ok;
    double bw_best = -1.0;
    if (ok) ok = strata::rt::device_sync() == strata::rt::Ok;
    for (int b = 0; b < kBursts && ok; ++b) {
        strata::rt::event_record(ev0);
        strata::rt::memcpy_async(d, h, kBytes, strata::rt::CopyHostToDevice);
        strata::rt::event_record(ev1);
        ok = strata::rt::event_sync(ev1) == strata::rt::Ok && strata::rt::event_elapsed_time(&ms[b], ev0, ev1) == strata::rt::Ok;
        if (!ok) break;
        ++ran;
        const double cur = ms[b] > 0.01f ? (double) kBytes / (ms[b] * 1e-3) / 1e9 : -1.0;
        if (cur > bw_best) bw_best = cur;
        if (b >= 1 && bw_best >= 10.0) break;
        if (cur < 10.0 && b + 1 < kBursts) {
            for (int w = 0; w < kWakeCopies; ++w) strata::rt::memcpy_async(d, h, kBytes, strata::rt::CopyHostToDevice);
            ok = strata::rt::device_sync() == strata::rt::Ok;
        }
    }
    if (ev0 != nullptr) strata::rt::event_destroy(ev0);
    if (ev1 != nullptr) strata::rt::event_destroy(ev1);
    double bw = -1.0;
    if (samples != nullptr) samples->clear();
    for (int b = 0; b < ran && ok; ++b) {
        const double s = ms[b] > 0.01f ? (double) kBytes / (ms[b] * 1e-3) / 1e9 : -1.0;
        bw = std::max(bw, s);
        if (samples != nullptr) {
            char buf[32];
            std::snprintf(buf, sizeof(buf), "%s%.1f", b == 0 ? "" : " ", s);
            *samples += buf;
        }
    }
    if (!ok) (void) strata::rt::last_error();
    strata::rt::free(d);
    strata::rt::free_host(h);
    if (bw > 0.0) g_last_h2d_gbps = bw;
    return bw;
}

// The PCIe share of the missed experts for a link measured at `gbps`: `base` (the share measured on x16 links) from
// 20 GB/s up, and below that in proportion to the bandwidth, so the time the link spends on its share stays about
// what the x16 share costs.  Continuous (#485): before, 19.9 GB/s gave 0.42 and 20.0 the full 0.55 (and 4.0 GB/s
// gave 0.08, 3.9 none), so a reading near either edge moved the share by a quarter of its range.  From 20 GB/s up
// (an x16 PCIe 4/5 link: ~26-28 GB/s) the share is unchanged.
double pcie_frac_for_gbps(double gbps, double base) {
    return gbps <= 0.0 ? base : base * std::min(1.0, gbps / 20.0);
}

// --pool-affinity measure: `all` against `p-cores` on a hybrid CPU, timed on this pack's own experts.
//
// The pool's default layout puts a worker on every physical core, and a layer's experts are done when the slowest
// worker is.  Measured on a Core i7-13700K (8 P + 8 E), IQ3_XXS, RTX 5090, same prompt and build: `all` (15 workers)
// spent 6.7 ms per verify window in the pool and decoded 148 tok/s, `p-cores` (7 workers) 2.2 ms and 188-191 tok/s;
// in an earlier run of the same day `all` took 2.4 ms, so the difference is not constant.  Hence a measurement at
// start and not a rule.
//
// What is timed is the decode's own call: two missed experts of four tokens per layer (run_split_multi_native on
// blobs from the arena), every layer in turn, with the host spinning ~150 us between two layers as it does on the
// GPU's flags.  The two layouts take turns in kBlocks blocks and the medians are compared; `p-cores` is taken
// unless `all` is more than 10% faster (fewer threads wait on fewer cores when the two are close).  The layout
// changes no result, only where threads run.  It is one reading at start and is not repeated: on the same PC one
// server start in four read `all` as the faster layout (6.6 ms against 8.6), where the others read it 2.4 to 4 times
// slower.
strata::kernels::cpu::PoolAffinity measure_pool_affinity(strata::core::ExpertSource* src, int workers, bool host_works,
                                                         int tasks) {
    namespace cpu = strata::kernels::cpu;
    using Clock = std::chrono::steady_clock;
    const cpu::ExpertLayout& lay = cpu::expert_layout();
    const cpu::CpuTopology topo = cpu::detect_cpu_topology(true, cpu::PoolAffinity::PCores);
    if (!topo.is_hybrid) {
        std::fprintf(stderr, "strata generate: --pool-affinity measure: this CPU is not a hybrid one; the layout stays all\n");
        return cpu::PoolAffinity::All;
    }
    constexpr int kExperts = 2, kTok = 4, kRounds = 10, kBlocks = 3;
    const int64_t nl = lay.n_layers;
    std::vector<const uint8_t*> blobs((size_t) nl * kExperts, nullptr);
    bool have = src != nullptr && lay.native && (int64_t) lay.fmt.size() >= nl && nl > 0;
    uint32_t seed = 12345u;
    for (int64_t l = 0; have && l < nl; ++l)
        for (int j = 0; j < kExperts; ++j) {
            seed = seed * 1664525u + 1013904223u;
            const uint8_t* b = src->blob(l, (int64_t) ((seed >> 8) % (uint32_t) lay.n_expert));
            if (b == nullptr) { have = false; break; }
            blobs[(size_t) l * kExperts + (size_t) j] = b;
        }
    if (!have) {
        std::fprintf(stderr, "strata generate: --pool-affinity measure needs a native pack with its experts in RAM; "
                             "the layout stays all\n");
        return cpu::PoolAffinity::All;
    }
    std::vector<uint8_t> nact((size_t) nl * kTok * cpu::kNativeActBytes);
    std::vector<cpu::ActQ> qact((size_t) nl * kTok);
    std::vector<float> x((size_t) cpu::H), out((size_t) kExperts * kTok * cpu::H);
    for (int64_t l = 0; l < nl; ++l)
        for (int t = 0; t < kTok; ++t) {
            for (int i = 0; i < cpu::H; ++i) x[(size_t) i] = std::sin((float) (i + 13 * t + 7 * (int) l) * 0.031f);
            const size_t at = (size_t) l * kTok + (size_t) t;
            if (cpu::q2_native_kernels(lay.fmt[(size_t) l].gu_type)) cpu::act_quant_any(x.data(), cpu::H, qact[at]);
            else cpu::native_quant_act(lay.fmt[(size_t) l], x.data(), nact.data() + at * cpu::kNativeActBytes);
        }
    int n_workers[2] = {0, 0};
    auto block = [&](cpu::PoolAffinity aff, int which) -> double {
        cpu::ExpertPool pool(workers, /*pin=*/true, host_works, aff, tasks);
        n_workers[which] = pool.workers();
        const int host = cpu::planned_host_core(aff);
        cpu::ThreadAffinity prev;
        if (host >= 0) prev = cpu::pin_current_thread(host);
        cpu::ExpertJobMulti jobs[kExperts];
        double ms = 0.0;
        for (int r = -1; r < kRounds; ++r)   // round -1 is not timed: the workers start and the rows are touched
            for (int64_t l = 0; l < nl; ++l) {
                for (int j = 0; j < kExperts; ++j) {
                    jobs[j].blob = blobs[(size_t) l * kExperts + (size_t) j];
                    jobs[j].nt = kTok;
                    for (int t = 0; t < kTok; ++t) {
                        const size_t at = (size_t) l * kTok + (size_t) t;
                        jobs[j].act[t] = &qact[at];
                        jobs[j].nact[t] = nact.data() + at * cpu::kNativeActBytes;
                        jobs[j].out[t] = out.data() + ((size_t) j * kTok + (size_t) t) * cpu::H;
                    }
                }
                const Clock::time_point t0 = Clock::now();
                pool.run_split_multi_native(lay.fmt[(size_t) l], jobs, kExperts);
                const Clock::time_point t1 = Clock::now();
                if (r >= 0) ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
                while (std::chrono::duration<double, std::micro>(Clock::now() - t1).count() < 150.0) {}
            }
        if (host >= 0) cpu::restore_thread_affinity(prev);
        return ms / kRounds;
    };
    double all_ms[kBlocks], p_ms[kBlocks];
    for (int b = 0; b < kBlocks; ++b) {
        all_ms[b] = block(cpu::PoolAffinity::All, 0);
        p_ms[b] = block(cpu::PoolAffinity::PCores, 1);
    }
    std::sort(all_ms, all_ms + kBlocks);
    std::sort(p_ms, p_ms + kBlocks);
    const double a = all_ms[kBlocks / 2], p = p_ms[kBlocks / 2];
    const bool take_p = p <= a * 1.10;
    std::fprintf(stderr, "strata generate: --pool-affinity measure: %d experts x %d tokens per layer over %lld layers: "
                         "all (%d workers) %.2f ms, p-cores (%d workers) %.2f ms (medians of %d) -> %s\n",
                 kExperts, kTok, (long long) nl, n_workers[0], a, n_workers[1], p, kBlocks, take_p ? "p-cores" : "all");
    return take_p ? cpu::PoolAffinity::PCores : cpu::PoolAffinity::All;
}

/// The ceiling of the CPU/PCIe miss share the auto rules use (PcieAuto, its start value and the later stages of a layer split) and the pool factor k
/// of the rule (strata/core/pcie_share_rule.hpp).  0.2.10.1 defaults on a discrete card: ceiling 0.95 and k falling with the pool rate (2 workers
/// 31 -> 63 tok/s, 4 workers 56 -> 79, a strong pool unchanged: k is 1.85 from 30 GB/s of expert bytes and the shares stay below 0.60); an integrated
/// GPU (Strix Halo and the other APUs, whose "link" is the shared memory) and STRATA_DEFAULTS=026 keep 0.60 and 1.85.  STRATA_PCIE_SHARE_MAX /
/// STRATA_PCIE_K_RULE=0 or 1 set either by hand.
double pcie_share_max() {
    static const double v = strata::pcie_share_ceiling(spill_discrete_gpu(), strata::qwen_defaults_026(), ::strata::program::RuntimeConfig::value("STRATA_PCIE_SHARE_MAX"));
    return v;
}
double pcie_pool_k(double r) {
    static const bool on = strata::pcie_k_rule_default(spill_discrete_gpu(), strata::qwen_defaults_026(), ::strata::program::RuntimeConfig::value("STRATA_PCIE_K_RULE"));
    return strata::pcie_pool_k(r, on);
}
bool pcie_fast_link_enabled() {
    static const bool on = strata::pcie_fast_link_on(spill_discrete_gpu(), strata::qwen_defaults_026(), ::strata::program::RuntimeConfig::value("STRATA_PCIE_FAST_LINK"));
    return on;
}

// ---- STRATA_EXPERT_NIBBLE=1 (strata/core/expert_nibble.hpp): the gate/up experts of IQ2_S / IQ3_XXS / IQ3_S layers as
// 4-bit codes in their VRAM slots.  Everything below runs only with the switch on.

/// The largest slot an expert cache can hold for this pack: the GGUF `max_blob`, or a converted layer's 4-bit slot when
/// that is larger (the sizings that count slots of the largest blob would otherwise come out short of a full cache and
/// leave converted experts out of VRAM, which the switch refuses).  `max_blob` exactly with the switch off.
uint64_t nibble_max_slot_bytes() {
    const auto& lay = strata::kernels::cpu::expert_layout();
    uint64_t m = lay.max_blob;
    if (nib::any_on())
        for (int64_t l = 0; l < lay.n_layers; ++l) m = std::max<uint64_t>(m, nib::slot_bytes(l));
    return m;
}

/// Whether --peer-device names a second card.  Device 0 is one only when STRATA_PRIMARY_DEVICE puts the model on another card;
/// with the model on device 0, `--peer-device 0` stays off.
bool peer_on(const Options& o) {
    const char* v = std::getenv("STRATA_PRIMARY_DEVICE");
    return o.peer_device >= 1 || (o.peer_device == 0 && v != nullptr && std::atoi(v) > 0);
}

/// With STRATA_EXPERT_NIBBLE=1, why this start cannot have 4-bit slots (empty: nothing here stops it): what the build,
/// the GPUs, the environment and the options decide, before anything is allocated.  The full residency, the loans and
/// the prompt chunk are checked where they are known.
std::string nibble_refusal(const Options& o) {
    const nib::Config& c = nib::config();
    if (!c.error.empty()) return c.error;
    (void) o;
    return "the 4-bit slots and their kernels are in the CUDA build with STRATA_EXPERIMENTAL_SM60 and native experts only";
}

// #1425 #1549 #1629: --ple-io direct (the default) does unbuffered random reads of the n-gram table; on some drives
// (DRAM-less NVMe, Windows unbuffered I/O) they run at 34 MB/s or 4-8 tok/s and a prompt reads layer 1 for minutes.
// Rows per second of a short cold probe: a few batches of random rows through the same batched reader a prompt chunk
// uses, stopped after ~0.6 s. Returns <= 0 when nothing could be measured.
double ple_direct_rows_per_s(strata::kernels::PleTable& t) {
    const uint64_t n = t.rows();
    if (n < 4096) return -1.0;
    constexpr size_t kTok = 4;   // 64 rows a batch
    std::vector<uint32_t> rows(kTok * 16);
    // one token's PLE rows are PLE_N_HEADS x PLE_HEAD_DIM floats = the compiled hidden size (2560 for Flash-Next, 4096 for q4_big): a
    // buffer of 2560 floats a token was a heap overflow of 24 KB at hidden 4096 (found by an ASan run; on Metal it landed in Apple's
    // shader-cache objects and the first pipeline of the first window died in MTLCompilerFSCache::getElementImpl)
    std::vector<float> out(kTok * (size_t) strata::kernels::PLE_N_HEADS * (size_t) strata::kernels::PLE_HEAD_DIM);
    uint64_t x = 0x9E3779B97F4A7C15ull ^ n;
    const auto t0 = std::chrono::steady_clock::now();
    uint64_t done = 0;
    double el = 0;
    for (int b = 0; b < 64; ++b) {
        for (auto& r : rows) { x ^= x << 13; x ^= x >> 7; x ^= x << 17; r = (uint32_t) (x % n); }
        std::string e;
        if (!t.gather_batch(rows.data(), kTok, out.data(), e)) return -1.0;
        done += rows.size();
        el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (el > 0.6) break;
    }
    return el > 0 ? (double) done / el : -1.0;
}


// STRATA_SPEC_PROB=1 with the default (pick) gate: a draft that fails the confidence gate is still a proposal attempt, and the
// verifier gets the gated measure (core/gated_proposal.hpp).  That is exact only where the window choice cannot see a draw or a
// timing that the next rounds draw again.  Where it cannot be kept, say why and return false: the caller keeps the older rule
// (a warning, not a refusal).
bool gated_proposal_usable(bool serial_single_device, int lookup_chain, int adapt_swaps, bool pcie_share, bool own_window_rule,
                                  int window, double min_p) {
    const char* why = nullptr;
    if (why == nullptr && !serial_single_device) why = "it needs serial decode on one device";
    if (why == nullptr && (lookup_chain != 0 || adapt_swaps != 0 || pcie_share))
        why = "it needs --lookup-chain 0, --adapt-swaps 0 and --pcie-frac 0";
    if (why == nullptr && own_window_rule) why = "STRATA_SPEC_COST, STRATA_SPEC_T_CYCLE, DFlash2 and --spec-corrupt change the window by their own rule";
    if (why == nullptr && window > strata::core::gated::kRows) why = "the window is wider than 8 rows";
    if (why == nullptr && (!std::isfinite(min_p) || min_p < 0.0)) why = "--spec-min-p must be a finite number >= 0";
    if (why == nullptr) return true;
    static bool warned = false;
    if (!warned) {
        warned = true;
        std::fprintf(stderr, "strata: STRATA_SPEC_PROB=1 keeps the older acceptance rule in this run (%s). That rule's output "
                             "distribution is off when the confidence gate fails; STRATA_SPEC_PROB_GATE=top is exact here.\n", why);
    }
    return false;
}

// Prepare one gated window from the last successful producer result. Context room
// is fixed before consulting D; the producer was already capped before drawing.
// No max_new/output-cap shortening: the ordinary emission loop owns that limit.
bool prepare_gated_window(strata::core::gated::Packet& packet,
                                 const strata::core::MtpDrafter::DraftResult& generation,
                                 strata::spec::SuffixDrafter& suffix, const strata::spec::DraftPolicy& policy,
                                 bool suffix_enabled, bool initial, int room, int configured_mtp,
                                 int vocab, float threshold, const int32_t* q, const int32_t* drafts,
                                 const float* scores, int32_t* suffix_tokens, int& match, std::string& err) {
    if (room < 1 || generation.budget < 0 || generation.generated < 0 ||
        generation.generated > generation.budget || generation.budget >= room) {
        err = "gated proposal: invalid context room or producer result";
        return false;
    }
    strata::core::gated::RootChoice root;
    match = 0;
    if (suffix_enabled && !initial && room > 1) {
        const int k = suffix.propose(room - 1, suffix_tokens);
        match = suffix.last_match();
        if (k > 0) {
            // Prefix/configuration only: never inspect a draw or its gated width.
            const auto pick = policy.choose(std::min(configured_mtp, room), k, match);
            root.eligible = pick.lookup;
            root.rescue_id = suffix_tokens[0];
            root.window = pick.t;
        }
    }
    if (!strata::core::gated::make_packet(packet, q, drafts, scores, generation.generated, generation.budget,
                                         room, vocab, threshold, initial, root)) {
        err = std::string("gated proposal: ") + packet.error;
        return false;
    }
    return true;
}

// #4350: after a fatal GPU error (an illegal memory access, a launch failure) the device context cannot be used again, and unwinding the
// destructors on it can hang until the stall watchdog (#224).  A failed decode window / commit therefore ends the engine at once when the
// runtime holds a sticky error, with "ERR fatal GPU error: ..." as its last stdout line: the server fails the request in flight with a 503
// and starts the engine again on the next request, like any engine death.
// STRATA_INJECT_FATAL=N (a test hook, off when unset): the Nth decode window fails with the text of a real fatal error, the same way.
[[noreturn]] void exit_gpu_fatal(const std::string& what) {
    std::fprintf(stderr, "strata serve: fatal GPU error (%s): the engine ends so that the server can start it again\n", what.c_str());
    std::fflush(stderr);
    std::printf("ERR fatal GPU error: %s\n", what.c_str());
    std::fflush(stdout);
    std::_Exit(3);
}
void exit_if_gpu_fatal(const std::string& err) {
    static const long inject = [] { const char* v = ::strata::program::RuntimeConfig::value("STRATA_INJECT_FATAL"); return v != nullptr ? std::atol(v) : 0L; }();
    static long windows = 0;
    if (inject > 0 && ++windows == inject) {
        // STRATA_INJECT_FATAL_ONCE=<file>: fires once across restarts (the file is made when it fires; while it exists nothing is injected)
        const char* once = ::strata::program::RuntimeConfig::value("STRATA_INJECT_FATAL_ONCE");
        bool fire = true;
        if (once != nullptr && *once) {
            if (std::FILE* t = std::fopen(once, "rb")) { std::fclose(t); fire = false; }
            else if (std::FILE* t2 = std::fopen(once, "wb")) std::fclose(t2);
        }
        if (fire) exit_gpu_fatal("injected (STRATA_INJECT_FATAL): an illegal memory access was encountered");
    }
    static const char* const gone[] = {"illegal memory access", "illegal address", "unspecified launch failure", "launch failure",
                                       "hardware exception", "illegal instruction", "misaligned address", "uncorrectable", "launch timed out",
                                       "device-side assert", "device lost"};
    const auto has_fatal_phrase = [](const std::string& s) {
        for (const char* w : gone)
            if (s.find(w) != std::string::npos) return true;
        return false;
    };
    const strata::rt::Error sticky = strata::rt::peek_error();
    if (sticky != strata::rt::Ok) {
        // (by the runtime's own text, so that CUDA, HIP and SYCL builds read it the same way)
        const std::string text = strata::rt::error_string(sticky);
        if (has_fatal_phrase(text)) exit_gpu_fatal(err.empty() ? text : err);
    }
    // #10775: even when an upstream error path already consumed the sticky runtime status (e.g. after WDDM VRAM
    // eviction), a fatal CUDA/WDDM phrase in `err` means the device context is poisoned and must exit cleanly so the
    // server restarts it rather than hanging half-open.
    if (!err.empty() && has_fatal_phrase(err)) exit_gpu_fatal(err);
}

// STRATA_PEER_AUTONOMOUS runs a window with no host in it (include/strata/core/peer_autonomous_policy.hpp says when that is right):
// no STRATA_ADAPT_OVERLAP=1 (the window would not wait for the adaptive copies; FORCE does not override), a main card of sm_120
// (FORCE overrides, for testers: the start never returned on sm_86 / sm_89 pairs), and every expert on one of the two cards (an
// expert on neither is computed by nobody, so its rows would be stale or zero and the answer would differ; LOSSY accepts that).
// Otherwise one log line and the normal peer path.
void peer_autonomous_guard(strata::mixture_of_experts::PeerExpertTier& peer, const std::vector<int32_t>& host_res, int64_t n_layers, int64_t n_expert) {
    if (!peer.valid() || !peer.autonomous()) return;
    const auto env_on = [](const char* name) { const char* e = ::strata::program::RuntimeConfig::value(name); return e != nullptr && std::atoi(e) != 0; };
    bool sm120 = false;
    const bool overlap = adapt_overlap();
    const bool force = env_on("STRATA_PEER_AUTONOMOUS_FORCE");
    const bool lossy = env_on("STRATA_PEER_AUTONOMOUS_LOSSY");
    int64_t uncovered = 0;   // only counted when the verdict can depend on it
    if (!overlap && (sm120 || force) && !lossy) {
        if (host_res.size() != (size_t) (n_layers * n_expert)) uncovered = -1;   // the primary's table is not per layer here: not judged
        else
            for (int64_t l = 0; l < n_layers; ++l)
                for (int64_t e = 0; e < n_expert; ++e)
                    if (host_res[(size_t) (l * n_expert + e)] < 0 && !peer.has(l, e)) ++uncovered;
    }
    using strata::core::PeerAutoVerdict;
    const PeerAutoVerdict v = strata::core::peer_autonomous_decide(overlap, sm120, force, lossy, uncovered);
    if (strata::core::peer_autonomous_on(v)) {
        if (v == PeerAutoVerdict::OnForced)
            std::fprintf(stderr, "strata peer: STRATA_PEER_AUTONOMOUS_FORCE=1: the autonomous window runs on a main card that is not sm_120 "
                                 "(its start never returned on 2x RTX 4090 and 2x RTX A6000)\n");
        if (v == PeerAutoVerdict::OnLossy || (lossy && v == PeerAutoVerdict::OnForced))
            std::fprintf(stderr, "strata peer: STRATA_PEER_AUTONOMOUS_LOSSY=1: experts on neither card are left out of every window (this changes the answers)\n");
        return;
    }
    peer.set_autonomous(false);
    switch (v) {
    case PeerAutoVerdict::OffAdaptOverlap:
        std::fprintf(stderr, "strata peer: STRATA_PEER_AUTONOMOUS is off: it does not wait for the adaptive copies of STRATA_ADAPT_OVERLAP=1 to land; "
                             "the normal peer path runs (STRATA_PEER_AUTONOMOUS_FORCE=1 does not override this)\n");
        break;
    case PeerAutoVerdict::OffNotSm120:
        std::fprintf(stderr, "strata peer: STRATA_PEER_AUTONOMOUS is off: it is only enabled when the main card is sm_120 (Blackwell); "
                             "the normal peer path runs instead (STRATA_PEER_AUTONOMOUS_FORCE=1 overrides, for testers)\n");
        break;
    default:
        std::fprintf(stderr, "strata peer: STRATA_PEER_AUTONOMOUS is off: %s (the host computes them; "
                             "STRATA_PEER_AUTONOMOUS_LOSSY=1 leaves them out instead)\n",
                     uncovered < 0 ? "the primary's residency table is not per layer"
                                   : (std::to_string((long long) uncovered) + " experts are on neither card").c_str());
        break;
    }
}

}  // namespace strata::program::generate_detail
