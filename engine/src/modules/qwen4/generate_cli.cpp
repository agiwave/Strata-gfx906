// src/program/generate_cli.cpp - generate.cpp 拆分出的命令行解析与设备策略求解。
#include "generate_internal.hpp"
#include "strata/platform/device_plan.hpp"

namespace strata::program::generate_detail {

// 多设备通用放置：将冷专家与 PLE 作为普通资源交给同一套 DevicePlan 求解器，
// 不再在 qwen4 中手写 budget/冷专家/PLE 的专属判断。
strata::platform::DevicePlan plan_qwen4_ple(bool has_peer, uint64_t peer_budget, uint64_t ple_bytes,
                                            uint64_t cold_expert_bytes, bool prefer_peer) {
    using namespace strata::platform;
    std::vector<DeviceCapabilities> topo;
    if (has_peer) {
        DeviceCapabilities peer;
        peer.name = "peer";
        peer.kind = DeviceKind::PeerAccelerator;
        peer.holds_layers = false;
        peer.holds_experts = true;
        peer.holds_ple = true;
        peer.holds_kv = false;
        peer.supports_collective = false;
        peer.total_bytes = peer_budget;
        topo.push_back(peer);
    }
    DeviceCapabilities cpu;
    cpu.name = "host-cpu";
    cpu.kind = DeviceKind::HostCpu;
    cpu.compute = true;
    cpu.holds_layers = false;
    cpu.holds_experts = true;
    cpu.holds_ple = true;
    cpu.holds_kv = false;
    cpu.supports_collective = false;
    // Host CPU 资源层可回退到 CPU pool/mmap 文件层，故容量按可用内存不计入硬上限。
    cpu.total_bytes = UINT64_MAX / 4;
    topo.push_back(cpu);

    DevicePlanRequest req;
    req.mode = PlacementMode::ExpertHotCold;
    req.n_layers = 1;
    req.n_experts = 1;
    req.expert_blob_bytes = {cold_expert_bytes};
    req.ple_bytes = ple_bytes;
    req.ple_policy = PlePlacementPolicy::HostOnExpertSpill;
    req.allow_cpu_fallback = true;
    req.allow_ssd_fallback = false;
    if (prefer_peer && has_peer) req.preferred_ple_device = 0;
    DevicePlan plan;
    std::string err;
    if (!solve_device_plan(req, topo, plan, err)) {
        std::fprintf(stderr, "strata generate: device plan error: %s\n", err.c_str());
        plan.ple_owner = -1;
    }
    return plan;
}

int prepare_generate_process(int argc, char** argv, bool& exit_now) {
    // **UNBUFFERED, BECAUSE THE INTERESTING OUTPUT IS THE OUTPUT BEFORE A CRASH.**  `stdout` redirected to a
    // pipe or a file is block-buffered, so a program that dies loses every line it had already printed - which
    // turns "it crashed at step 7" into "it crashed somewhere", and the difference is a debugging session.
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    // A requested pipelined MTP window needs deferred commits. Keep an explicit
    // self-commit choice, but prevent architecture defaults from silently overriding the request.
    if (strata::program::batch_groups::disable_default_self_commit(::strata::program::RuntimeConfig::value("STRATA_PIPED_MTP"), ::strata::program::RuntimeConfig::value("STRATA_BATCH_SELF_COMMIT"))) {
        setenv("STRATA_BATCH_SELF_COMMIT", "0", 0);
    }
    // #4866 (PR #4867): keep the kernel's NUMA scanner off the memory the GPU reads, before any thread is made or anything allocated
    // (include/strata/platform/numa_balancing.hpp: it evicted the GPU queues for minutes per start on a two-socket host).  AMD only:
    // the userptr / SVM registration of hipHostRegister is what the scanner's invalidations evict the queues for.
    if (const std::string numa = strata::platform::numa_balancing::keep_scanner_off(); !numa.empty())
        std::fprintf(stderr, "%s\n", numa.c_str());
    strata::platform::restore_normal_io_priority();   // #4733: not the low disk priority of the program that started this one
    // Qwen4 大计算块位级测试 / 性能基线入口（不进入模型加载与 serve）。
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--qwen4-block-test") == 0 || std::strcmp(argv[i], "--qwen4-block-bench") == 0 ||
            std::strcmp(argv[i], "--qwen4-block-list") == 0) {
            exit_now = true;
            return strata::core::qwen4_block_main(argc, argv);
        }
    }
    // `strata --version` / `-V` (also `strata generate --version`): the version and nothing else, before any GPU is touched
    for (int i = 1; i < argc && i < 3; ++i) {
        if (std::strcmp(argv[i], "--version") == 0 || std::strcmp(argv[i], "-V") == 0) {
            std::printf("strata %s\n", STRATA_VERSION);
            exit_now = true;
            return 0;
        }
        // `strata --families`: the GGUF architectures this build runs (setup asks before it installs one)
        if (std::strcmp(argv[i], "--families") == 0) {
            std::printf("qwen4exp\n");
            exit_now = true;
            return 0;
        }
        // `strata --geometry`: the name of the model shape the kernels are compiled for (the geometry header's kGeometryName: flash_next for the default build);
        // Control checks it against the shape of the package's signed manifest (strata_control/shape_engine.py)
        if (std::strcmp(argv[i], "--geometry") == 0) {
            std::printf("%s\n", strata::core::kGeometryName);
            exit_now = true;
            return 0;
        }
        // `strata --expert-support GU,D,N_EMBD,N_FF` (#6059): whether this BUILD has GPU expert kernels for experts of these ggml types
        // (gate/up, down) and sizes - "supported" (exit 0) or "unsupported" (exit 3); a malformed value exits 2.  Answered here, before any
        // GPU is touched (prime_hw_queues below asks the runtime for its devices): it says what the engine was compiled for, not whether a
        // card is present.  The type ids are bounded before the int cast and the sizes before any product is formed.
        if (std::strcmp(argv[i], "--expert-support") == 0) {
            std::vector<int64_t> v;
            std::string e;
            const auto type_ok = [](int64_t t) { return t >= 0 && t <= 255; };
            const auto size_ok = [](int64_t n) { return n > 0 && n <= (int64_t(1) << 20); };
            if (i + 1 >= argc || !parse_i64_list(argv[i + 1], v, e) || v.size() != 4 || !type_ok(v[0]) || !type_ok(v[1]) ||
                !size_ok(v[2]) || !size_ok(v[3])) {
                std::fprintf(stderr, "--expert-support wants GU,D,N_EMBD,N_FF: two ggml type ids (0-255) and two sizes (1-1048576)\n");
                exit_now = true;
                return 2;
            }
            const bool ok = strata::kernels::native_expert_supported((int) v[0], (int) v[1], v[2], v[3]);
            std::printf("%s\n", ok ? "supported" : "unsupported");
            exit_now = true;
            return ok ? 0 : 3;
        }
    }
    // AMD, a file-backed arena (STRATA_ARENA_MMAP): ROCclr copies a pageable source of 1 MiB or more by locking its
    // pages in place (a GPU userptr), and keeps them - so every expert the VRAM fill copied from the mapped
    // experts.bin stayed resident, the release of the VRAM-held ones was undone by the driver at once, and a
    // 32 GB PC ran with ~0.3 GB free: the kernel swapped, and a turn's checkpoint took 25-80 s.  Above this size
    // ROCclr stages through its own pinned buffers instead; decode is unchanged (49.06 vs 49.16 ms/window).
    //
    // Weight-load wedge (2026-12-10, 4x AMD Instinct MI50, gfx906): the pin-in-place path is also the multi-GPU
    // weight-load killer. The startup expert-profile fill copies ~1.38 MB experts from the mapped pack - i.e. ONE
    // GPU userptr registration of the source pages PER COPY, thousands of times per stage, on a host with 15 GiB of
    // RAM and XNACK on (amdgpu.noretry=0). Every run died with a compute-queue fence timeout ("qcm fence wait loop
    // timeout expired" -> queue preemption fails -> BACO reset, "GPU reset begin! Source: 4") at a random pair in a
    // random stage: 8/8 attempts on a 28 h-clean boot, never on the primary device's own fill, never in
    // pinned-source reproducers, and never in the decode-time refill path. With the threshold raised so the copies
    // stage instead of pin: 5/5 clean full 4-stage loads, zero resets, and the fill measured FASTER (372 MB/s vs
    // 60-250 MB/s - staging beats page-locking). Weight loads are the common case this protects; the arena case
    // above is one instance of it.
    //
    // Default on for every AMD/Linux run. STRATA_PIN_XFER=1 restores pin-in-place; an explicit
    // GPU_PINNED_MIN_XFER_SIZE always wins (setenv overwrite=0).
    if (!std::getenv("GPU_PINNED_MIN_XFER_SIZE") && !std::getenv("STRATA_PIN_XFER"))
        setenv("GPU_PINNED_MIN_XFER_SIZE", "1000000", 0);   // MiB; staging instead of pin-in-place (see above)
    else if (::strata::program::RuntimeConfig::value("STRATA_ARENA_MMAP") && ::strata::program::RuntimeConfig::value("STRATA_ARENA_MMAP")[0] == '1')
        setenv("GPU_PINNED_MIN_XFER_SIZE", "1000000", 0);   // MiB; an explicit setting wins
    // XFER (kfd_quiet.hpp): on an integrated gfx11 (every GPU node of the KFD topology a gfx1103 / gfx1150 / gfx1151: the class is
    // read from the topology files, since the device properties need HIP up) and on a discrete RDNA2 card (#9873: every GPU node a
    // gfx1030 / gfx1031 / gfx1032) the same setting by default, so that no pageable source of a copy (the check's vectors at load,
    // the lent refill's blobs without a registered arena) becomes a userptr the kernel can move under a running dispatch, and on
    // RDNA2 so that tens of GB of expert complement do not exhaust the IOMMU through KFD SVM DMA mappings in Translated mode.
    // A value the caller set wins; STRATA_KFD_QUIET(_XFER)=0 sets nothing.
    {
        const auto nodes = strata::core::kfd_quiet::read_topology("/sys/class/kfd/kfd/topology/nodes");
        const bool cls = strata::core::kfd_quiet::nodes_in_class(nodes) || strata::core::kfd_quiet::nodes_in_rdna2_class(nodes);
        if (const char* v = strata::core::kfd_quiet::xfer_value(cls, ::strata::program::RuntimeConfig::value("STRATA_KFD_QUIET"), ::strata::program::RuntimeConfig::value("STRATA_KFD_QUIET_XFER"),
                                                               ::strata::program::RuntimeConfig::value("GPU_PINNED_MIN_XFER_SIZE"))) {
            setenv("GPU_PINNED_MIN_XFER_SIZE", v, 0);
            if (::strata::program::RuntimeConfig::value("STRATA_TRACE") != nullptr)
                std::fprintf(stderr, "strata trace: kfd quiet: GPU_PINNED_MIN_XFER_SIZE=%s (pageable copies staged by the runtime)\n", v);
        }
    }
    {   // #5060: a package built against a kpack ROCm carries rocBLAS's device code in <exe folder>/kpack; point the kpack loader at it
        // (kpack_path.hpp).  No such folder (every release package) = nothing set; a value the caller set wins.
        const std::string kp = strata::core::kpack_path::apply(strata::core::kpack_path::exe_dir());
        if (!kp.empty() && ::strata::program::RuntimeConfig::value("STRATA_TRACE") != nullptr) std::fprintf(stderr, "strata trace: ROCM_KPACK_PATH=%s\n", kp.c_str());
    }
    // Load every CUDA kernel when the context is created, before the expert cache takes the free VRAM — EXCEPT when
    // running on sm_70 (V100 / Titan V) through the volta-forever libcuda shim, where EAGER forces multi-minute JIT
    // translation of unused sm_80+/sm_90+/sm_120 kernels (volta_forever.hpp switches the default to LAZY).
    if (strata::core::apply_default_cuda_module_loading()) {
        std::fprintf(stderr, "strata: volta-forever detected (%s): setting CUDA_MODULE_LOADING=LAZY\n",
                     strata::core::volta_forever_version_str() ? strata::core::volta_forever_version_str() : "env");
    }
    if (launch_blocking())
        std::fprintf(stderr, "warning: CUDA_LAUNCH_BLOCKING=1: the verify windows cannot run with blocking launches, so "
                             "the first one after a prompt hangs until the watchdog ends the engine (#1341). Unset it; "
                             "STRATA_PF_STEP_SYNC=1 narrows down a failing prompt step without it\n");
    // --gpu LIST pins the visible GPUs (nvidia-smi/PCI order) from the command line instead of the caller's
    // environment: CUDA_VISIBLE_DEVICES is read at the first CUDA call, so this has to happen here, before
    // anything else.  The value itself is consumed again by the option loop below.
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) != "--gpu") continue;
        // The caller's own environment is overridden, so say so (a stale CUDA_VISIBLE_DEVICES from a launcher
        // would otherwise silently lose to the flag).
        const char* envname = "CUDA_VISIBLE_DEVICES";
        envname = "HIP_VISIBLE_DEVICES";   // the AMD runtime ignores CUDA_VISIBLE_DEVICES (serve/server.py sets this one)
        const char* prev = ::strata::program::RuntimeConfig::value(envname);
        if (prev && prev[0] && std::string(prev) != argv[i + 1])
            std::fprintf(stderr, "warning: --gpu %s overrides %s=%s from the environment\n", argv[i + 1], envname, prev);
        setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID", 1);
        setenv(envname, argv[i + 1], 1);
        break;
    }
    {   // STRATA_REPEATABLE=1: see g_repeatable above.  Nothing here runs without it.
        const char* rv = std::getenv("STRATA_REPEATABLE");
        if (rv != nullptr && rv[0] != '\0' && rv[0] != '0') {
            g_repeatable = true;
            const char* keep[3][2] = {{"STRATA_PREFILL_CPU_SHARE", "0"}, {"STRATA_SPEC_FIXED", "1"}, {"STRATA_ADAPT_OVERLAP", "0"}};
            std::string set_note;
            for (const auto& kv : keep) {
                if (std::getenv(kv[0]) != nullptr) continue;   // a value you set is kept
                setenv(kv[0], kv[1], 0);
                set_note += std::string(set_note.empty() ? "" : ", ") + kv[0] + "=" + kv[1];
            }
            std::fprintf(stderr, "strata: repeatable mode ON (STRATA_REPEATABLE=1): every expert that is not in the GPU cache runs on the CPU "
                                 "(--pcie-frac 0 unless you give one)%s%s: the same answer for a single chat on the same card, whatever the RAM "
                                 "state; parallel chats can still differ, because batched arithmetic depends on how the chats overlap\n",
                         set_note.empty() ? "" : "; set ", set_note.c_str());
        }
    }
    {   // --deterministic / STRATA_DETERMINISTIC=1: see g_deterministic above.  Nothing here runs without it.
        bool det = false;
        for (int i = 1; i < argc; ++i) if (std::string(argv[i]) == "--deterministic") det = true;
        if (const char* dv = ::strata::program::RuntimeConfig::value("STRATA_DETERMINISTIC")) det = det || (dv[0] != '\0' && dv[0] != '0');
        if (det) {
            g_deterministic = true;
            const char* sh = ::strata::program::RuntimeConfig::value("STRATA_PREFILL_CPU_SHARE");
            std::string share_note;
            if (sh == nullptr) {
                setenv("STRATA_PREFILL_CPU_SHARE", "0", 0);
                share_note = "the prompt does not use CPU experts (STRATA_PREFILL_CPU_SHARE=0)";
            } else {
                share_note = std::string("STRATA_PREFILL_CPU_SHARE=") + sh + " is kept, so the prompt may not repeat exactly";
            }
            // the draft policy picks each verify window's size from live round times, and a different window is a different batch for the verifier, so two runs
            // can print different tokens: STRATA_SPEC_FIXED=1 is its fixed cost table (draft_policy.hpp), the same words it uses for --draft-costs
            if (::strata::program::RuntimeConfig::value("STRATA_SPEC_FIXED") == nullptr) {
                setenv("STRATA_SPEC_FIXED", "1", 0);
                share_note += " and the window sizes follow a fixed cost table, not the round times (STRATA_SPEC_FIXED=1)";
            }
            std::fprintf(stderr, "strata: deterministic mode ON (--deterministic / STRATA_DETERMINISTIC=1): every missed expert is computed on the GPU "
                                 "(--pcie-frac 1 unless you give one) and %s, so the same prompt and settings give the same answer on every run. "
                                 "Measured on an NVIDIA card with an IQ3_S pack: decode about 3%% slower with the model mostly cached, none with a small expert cache; "
                                 "prompt speed and other cards and packs not measured yet\n", share_note.c_str());
        }
    }
    return 0;
}

int parse_generate_options(int argc, char** argv, Options& o, bool& have_tokens,
                           bool& ram_keep_by_flag, bool& exit_now) {
    bool have_logits_stride = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](const char* what) -> const char* {
            if (i + 1 >= argc) { std::fprintf(stderr, "%s needs a value\n", what); std::exit(2); }
            return argv[++i];
        };
        bool parsed = true;
        if (a == "--help" || a == "-h") { usage(); exit_now = true; return 0; }
        else if (a == "--gpu") { (void) next("--gpu"); }   // applied at startup, before any CUDA call
        else if (a == "--pack") o.pack = next("--pack");
        else if (a == "--device-policy") o.device_policy = next("--device-policy");
        else if (a == "--device-order") o.device_order = next("--device-order");
        else if (a == "--device-budget") o.device_budget = next("--device-budget");
        else if (a == "--scheduler") o.scheduler = next("--scheduler");
        else if (a == "--cold-device") o.cold_device = next("--cold-device");
        else if (a == "--ple-device") o.ple_device = next("--ple-device");
        else if (a == "--tokens") {
            if (have_tokens) { std::fprintf(stderr, "supply one token input only\n"); exit_now = true; return 2; }
            std::string e;
            if (!parse_i64_list(next("--tokens"), o.tokens, e)) { std::fprintf(stderr, "%s\n", e.c_str()); exit_now = true; return 2; }
            have_tokens = true;
        }
        else if (a == "--tokens-file") {
            if (have_tokens) { std::fprintf(stderr, "supply one token input only\n"); exit_now = true; return 2; }
            std::ifstream input(next("--tokens-file"));
            if (!input) { std::fprintf(stderr, "cannot open token file\n"); exit_now = true; return 2; }
            std::string text((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
            if (input.bad()) { std::fprintf(stderr, "cannot read token file\n"); exit_now = true; return 2; }
            std::string error;
            if (text.find('\0') != std::string::npos || !parse_i64_list(text.c_str(), o.tokens, error)) {
                std::fprintf(stderr, "malformed token file: %s\n", error.c_str()); exit_now = true; return 2;
            }
            have_tokens = true;
        }
        else if (a == "--max-new") o.max_new = std::atoll(next("--max-new"));
        else if (a == "--max-context") o.max_context = std::atoll(next("--max-context"));
        else if (a == "--rope-scaling") o.rope_scaling = next("--rope-scaling");
        else if (a == "--rope-scale") o.rope_scale = std::atof(next("--rope-scale"));
        else if (a == "--rope-freq-base") o.rope_freq_base = std::atof(next("--rope-freq-base"));
        else if (a == "--rope-freq-scale") o.rope_freq_scale = std::atof(next("--rope-freq-scale"));
        else if (a == "--yarn-orig-ctx") o.yarn_orig_ctx = std::atof(next("--yarn-orig-ctx"));
        else if (a == "--yarn-ext-factor") o.yarn_ext_factor = std::atof(next("--yarn-ext-factor"));
        else if (a == "--yarn-attn-factor") o.yarn_attn_factor = std::atof(next("--yarn-attn-factor"));
        else if (a == "--yarn-beta-fast") o.yarn_beta_fast = std::atof(next("--yarn-beta-fast"));
        else if (a == "--yarn-beta-slow") o.yarn_beta_slow = std::atof(next("--yarn-beta-slow"));
        else if (a == "--greedy") o.greedy = true;
        else if (a == "--seed") { o.seed = (uint64_t) std::atoll(next("--seed")); o.greedy = false; }
        else if (a == "--top-k") o.top_k = std::atoi(next("--top-k"));
        else if (a == "--top-p") o.top_p = (float) std::atof(next("--top-p"));
        else if (a == "--temperature") o.temperature = (float) std::atof(next("--temperature"));
        else if (a == "--dump-logits") o.dump_logits = next("--dump-logits");
        else if (a == "--logits-stride") {
            if (have_logits_stride) { std::fprintf(stderr, "--logits-stride must be supplied only once\n"); exit_now = true; return 2; }
            if (!strata::program::logits_selection::parse_stride(next("--logits-stride"), o.logits_stride)) {
                std::fprintf(stderr, "--logits-stride requires a positive decimal int64\n"); exit_now = true; return 2;
            }
            have_logits_stride = true;
        }
        else if (a == "--dump-residual") o.dump_residual = next("--dump-residual");
        else if (a == "--dump-mixed") o.dump_mixed = next("--dump-mixed");
        else if (a == "--dump-layers") o.dump_layers = next("--dump-layers");
        else if (a == "--dump-halves") o.dump_halves = next("--dump-halves");
        else if (a == "--dump-routing") o.dump_routing = next("--dump-routing");
        else if (a == "--ple-gguf") o.ple_gguf = next("--ple-gguf");
        else if (a == "--no-ple") o.no_ple = true;
        else if (a == "--ple-io") { o.ple_io = next("--ple-io"); o.ple_io_explicit = true; }
        else if (a == "--ple-row-cache") o.ple_row_cache = std::atoll(next("--ple-row-cache"));
        else if (a == "--ple-inflight") { o.ple_inflight = std::atoi(next("--ple-inflight")); o.ple_inflight_explicit = true; }
        else if (a == "--ple-delay-us") o.ple_delay_us = std::atof(next("--ple-delay-us"));
        else if (a == "--ple-sync-submit") o.ple_sync_submit = true;
        else if (a == "--kv") { o.kv = next("--kv"); o.kv_given = true; }
        else if (a == "--kv-resident") o.kv_resident = std::atoll(next("--kv-resident"));
        else if (a == "--kv-grow") o.kv_grow = true;
        else if (a == "--no-kv-grow") o.kv_grow = false;
        else if (a == "--stream-token") o.stream_token = true;
        else if (a == "--check-logits") o.check_logits = true;
        else if (a == "--gr-fp32-activations") o.gr_fp32_activations = true;
        else if (a == "--gr-native-mmvf") o.gr_native_mmvf = true;
        else if (a == "--native-bf16") o.native_bf16 = true;
        else if (a == "--native-bf16-extra") o.native_bf16_extra = true;
        else if (a == "--native-ple-key") o.native_ple_key = true;
        else if (a == "--native-moe-combine") o.native_moe_combine = true;
        else if (a == "--native-gdn") o.native_gdn = true;
        else if (a == "--native-flash-attn-short") o.native_flash_attn_short = true;
        else if (a == "--native-qsa-indexer") o.native_qsa_indexer = true;
        else if (a == "--native-qsa") o.native_qsa = true;
        else if (a == "--native-rope") o.native_rope = true;
        else if (a == "--native-ple-postops") o.native_ple_postops = true;
        else if (a == "--native-router") o.native_router = true;
        else if (a == "--cpu-oracle-q8-0") o.cpu_oracle_q8_0 = true;
        else if (a == "--native") o.native_preset = next("--native");
        else if (a == "--native-head-gguf") o.native_head_gguf = next("--native-head-gguf");
        else if (a == "--embd-gguf") o.embd_gguf = next("--embd-gguf");
        else if (a == "--native-dense-gguf") o.native_dense_gguf.push_back(next("--native-dense-gguf"));
        else if (a == "--no-capture") o.no_capture = true;
        else if (a == "--no-pool") o.no_pool = true;
        else if (a == "--sync-every-layer") o.sync_every_layer = true;
        else if (a == "--stage-timing") o.stage_timing = true;
        else if (a == "--graph-only") o.graph_only = true;
        else if (a == "--gpu-only-full") o.gpu_only_full = true;
        else if (a == "--pool-workers") o.pool_workers = std::atoi(next("--pool-workers"));
        else if (a == "--pool-tasks") {
            const char* v = next("--pool-tasks");
            char* end = nullptr;
            const long tasks = std::strtol(v, &end, 10);
            if (end == v || *end != '\0' || tasks < 0 || tasks > strata::kernels::cpu::ExpertPool::kMaxTasks) {
                std::fprintf(stderr, "strata generate: --pool-tasks expects an integer in 0..4096 (0 = automatic)\n");
                exit_now = true; return 2;
            }
            o.pool_tasks = (int) tasks;
        }
        else if (a == "--host-core") {
            o.host_core = next("--host-core");
            if (o.host_core != "first" && o.host_core != "last" && o.host_core != "sibling") {
                std::fprintf(stderr, "strata generate: unknown --host-core value '%s' (expected first, last or sibling)\n",
                             o.host_core.c_str());
                exit_now = true; return 2;
            }
        }
        else if (a == "--pool-cores") o.pool_cores = next("--pool-cores");
        else if (a == "--aux-cpus") {
            o.aux_cpus = next("--aux-cpus");
            std::string aerr;
            strata::aux_cpus::Config acfg;
            if (!strata::aux_cpus::parse_spec(o.aux_cpus, acfg, aerr)) {
                std::fprintf(stderr, "strata generate: %s\n", aerr.c_str());
                exit_now = true; return 2;
            }
        }
        else if (a == "--pool-affinity") {
            const std::string v = next("--pool-affinity");
            if (v == "auto") o.pool_affinity = strata::kernels::cpu::PoolAffinity::Auto;
            else if (v == "p-cores" || v == "pcores") o.pool_affinity = strata::kernels::cpu::PoolAffinity::PCores;
            else if (v == "all") o.pool_affinity = strata::kernels::cpu::PoolAffinity::All;
            else if (v == "measure") o.pool_measure = true;
            else {
                std::fprintf(stderr, "strata generate: unknown --pool-affinity value '%s' (expected auto, p-cores, all or measure)\n", v.c_str());
                exit_now = true; return 2;
            }
        }
        else if (a == "--no-host-worker") o.no_host_worker = true;
        else if (a == "--no-ple-prefetch") o.no_ple_prefetch = true;
        else if (a == "--coupled-draft") o.coupled_draft = true;
        else if (a == "--no-coupled-draft") o.coupled_draft = false;
        else if (a == "--spec-long-ctx") o.spec_long_ctx = std::max<int64_t>(0, std::atoll(next("--spec-long-ctx")));   // (in this first chain: the second one is at MSVC's C1061 limit)
        else parsed = false;
        // The chain continues here in a second statement: one chain of 120+ `else if` passed MSVC's limit of 128
        // nested blocks (C1061).  The order of the tests and what each does are unchanged.
        if (!parsed) {
        parsed = true;
        if (a == "--expert-cache") {
            const std::string v = next("--expert-cache");
            o.expert_cache = (v == "auto") ? -1 : std::atoi(v.c_str());
        }
        else if (a == "--expert-cache-device1" || a == "--expert-cache-device2" || a == "--expert-cache-device3") {
            const size_t r = (size_t) (a.back() - '1');
            const std::string v = next(a.c_str());
            o.expert_cache_remote_auto[r] = v == "auto";
            o.expert_cache_remote[r] = v == "auto" ? std::numeric_limits<int>::max() : std::atoi(v.c_str());
        }
        else if (a == "--remote-expert-opt") o.remote_expert_opt = true;
        else if (a == "--expert-cache-remote-placement")
            o.expert_cache_remote_placement = next("--expert-cache-remote-placement");
        else if (a == "--vram-reserve-mib") { o.vram_reserve_mib = std::atoi(next("--vram-reserve-mib")); o.vram_reserve_given = true; }
        else if (a == "--vram-reserve-later-mib")
            o.vram_reserve_later_mib = std::atoi(next("--vram-reserve-later-mib"));
        else if (a == "--prefill") {
            const std::string v = next("--prefill");
            o.prefill_auto = v == "auto" || v.rfind("auto:", 0) == 0;
            // #282: auto:N (N = 16384 or 32768) or STRATA_PREFILL_AUTO_MAX lets auto take chunks above 8192
            const char* env_max = ::strata::program::RuntimeConfig::value("STRATA_PREFILL_AUTO_MAX");
            const long long want_max = v.rfind("auto:", 0) == 0 ? std::atoll(v.c_str() + 5)
                                     : (o.prefill_auto && env_max != nullptr ? std::atoll(env_max) : 8192);
            o.prefill_auto_max = want_max >= 32768 ? 32768 : want_max >= 16384 ? 16384 : 8192;
            o.prefill_chunk = o.prefill_auto ? o.prefill_auto_max : std::atoll(v.c_str());
            o.configured_chunk = o.prefill_auto ? 0 : o.prefill_chunk;
            {   // #1630: Windows HIP, RX 7900 XTX: a first long prompt at 8192-token chunks charged ~70 GB of commit and
                // killed the engine; 7500 and below were flat.  A bare auto stops at 6144; a chunk the user names stays.
                constexpr bool win_hip = false;
                const bool bare_auto = v == "auto" && !(o.prefill_auto && env_max != nullptr);
                o.prefill_auto_bare = bare_auto && o.prefill_auto;
                o.prefill_auto_cap = strata::platform::host_limits::auto_chunk_cap(win_hip, bare_auto && o.prefill_auto);
                if (o.prefill_auto_cap > 0) o.prefill_chunk = std::min(o.prefill_chunk, o.prefill_auto_cap);
                if (strata::platform::host_limits::warn_user_chunk(win_hip, bare_auto, o.prefill_chunk))
                    o.prefill_cap_warn = v;   // printed once the device is known (gfx1151 does not print it)
            }
            // #2743: the prompt path launches kernels with one grid row per token of the chunk (the token embedding,
            // the GDN q/k norm), and a grid's y is at most 65535.  --prefill 65536 read prompts up to 65536 tokens and
            // stopped the engine at the first longer one ("iq_embed_rows: invalid argument").  auto stays at 32768.
            constexpr int64_t kMaxChunk = 65280;   // the largest multiple of 256 under that limit
            if (o.prefill_chunk > kMaxChunk) {
                std::fprintf(stderr, "strata: --prefill %s: a prompt chunk is at most %lld tokens (one grid row per token, "
                                     "#2743); using %lld\n", v.c_str(), (long long) kMaxChunk, (long long) kMaxChunk);
                o.prefill_chunk = kMaxChunk;
            }
        }
        else if (a == "--prefill-pipe") o.prefill_pipe = std::max(0.0, std::atof(next("--prefill-pipe")));
        else if (a == "--no-split-rows") o.no_split_rows = true;
        else if (a == "--no-prefill-borrow") o.no_prefill_borrow = true;
        else if (a == "--vram-elastic") o.vram_elastic = true;
        else if (a == "--vram-segment-mib") o.vram_segment_mib = std::atoll(next("--vram-segment-mib"));
        else if (a == "--prefill-until") o.prefill_until = std::atoll(next("--prefill-until"));
        else if (a == "--dump-final-r") o.dump_final_r = next("--dump-final-r");
        else if (a == "--spec") o.spec = std::atoi(next("--spec"));
        else if (a == "--batch") o.batch = std::atoi(next("--batch"));
        else if (a == "--slots") o.batch = std::atoi(next("--slots"));   // the same as --batch
        else if (a == "--trim-stage-weights") { o.trim_stage_weights = true; o.trim_stage_flag = 1; }
        else if (a == "--batch-groups") {
            const char* bgv = next("--batch-groups");
            o.batch_groups_set = true;
            if (std::strcmp(bgv, "auto") == 0) o.batch_groups_auto = true;
            else o.batch_groups = std::atoi(bgv);
        }
        else if (a == "--batch-mtp") o.batch_mtp = true;
        else if (a == "--spec-oracle") o.spec_oracle = next("--spec-oracle");
        else if (a == "--spec-corrupt") o.spec_corrupt = std::atoi(next("--spec-corrupt"));
        else if (a == "--spec-follow") o.spec_follow = next("--spec-follow");
        else if (a == "--window-hashes") o.window_hashes = next("--window-hashes");
        else if (a == "--mtp") o.mtp = next("--mtp");
        else if (a == "--mtp-window") { o.mtp_window = std::atoll(next("--mtp-window")); o.mtp_window_given = true; }
        else if (a == "--pcie-frac") o.pcie_frac = std::atof(next("--pcie-frac"));
        else if (a == "--cpu-experts") o.cpu_experts = next("--cpu-experts");
        else if (a == "--deterministic") { /* read in main(): g_deterministic */ }
        else if (a == "--adapt-every") { o.adapt_every = std::atoi(next("--adapt-every")); o.adapt_every_given = true; }
        else if (a == "--adapt-decay") { o.adapt_decay = strata::program::adapt_decay_checked(std::atof(next("--adapt-decay"))); o.adapt_decay_given = true; }   // #1284: outside 0..1 -> 0.7, said
        else if (a == "--adapt-min-gain") o.adapt_min_gain = (float) std::atof(next("--adapt-min-gain"));
        else if (a == "--adapt-async") { o.adapt_async = std::atoi(next("--adapt-async")) != 0 ? 1 : 0; o.adapt_async_given = o.adapt_async; }
        else if (a == "--spec-min-p") o.spec_min_p = std::atof(next("--spec-min-p"));
        else if (a == "--stop-eos") o.stop_eos = true;
        else if (a == "--spec-split") o.spec_split = true;
        else if (a == "--layer-split") o.layer_split = next("--layer-split");
        else if (a == "--split-device") o.split_device = next("--split-device");
        else if (a == "--split-skip-if-fits") o.split_skip_if_fits = true;
        else if (a == "--pcie-mode") o.pcie_mode = next("--pcie-mode");
        else if (a == "--serve") { o.serve = true; strata::core::set_serve_error_line(true); }   // #6054: a check that fails ends at once, with an ERR line
        else if (a == "--vision") o.vision = true;
        else if (a == "--session-save-reclaim") o.session_save_reclaim = true;
        else if (a == "--prompt-cache") o.prompt_cache = std::max(0, std::atoi(next("--prompt-cache")));
        else if (a == "--conversation-cache-swap-block-mib") {
            const std::string value = next(a.c_str());
            if (value == "-h" || (value.size() >= 2 && value[0] == '-' && value[1] == '-')) {
                std::fprintf(stderr, "%s needs a value\n", a.c_str());
                exit_now = true; return 2;
            }
            if (!strata::core::parse_conversation_cache_swap_block_mib(value, o.conversation_cache_swap_block_mib)) {
                std::fprintf(stderr, "%s needs a decimal integer in [0, 256]\n", a.c_str());
                exit_now = true; return 2;
            }
        }
        else if (a == "--conversation-cache-mib" || a == "--conversation-cache-slots" ||
                 a == "--conversation-cache-min-free-mib" || a == "--conversation-cache-min-tokens" ||
                 a == "--conversation-cache-park-gain" || a == "--conversation-spill-mib" ||
                 a == "--conversation-cache-rewind-keep" || a == "--conversation-spill-idle-s" ||
                 a == "--session-min-free-mib" || a == "--memory-limit-mib") {
            const std::string value = next(a.c_str());
            int64_t number = 0;
            const auto result = std::from_chars(value.data(), value.data() + value.size(), number);
            const int64_t limit = (a == "--conversation-cache-slots" || a == "--conversation-cache-min-tokens" ||
                                   a == "--conversation-cache-park-gain" || a == "--conversation-cache-rewind-keep" ||
                                   a == "--conversation-spill-idle-s")
                                      ? INT32_MAX : INT64_MAX / (1024 * 1024);
            if (result.ec != std::errc{} || result.ptr != value.data() + value.size() || number < 0 || number > limit) {
                std::fprintf(stderr, "%s needs a nonnegative integer within range\n", a.c_str());
                exit_now = true; return 2;
            }
            if (a == "--conversation-cache-mib") o.conversation_cache_mib = number;
            else if (a == "--conversation-cache-min-free-mib") o.conversation_cache_min_free_mib = number;
            else if (a == "--conversation-cache-min-tokens") o.conversation_cache_min_tokens = number;
            else if (a == "--conversation-cache-park-gain") o.conversation_cache_park_gain = number;
            else if (a == "--conversation-cache-rewind-keep") o.conversation_cache_rewind_keep = number;
            else if (a == "--session-min-free-mib") o.session_min_free_mib = number;
            else if (a == "--conversation-spill-mib") o.conversation_spill_mib = number;
            else if (a == "--conversation-spill-idle-s") o.conversation_spill_idle_s = number;
            else if (a == "--memory-limit-mib") o.memory_limit_mib = number;
            else o.conversation_cache_slots = (int) number;
        }
        else if (a == "--conversation-spill-persist") o.conversation_spill_persist = true;
        else if (a == "--conversation-spill-dir") o.conversation_spill_dir = next("--conversation-spill-dir");
        else if (a == "--prompt-cache-tail") o.prompt_cache_tail = true;
        else if (a == "--prompt-cache-spread") o.prompt_cache_spread = true;
        else if (a == "--prompt-cache-every") o.prompt_cache_every = std::max(0LL, std::atoll(next("--prompt-cache-every")));
        else if (a == "--prompt-cache-root") o.prompt_cache_root = std::max(0LL, std::atoll(next("--prompt-cache-root")));
        else if (a == "--turn-token") o.turn_token = std::atoll(next("--turn-token"));
        else if (a == "--tail-role-token") o.tail_role_token = std::atoll(next("--tail-role-token"));
        else if (a == "--short-read") { o.short_read = std::max(0LL, std::atoll(next("--short-read"))); o.short_read_set = true; }
        else if (a == "--prefill-yield-tokens") o.prefill_yield_tokens = std::max(0LL, std::atoll(next("--prefill-yield-tokens")));
        else if (a == "--prefill-head-alias") o.prefill_head_alias = true;
        else if (a == "--pipeline-windows") o.pipeline_windows = std::max(0, std::min(2, std::atoi(next("--pipeline-windows"))));
        else if (a == "--no-trim-stage-weights") { o.trim_stage_weights = false; o.trim_stage_flag = 0; }
        else parsed = false;
        }
        // Third chain segment to stay well below MSVC's 128 nested-block limit (C1061).
        if (!parsed) {
        if (a == "--suffix-draft") o.suffix_draft = std::max(0, std::atoi(next("--suffix-draft")));
        else if (a == "--mtp-max-t") { o.mtp_max_t = std::max(0, std::atoi(next("--mtp-max-t"))); o.mtp_max_t_set = true; }
        else if (a == "--lookup-max-t") o.lookup_max_t = std::max(0, std::atoi(next("--lookup-max-t")));
        else if (a == "--lookup-sizes") o.lookup_sizes = next("--lookup-sizes");
        else if (a == "--lookup-chain") o.lookup_chain = std::clamp(std::atoi(next("--lookup-chain")), 0, 7);
        else if (a == "--lookup-chain-min") o.lookup_chain_min = std::max(3, std::atoi(next("--lookup-chain-min")));
        else if (a == "--mtp-hnorm") {
            const std::string v = next("--mtp-hnorm");
            if (v != "pooled" && v != "stream") {
                std::fprintf(stderr, "strata generate: --mtp-hnorm takes pooled or stream\n");
                exit_now = true; return 2;
            }
            o.mtp_hnorm_stream = v == "stream";
        }
        else if (a == "--mtp-q4") {
            o.mtp_q4 = next("--mtp-q4");
            if (o.mtp_q4 != "all" && o.mtp_q4 != "proj" && o.mtp_q4 != "head") {
                std::fprintf(stderr, "strata generate: --mtp-q4 takes all, proj or head\n");
                exit_now = true; return 2;
            }
        }
        else if (a == "--mtp-draft-vocab") o.mtp_draft_vocab = next("--mtp-draft-vocab");
        else if (a == "--draft") {
            o.draft = next("--draft");
            if (o.draft == "auto") { o.draft = "dflash2"; o.draft_auto = true; }
            if (o.draft != "dflash2" && o.draft != "mtp") {
                std::fprintf(stderr, "strata generate: --draft takes mtp, dflash2 or auto\n");
                std::exit(2);
            }
        }
        else if (a == "--draft-rule") o.draft_rule = next("--draft-rule");
        else if (a == "--draft-mtp-spec") { o.draft_mtp_spec = std::max(2, std::atoi(next("--draft-mtp-spec"))); o.draft_mtp_spec_set = true; }
        else if (a == "--draft-mtp-min-p") o.draft_mtp_min_p = std::clamp(std::atof(next("--draft-mtp-min-p")), 0.0, 1.0);
        else if (a == "--draft-model") o.draft_model = next("--draft-model");
        else if (a == "--draft-tap") {
            const std::string v = next("--draft-tap");
            o.draft_tap_explicit = true;
            if (v == "block-input" || v == "block_input" || v == "block") o.draft_tap_block = true;
            else if (v != "output") {
                std::fprintf(stderr, "strata generate: --draft-tap takes output or block-input\n");
                exit_now = true; return 2;
            }
        }
        else if (a == "--draft-fallback") {
            o.draft_fallback = next("--draft-fallback");
            if (o.draft_fallback != "mtp" && o.draft_fallback != "none") {
                std::fprintf(stderr, "strata generate: --draft-fallback takes mtp or none\n");
                std::exit(2);
            }
        }
        else if (a == "--draft-conf") { o.draft_conf = std::clamp(std::atof(next("--draft-conf")), 0.0, 1.0); o.draft_conf_set = true; }
        else if (a == "--draft-cap") o.draft_cap = std::max(0, std::atoi(next("--draft-cap")));
        else if (a == "--control-vector") o.cvec_files.push_back({next("--control-vector"), 1.0f});
        else if (a == "--control-vector-scaled") {
            // FILE:SCALE, comma-separated; the LAST colon splits, so a Windows path (C:\...) keeps its drive
            std::stringstream list(next("--control-vector-scaled"));
            std::string item;
            while (std::getline(list, item, ',')) {
                const size_t colon = item.rfind(':');
                char* end = nullptr;
                const float sc = colon == std::string::npos ? 0.0f : std::strtof(item.c_str() + colon + 1, &end);
                if (colon == std::string::npos || colon == 0 || end == item.c_str() + colon + 1 || *end != '\0') {
                    std::fprintf(stderr, "--control-vector-scaled: expected FILE:SCALE, got '%s'\n", item.c_str());
                    exit_now = true; return 2;
                }
                o.cvec_files.push_back({item.substr(0, colon), sc});
            }
        }
        else if (a == "--control-vector-layer-range") {
            o.cvec_first = std::atoi(next("--control-vector-layer-range"));
            o.cvec_last = std::atoi(next("--control-vector-layer-range"));
        }
        else if (a == "--cvec-mode") {
            const std::string m = next("--cvec-mode");
            if (m == "project") o.cvec_mode = 0;
            else if (m == "add") o.cvec_mode = 1;
            else { std::fprintf(stderr, "--cvec-mode: add or project, got '%s'\n", m.c_str()); exit_now = true; return 2; }
        }
        else if (a == "--cvec-dir") {
            const std::string d = next("--cvec-dir");
            if (d == "per-layer") o.cvec_single = -1;
            else if (d.rfind("single:", 0) == 0) o.cvec_single = std::atoi(d.c_str() + 7);
            else { std::fprintf(stderr, "--cvec-dir: per-layer or single:L, got '%s'\n", d.c_str()); exit_now = true; return 2; }
        }
        else if (a == "--loop-adapter") o.loop_adapter = next("--loop-adapter");
        else if (a == "--loop-passes") o.loop_passes = std::atoi(next("--loop-passes"));
        else if (a == "--loop-coda") o.loop_coda = next("--loop-coda");
        else if (a == "--loop-cd-omega") o.loop_cd_omega = std::strtof(next("--loop-cd-omega"), nullptr);
        else if (a == "--loop-cd-thinking") o.loop_cd_thinking = true;
        else if (a == "--loop-cd-think-ids") {
            o.loop_cd_think_start = (int32_t) std::atoi(next("--loop-cd-think-ids"));
            o.loop_cd_think_end = (int32_t) std::atoi(next("--loop-cd-think-ids"));
            o.loop_cd_thinking = true;
        }
        else if (a == "--no-spec-split") o.spec_split = false;
        else if (a == "--eos-ids") {
            std::string e;
            if (!parse_i64_list(next("--eos-ids"), o.eos_ids, e)) { std::fprintf(stderr, "--eos-ids: %s\n", e.c_str()); exit_now = true; return 2; }
            o.stop_eos = true;
        }
        else if (a == "--adapt-swaps") { o.adapt_swaps = std::atoi(next("--adapt-swaps")); o.adapt_swaps_given = true; }
        else if (a == "--expert-cache-cpu-order") o.expert_cache_cpu_order = true;
        else if (a == "--expert-cache-per-layer") o.expert_cache_per_layer = true;
        else if (a == "--peer-device") o.peer_device = std::atoi(next("--peer-device"));
        else if (a == "--peer-reserve-mib") o.peer_reserve_mib = std::atoi(next("--peer-reserve-mib"));
        else if (a == "--peer-slots") o.peer_slots = std::atoll(next("--peer-slots"));
        else if (a == "--peer-adapt-swaps") o.peer_adapt_swaps = std::atoi(next("--peer-adapt-swaps"));
        else if (a == "--peer-prefill-rows") o.peer_prefill_rows = std::atoll(next("--peer-prefill-rows"));
        else if (a == "--no-hit-poke") o.no_hit_poke = true;
        else if (a == "--expert-profile") o.expert_profile = next("--expert-profile");
        else if (a == "--expert-profile-save") o.expert_profile_save = next("--expert-profile-save");
        else if (a == "--draft-costs") o.draft_costs = next("--draft-costs");
        else if (a == "--draft-costs-key") o.draft_costs_key = next("--draft-costs-key");
        else if (a == "--expert-profile-save-every")
            o.expert_profile_save_min = std::atof(next("--expert-profile-save-every"));
        else if (a == "--gpu-stages") o.gpu_stages = true;
        else if (a == "--mmap-experts") o.mmap_experts = true;
        else if (a == "--shared-expert-arena") o.shared_expert_arena = next("--shared-expert-arena");
        else if (a == "--resident-cpu-experts") o.resident_cpu_experts = o.resident_cpu_explicit = true;
        else if (a == "--resident-experts") {
            o.mmap_experts = o.resident_cpu_experts = o.resident_pin = o.resident_soft = true;
            o.resident_headroom = 4ull << 30;
            // A/B arms: STRATA_RESIDENT_PIN=0 keeps the copy pageable (the --resident-cpu-experts form);
            // STRATA_RESIDENT_HEADROOM_GIB=N leaves N GiB of the available RAM free instead of 4
            o.resident_pin = strata::core::resident_pin_from_env(::strata::program::RuntimeConfig::value("STRATA_RESIDENT_PIN"));
            if (const char* v = ::strata::program::RuntimeConfig::value("STRATA_RESIDENT_HEADROOM_GIB"); v != nullptr && std::atof(v) >= 0.0)
                o.resident_headroom = (uint64_t) (std::atof(v) * 1073741824.0);
        }
        else if (a == "--ram-keep-gib") {
            const double gib = std::atof(next("--ram-keep-gib"));
            if (!(gib >= 0.0)) { std::fprintf(stderr, "strata generate: --ram-keep-gib needs N >= 0\n"); exit_now = true; return 2; }
            o.ram_keep = strata::core::ram_keep_from_gib(gib);
            ram_keep_by_flag = true;
        }
        else if (a == "--ssd-experts") {
            o.ssd_experts = true;
            o.mmap_experts = true;
            o.resident_cpu_experts = o.resident_pin = o.resident_soft = false;
            o.resident_budget = 0;
        }
        else if (a == "--resident-budget-gib" || a == "--ram-experts-gb") {
            const double gib = std::atof(next(a.c_str()));
            if (!(gib >= 0.0)) { std::fprintf(stderr, "strata generate: %s needs N >= 0\n", a.c_str()); exit_now = true; return 2; }
            if (gib == 0.0) {
                o.ssd_experts = true;
                o.mmap_experts = true;
                o.resident_cpu_experts = o.resident_pin = o.resident_soft = false;
                o.resident_budget = 0;
            } else {
                o.resident_budget = (uint64_t) (gib * 1073741824.0);
                o.mmap_experts = o.resident_cpu_experts = true;
                o.resident_pin = strata::core::resident_pin_from_env(::strata::program::RuntimeConfig::value("STRATA_RESIDENT_PIN"));
                o.resident_headroom = 4ull << 30;
                if (const char* v = ::strata::program::RuntimeConfig::value("STRATA_RESIDENT_HEADROOM_GIB"); v != nullptr && std::atof(v) >= 0.0)
                    o.resident_headroom = (uint64_t) (std::atof(v) * 1073741824.0);
            }
        }
        else if (a == "--stats") o.stats = true;
        else if (a == "--shared-late") o.shared_late = true;
        else if (a == "--keep-canonical") o.keep_canonical = true;
        else if (a == "--no-token-graph") o.no_token_graph = true;
        else if (a == "--no-fused-gr") o.no_fused_gr = true;
        else if (a == "--no-fast-attn") o.no_fast_attn = true;
        else if (a == "--no-publish-kernel") o.no_publish_kernel = true;
        else if (a == "--no-fused-gdn") o.no_fused_gdn = true;
        else if (a == "--no-fast-select") o.no_fast_select = true;
        else {
            // An unknown flag is an ERROR and not a warning: a typo'd `--max-neww` that silently generated 16
            // tokens would look like a working run.
            std::fprintf(stderr, "unknown argument: %s\n", a.c_str());
            usage();
            exit_now = true; return 2;
        }
        }
    }
    {   // --ram-keep-gib W (or STRATA_RAM_KEEP_GIB, for a program that cannot pass the flag; the flag wins): the RAM to leave free.  It also
        // raises the headroom of the explicit RAM modes (--resident-budget-gib, --resident-experts) to at least W, unless
        // STRATA_RESIDENT_HEADROOM_GIB is set (that value wins).
        if (!ram_keep_by_flag)
            if (const char* v = ::strata::program::RuntimeConfig::value("STRATA_RAM_KEEP_GIB"); v != nullptr && v[0] != '\0' && std::atof(v) > 0.0)
                o.ram_keep = strata::core::ram_keep_from_gib(std::atof(v));
        const char* hv = ::strata::program::RuntimeConfig::value("STRATA_RESIDENT_HEADROOM_GIB");
        if (o.ram_keep > 0 && !(hv != nullptr && std::atof(hv) >= 0.0) && o.resident_headroom < o.ram_keep)
            o.resident_headroom = o.ram_keep;
    }
    return 0;
}

int resolve_generate_device_policy(Options& o) {
    // Structured device order and scheduler (docs/MULTI_DEVICE_ARCHITECTURE.md section 6): parse and validate
    // --device-order / --scheduler, print the resolved intent, and map the order onto the legacy role names for
    // the paths the engine implements today.  --device-order wins over --device-policy.
    if (!o.device_order.empty() || !o.scheduler.empty() || !o.device_budget.empty()) {
        strata::core::DevicePolicySpec spec;
        std::string perr;
        if (!strata::core::parse_device_policy_spec(o.device_order, o.scheduler, spec, perr)) {
            std::fprintf(stderr, "strata generate: %s\n", perr.c_str());
            return 2;
        }
        if (!o.device_budget.empty() && !spec.order_flag) {
            std::fprintf(stderr, "strata generate: --device-budget needs --device-order\n");
            return 2;
        }
        std::vector<uint64_t> budgets;
        if (!strata::core::parse_device_budgets(o.device_budget, spec.device_order, budgets, perr)) {
            std::fprintf(stderr, "strata generate: --device-budget: %s\n", perr.c_str());
            return 2;
        }
        if (spec.order_flag && !o.device_policy.empty())
            std::fprintf(stderr, "strata generate: --device-order overrides --device-policy %s\n", o.device_policy.c_str());
        std::fprintf(stderr, "strata generate: device order:");
        if (spec.device_order.empty()) std::fprintf(stderr, " auto");
        else for (const std::string& d : spec.device_order) std::fprintf(stderr, " %s", d.c_str());
        std::fprintf(stderr, ", scheduler=%s\n", spec.scheduler.c_str());
        setenv("STRATA_SCHEDULER", spec.scheduler.c_str(), 1);
        if (spec.order_flag) {
            // 通用设备列表解析：按 ACE 运行时实际暴露的设备能力匹配 cuda:N / hip:N / cpu，
            // 把用户列表与容量上限转换为优先级设备拓扑；不再假定编译期 hot 设备是某一种后端。
            const std::vector<strata::rt::DeviceCapability> caps = strata::rt::device_capabilities();
            auto kind_matches = [](strata::core::DeviceKind k, int ace_type) {
                switch (k) {
                case strata::core::DeviceKind::Cpu: return ace_type == ACE_DEVICE_CPU;
                case strata::core::DeviceKind::Cuda: return ace_type == ACE_DEVICE_CUDA;
                case strata::core::DeviceKind::Hip: return ace_type == ACE_DEVICE_HIP;
                case strata::core::DeviceKind::Metal: return ace_type == ACE_DEVICE_METAL;
                case strata::core::DeviceKind::Sycl: return ace_type == ACE_DEVICE_OPENCL;
                default: return false;
                }
            };
            std::vector<int> resolved(spec.device_order.size(), -1);
            std::vector<strata::core::DeviceRef> refs(spec.device_order.size());
            for (size_t i = 0; i < spec.device_order.size(); ++i) {
                strata::core::DeviceRef r;
                if (!strata::core::parse_device_ref(spec.device_order[i], r, perr)) {
                    std::fprintf(stderr, "strata generate: %s\n", perr.c_str());
                    return 2;
                }
                refs[i] = r;
                int per_kind = 0;
                for (const auto& cap : caps) {
                    if (!kind_matches(r.kind, cap.ace_type)) continue;
                    if (per_kind == r.ordinal) { resolved[i] = cap.ordinal; break; }
                    ++per_kind;
                }
                if (resolved[i] < 0) {
                    std::fprintf(stderr, "strata generate: --device-order: device %s is not exposed by ACE runtime (visible:",
                                 spec.device_order[i].c_str());
                    for (const auto& cap : caps)
                        std::fprintf(stderr, " [%d]%s/%s", cap.ordinal, cap.name, cap.is_cpu ? "cpu" : cap.arch);
                    std::fprintf(stderr, ")\n");
                    return 2;
                }
            }
            const auto first_kind = refs[0].kind;
            if (first_kind == strata::core::DeviceKind::Cpu) {
                std::fprintf(stderr, "strata generate: --device-order: first device must be an accelerator (model layers cannot run on CPU-only primary yet)\n");
                return 2;
            }
            bool has_peer = false, has_cpu = false;
            size_t peer_i = 0, cpu_i = 0;
            strata::core::DeviceKind peer_kind = strata::core::DeviceKind::Unknown;
            for (size_t i = 1; i < refs.size(); ++i) {
                if (refs[i].kind == strata::core::DeviceKind::Cpu) {
                    if (i + 1 != refs.size()) {
                        std::fprintf(stderr, "strata generate: --device-order: cpu must be the last device\n");
                        return 2;
                    }
                    has_cpu = true; cpu_i = i;
                } else {
                    if (has_peer) {
                        std::fprintf(stderr, "strata generate: --device-order: only one cold accelerator tier is supported in this build (put cpu last)\n");
                        return 2;
                    }
                    if (resolved[i] == resolved[0]) {
                        std::fprintf(stderr, "strata generate: --device-order: cold device %s equals the hot device\n", spec.device_order[i].c_str());
                        return 2;
                    }
                    has_peer = true; peer_i = i; peer_kind = refs[i].kind;
                }
            }
            if (!has_peer && !has_cpu) {
                std::fprintf(stderr, "strata generate: --device-order needs a cold device after the hot device (peer or cpu)\n");
                return 2;
            }
            auto kind_name = [](strata::core::DeviceKind k) -> std::string {
                return k == strata::core::DeviceKind::Cuda ? "cuda" :
                       k == strata::core::DeviceKind::Hip ? "hip" :
                       k == strata::core::DeviceKind::Metal ? "metal" :
                       k == strata::core::DeviceKind::Sycl ? "sycl" : "cpu";
            };
            const std::string hot_name = kind_name(first_kind);
            const std::string cold_name = has_peer ? kind_name(peer_kind) : "cpu";
            // 用户设备列表的第一个设备即主计算设备；把运行时全局序号写入 PRIMARY_DEVICE。
            setenv("STRATA_PRIMARY_DEVICE", std::to_string(resolved[0]).c_str(), 1);
            ::strata::program::RuntimeConfig::set_default("STRATA_PRIMARY_DEVICE", std::to_string(resolved[0]).c_str());
            o.device_policy = hot_name + "-" + cold_name;
            // 冷加速器由本进程 ACE 运行时直接调度（MoE 模块 PeerExpertTier 冷专家层 + 设备 PLE），不再走 helper 子进程。
            o.peer_device = has_peer ? resolved[peer_i] : -1;
            o.order_peer_inprocess = has_peer;
            if (budgets[0] > 0) o.hot_expert_budget_bytes = budgets[0];
            if (has_peer && budgets[peer_i] > 0) o.hip_budget_bytes = budgets[peer_i];
            if (has_cpu && budgets[cpu_i] > 0) setenv("STRATA_CPU_BUDGET_BYTES", std::to_string(budgets[cpu_i]).c_str(), 1);
            if (o.ple_device.empty()) o.ple_auto = true;
            std::fprintf(stderr, "strata generate: device plan: hot=%s=%s (runtime#%d, budget=%llu B), cold=%s%s%s, ple=%s\n",
                         spec.device_order[0].c_str(), hot_name.c_str(), resolved[0],
                         (unsigned long long) o.hot_expert_budget_bytes,
                         has_peer ? spec.device_order[peer_i].c_str() : "cpu",
                         has_peer && o.hip_budget_bytes > 0 ? " (budget " : "",
                         has_peer && o.hip_budget_bytes > 0 ? (std::to_string(o.hip_budget_bytes) + " B)").c_str() : "",
                         o.ple_auto ? "auto" : (o.ple_device.empty() ? "auto" : o.ple_device.c_str()));
            for (size_t i = 0; i < caps.size(); ++i) {
                const auto& c = caps[i];
                if (std::find(resolved.begin(), resolved.end(), c.ordinal) == resolved.end()) continue;
                std::fprintf(stderr, "  device[%d] %s (%s %s) mem=%.2f GiB compute=%.2f bandwidth=%.2f\n",
                             c.ordinal, c.name, c.vendor, c.arch,
                             (double) c.total_memory / (1024.0 * 1024.0 * 1024.0),
                             c.compute_score, c.bandwidth_score);
            }
        }
    }
    // Device-role policy (mechanism, not a fixed preset): hot / cold / PLE roles.  A name is
    // HOT-COLD[-PLE] (cuda-cpu, cuda-ram, cuda-hip, hip-cpu, hip-ram, hip-cuda, cuda-ram-hip, ...).
    // --cold-device and --ple-device override individual roles.  The existing flags stay the switch
    // for each role; STRATA_DEVICE_POLICY is the same as --device-policy.
    {
        std::string pol = o.device_policy;
        if (pol.empty()) if (const char* ev = std::getenv("STRATA_DEVICE_POLICY")) pol = ev;
        if (!pol.empty() || !o.cold_device.empty() || !o.ple_device.empty()) {
            auto policy_env = [](const char* n, const char* v, bool overwrite) {
                setenv(n, v, overwrite ? 1 : 0);
            };
            std::string hot = "hip";
            if (!pol.empty()) {
                const size_t dash = pol.find_first_of("-:,");
                const std::string h = pol.substr(0, dash == std::string::npos ? pol.size() : dash);
                if (h == "cuda" || h == "hip" || h == "metal" || h == "sycl") hot = h;
            } else if (const auto caps0 = strata::rt::device_capabilities(); !caps0.empty()) {
                const auto& c0 = caps0[0];
                if (c0.ace_type == ACE_DEVICE_CUDA) hot = "cuda";
                else if (c0.ace_type == ACE_DEVICE_HIP) hot = "hip";
            }
            std::string cold, ple;
            if (!pol.empty()) {
                for (char& c : pol) if (c == ':' || c == ',') c = '-';
                std::vector<std::string> parts;
                size_t at = 0;
                while (at <= pol.size()) {
                    const size_t nx = pol.find('-', at);
                    parts.push_back(pol.substr(at, nx == std::string::npos ? std::string::npos : nx - at));
                    if (nx == std::string::npos) break;
                    at = nx + 1;
                }
                if (parts.size() < 2 || parts.size() > 3 || parts[0].empty() || parts[1].empty()) {
                    std::fprintf(stderr, "strata generate: --device-policy %s: use HOT-COLD[-PLE], e.g. cuda-cpu, cuda-ram, cuda-hip, hip-cpu\n", pol.c_str());
                    return 2;
                }
                if (parts[0] != hot) {
                    std::fprintf(stderr, "strata generate: --device-policy %s: hot device %s does not match this build's hot device %s\n",
                                 pol.c_str(), parts[0].c_str(), hot.c_str());
                    return 2;
                }
                cold = parts[1];
                if (parts.size() == 3) ple = parts[2];
                else ple = (cold == "ram") ? "cpu" : cold;
            }
            if (!o.cold_device.empty()) cold = o.cold_device;
            if (!o.ple_device.empty()) ple = o.ple_device;
            if (cold.empty()) cold = o.cold_device.empty() ? "cpu" : o.cold_device;
            if (ple.empty()) ple = "cpu";
            auto role = [&](std::string r) -> std::string {
                if (r == hot + "-ram") return "ram";
                if (r == hot + "-cpu") return "cpu";
                if (r == hot + "-vram") return hot;
                return r;
            };
            cold = role(cold);
            ple = role(ple);
            if (cold == hot) {
                std::fprintf(stderr, "strata generate: device policy: cold device %s is the hot device; use ram for the hot device's host RAM or cpu for the CPU pool\n", cold.c_str());
                return 2;
            }
            // --device-order 的冷加速器由本进程 ACE 运行时直接执行（MoE PeerExpertTier + 设备 PLE）。
            const bool inproc_peer = o.order_peer_inprocess && peer_on(o);
            bool ple_on_peer = (ple == (hot == "cuda" ? "hip" : "cuda"));
            if (cold == "cpu") {
                // default: cold experts and PLE on the CPU pool / CPU RAM
            } else if (cold == "ram") {
                // CUDA/RAM: the hot device computes all misses from pinned host RAM; CPU expert pool off.
                o.mmap_experts = o.resident_cpu_experts = o.resident_pin = o.resident_soft = true;
                o.resident_headroom = std::max<uint64_t>(o.resident_headroom, 4ull << 30);
                if (o.pcie_frac < 0.0) o.pcie_frac = 1.0;
                policy_env("STRATA_PREFILL_CPU_SHARE", "0", 0);
            } else if (cold == "hip" || (hot == "hip" && cold == "cuda")) {
                if (!((hot == "cuda" && cold == "hip") || (hot == "hip" && cold == "cuda"))) {
                    std::fprintf(stderr, "strata generate: device policy: cold device %s is not a peer device in this build\n", cold.c_str());
                    return 2;
                }
                if (!inproc_peer) {
                    std::fprintf(stderr, "strata generate: device policy %s: 冷加速器需要进程内 peer；请使用 --device-order 指定设备顺序（如 --device-order cuda:0,hip:0,cpu），helper 子进程方案已移除\n", hot.c_str());
                    return 2;
                }
                // 同一进程内 ACE 运行时同时持有两个后端设备：主设备保留热专家缓存，冷设备由
                // PeerExpertTier 直接通过 ACE MoE 模块内核执行，无需共享内存协议。
                o.mmap_experts = true;
                o.resident_cpu_experts = o.resident_pin = o.resident_soft = false;
                policy_env("STRATA_PREFILL_CPU_SHARE", "0", 0);
                policy_env("STRATA_DISJOINT_ADAPT", "1", 0);
            } else if (cold == "cuda") {
                std::fprintf(stderr, "strata generate: device policy: cold device cuda needs a HIP build (this build's hot device is cuda); use a HIP build for hip+cuda\n");
                return 2;
            } else {
                std::fprintf(stderr, "strata generate: unknown cold device %.32s (use cpu, ram or hip)\n", cold.c_str());
                return 2;
            }
            if (ple == "cpu") {
                // existing local PLE table and CPU gather
            } else if (ple == "ram") {
                if (!o.ple_io_explicit) o.ple_io = "ram";
            } else if (ple == "hip" || (hot == "hip" && ple == "cuda")) {
                if (!inproc_peer) {
                    std::fprintf(stderr, "strata generate: device policy: PLE on %s 需要进程内 peer；请使用 --device-order 指定热/冷设备（helper 子进程方案已移除）\n", ple.c_str());
                    return 2;
                }
            } else if (ple == "cuda") {
                std::fprintf(stderr, "strata generate: device policy: PLE on cuda VRAM is not implemented yet; use cpu, ram or hip\n");
                return 2;
            } else {
                std::fprintf(stderr, "strata generate: unknown PLE device %.32s (use cpu, ram or hip)\n", ple.c_str());
                return 2;
            }
            if (inproc_peer && ple_on_peer && o.hip_budget_bytes > 0 && !o.ple_gguf.empty() &&
                !o.ple_device.empty() && ple == o.ple_device) {
                // 显式要求 PLE 落在冷加速器时，先用放置求解器确认其容量能容纳整张 PLE 表。
                uint64_t ple_bytes = 0;
                try {
                    strata::GgufFile pg(o.ple_gguf);
                    if (const strata::TensorInfo* t = pg.find("per_layer_token_embd.weight"))
                        ple_bytes = strata::tensor_payload_bytes(*t);
                } catch (...) {
                    ple_bytes = 0;
                }
                if (ple_bytes > 0) {
                    const strata::platform::DevicePlan plan =
                        plan_qwen4_ple(true, o.hip_budget_bytes, ple_bytes, 0, true);
                    if (plan.ple_owner != 0) {
                        std::fprintf(stderr, "strata generate: device plan places PLE on %s; cold device budget %llu B is smaller than the PLE table (%llu B); raise the budget or use --ple-device cpu\n",
                                     plan.describe().c_str(), (unsigned long long) o.hip_budget_bytes,
                                     (unsigned long long) ple_bytes);
                        return 2;
                    }
                }
            }
            std::fprintf(stderr, "strata generate: device policy hot=%s cold=%s ple=%s%s\n", hot.c_str(), cold.c_str(), ple.c_str(),
                         inproc_peer ? " (in-process peer)" : "");
        }
    }
    return 0;
}

}  // namespace strata::program::generate_detail
