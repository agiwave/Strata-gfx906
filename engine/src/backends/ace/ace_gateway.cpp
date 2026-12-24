// src/backends/ace/ace_gateway.cpp - Strata 计算后端的链接层接管桥接（策略全部在 Strata 侧）。
//
// Strata 的 HIP 内核启动在 libstrata_kernels.a 中全部收敛到单一符号 hipLaunchKernel
// （全部 <<<...>>> 不改动一行源码）。构建期给所有链接单元加
//   -Wl,--wrap=hipLaunchKernel
// 后，链接器把对该符号的引用重定向到 __wrap_hipLaunchKernel。
//
// 本文件是 Strata 自己的接入策略，agierCompute 作为通用计算框架不含任何
// hook / 网关 / 独占概念：
//   - Strata 维护「已迁移为 ACE_KERNEL 的 native_func -> ACE_KERNEL」映射表；
//   - 独占模式 (STRATA_ACE_KERNELS_ONLY=1)：只放行已登记的 ACE_KERNEL 启动，
//     未迁移的内核直接拒绝（打印 demangle 符号名），绝不执行 Strata 原有 .cu 内核；
//   - 诊断模式（默认）：统计已迁移/未迁移启动次数与 TOP 热点，输出覆盖率，
//     用于精确度量移植进度、指导逐批移植。
//
// 本文件直接编入 strata_kernels，保证每个链接 strata_kernels 的可执行文件
// 都自带 __wrap_hipLaunchKernel；不反向依赖 strata_ace，避免静态库循环依赖。
#include "ace.h"
#include "ace_runtime.h"
#include <hip/hip_runtime.h>

#include <string>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <atomic>
#include <vector>
#include <deque>
#include <algorithm>
#include <unistd.h>
#include <signal.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <elf.h>
#include <dlfcn.h>
#include <cxxabi.h>

extern "C" {
const void* strata_ace_gdn_native_func(int all_out);
ace_kernel_t strata_ace_get_gdn_step_norm_multi(void);
ace_kernel_t strata_ace_get_rdna2_f16_to_f32(void);
ace_kernel_t strata_ace_get_rdna2_bf16_to_f32(void);
ace_kernel_t strata_ace_get_swiglu_entries(void);
ace_kernel_t strata_ace_get_copy_i32(void);
ace_kernel_t strata_ace_get_quantize_q8_1(void);
ace_kernel_t strata_ace_get_quantize_q8_1_i32(void);
ace_kernel_t strata_ace_get_gate(void);
ace_kernel_t strata_ace_get_sigmoid_scale_rows_vec4(void);
ace_kernel_t strata_ace_get_broadcast(void);
ace_kernel_t strata_ace_get_post(void);
ace_kernel_t strata_ace_get_swiglu_il(void);
ace_kernel_t strata_ace_get_native_swiglu_quantize_q8_1(void);
}

#ifndef STRATA_ACE_BACKEND_DEFAULT
#define STRATA_ACE_BACKEND_DEFAULT "hip"
#endif
#ifndef STRATA_ACE_BACKEND_DIR
#define STRATA_ACE_BACKEND_DIR ""
#endif

extern "C" {
hipError_t __real_hipLaunchKernel(const void* function_address, dim3 numBlocks, dim3 dimBlocks,
                                  void** args, size_t sharedMemBytes, hipStream_t stream);
hipError_t __wrap_hipLaunchKernel(const void* function_address, dim3 numBlocks, dim3 dimBlocks,
                                  void** args, size_t sharedMemBytes, hipStream_t stream);
}

namespace {

bool g_profile = false;
bool g_kernels_only = false;
struct profile_entry_t { const void* func; std::atomic<unsigned long long> count; };
constexpr int PROFILE_CAP = 4096;
profile_entry_t g_profile_tab[PROFILE_CAP];
std::atomic<int> g_profile_used{0};

/* Strata 自有迁移表：已迁移为 ACE_KERNEL 的 native_func -> 兼容性判定。
 * 与 ACE 核心的 ace_gateway_register_kernel 同步登记，供独占门禁判定。 */
struct migrated_entry_t {
    const void* native_func;
    ace_gateway_filter_fn filter;
};
constexpr int MIGRATED_CAP = 512;
migrated_entry_t g_migrated[MIGRATED_CAP];
int g_migrated_count = 0;

std::atomic<unsigned long long> g_launches{0};
std::atomic<unsigned long long> g_migrated_launches{0};
std::atomic<unsigned long long> g_blocked_launches{0};

void* g_exe_base = nullptr;

void profile_record(const void* func) {
    g_launches.fetch_add(1, std::memory_order_relaxed);
    if (!g_profile || !func) return;
    for (int i = 0; i < g_profile_used.load(std::memory_order_relaxed); ++i) {
        if (g_profile_tab[i].func == func) {
            g_profile_tab[i].count.fetch_add(1, std::memory_order_relaxed);
            return;
        }
    }
    int slot = g_profile_used.fetch_add(1, std::memory_order_relaxed);
    if (slot < PROFILE_CAP) {
        g_profile_tab[slot].func = func;
        g_profile_tab[slot].count.store(1, std::memory_order_relaxed);
    }
}

bool is_migrated(const void* func, const size_t grid[3], const size_t block[3],
                 void** args, size_t shared_mem, void* stream) {
    if (!func) return false;
    for (int i = 0; i < g_migrated_count; ++i) {
        if (g_migrated[i].native_func == func &&
            (!g_migrated[i].filter ||
             g_migrated[i].filter(func, grid, block, args, shared_mem, stream)))
            return true;
    }
    return false;
}

/* 自身 ELF .symtab 的符号索引（内核句柄是 STT_OBJECT 的 __global__ 描述符）。
 * 缓存一份符号名字符串，供按名解析迁移目标与按地址反查热点/拒绝符号。 */
struct elf_sym_t { unsigned long long value; const char* name; };
std::deque<std::string> g_sym_strings;
std::vector<elf_sym_t> g_kernel_syms;   /* STT_OBJECT 且已定义（内核句柄） */
bool g_symtab_loaded = false;

void load_symtab() {
    if (g_symtab_loaded || !g_exe_base) return;
    g_symtab_loaded = true;
    int fd = ::open("/proc/self/exe", O_RDONLY);
    if (fd < 0) return;
    struct stat st{};
    if (::fstat(fd, &st) != 0) { ::close(fd); return; }
    void* img = ::mmap(nullptr, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (img == MAP_FAILED) return;
    const auto* eh = (const Elf64_Ehdr*)img;
    if (eh->e_shoff && eh->e_shentsize == sizeof(Elf64_Shdr)) {
        const auto* shdr = (const Elf64_Shdr*)((char*)img + eh->e_shoff);
        for (int i = 0; i < eh->e_shnum; ++i) {
            if (shdr[i].sh_type != SHT_SYMTAB) continue;
            const auto* syms = (const Elf64_Sym*)((char*)img + shdr[i].sh_offset);
            size_t nsym = shdr[i].sh_size / sizeof(Elf64_Sym);
            const char* stbl = (shdr[i].sh_link < eh->e_shnum)
                ? (const char*)img + shdr[shdr[i].sh_link].sh_offset : nullptr;
            if (!stbl) continue;
            for (size_t j = 0; j < nsym; ++j) {
                if (!syms[j].st_name || syms[j].st_shndx == SHN_UNDEF) continue;
                if (ELF64_ST_TYPE(syms[j].st_info) != STT_OBJECT) continue;
                g_sym_strings.emplace_back(stbl + syms[j].st_name);
                g_kernel_syms.push_back({syms[j].st_value, g_sym_strings.back().c_str()});
            }
        }
    }
    ::munmap(img, (size_t)st.st_size);
}

/* 按 mangled 符号名解析内核句柄地址（运行期 = 加载基址 + st_value）。
 * 新增迁移内核只需在迁移表登记符号名，无需改动任何 .cu 源码或硬编码地址。 */
const void* resolve_kernel_by_name(const char* sym) {
    if (!sym) return nullptr;
    load_symtab();
    for (const auto& e : g_kernel_syms)
        if (std::strcmp(e.name, sym) == 0)
            return (const void*)((uintptr_t)g_exe_base + e.value);
    return nullptr;
}

const char* demangle_name(const void* addr) {
    if (addr && g_exe_base) {
        load_symtab();
        unsigned long long off = (unsigned long long)((uintptr_t)addr - (uintptr_t)g_exe_base);
        for (const auto& e : g_kernel_syms)
            if (e.value == off) {
                int st = 0;
                char* dem = abi::__cxa_demangle(e.name, nullptr, nullptr, &st);
                return (st == 0 && dem) ? dem : e.name;
            }
    }
    Dl_info info;
    if (addr && dladdr(addr, &info) && info.dli_sname) {
        int st = 0;
        char* dem = abi::__cxa_demangle(info.dli_sname, nullptr, nullptr, &st);
        return (st == 0 && dem) ? dem : info.dli_sname;
    }
    return "<unknown>";
}

void coverage_dump() {
    unsigned long long total = g_launches.load();
    unsigned long long mig = g_migrated_launches.load();
    unsigned long long blk = g_blocked_launches.load();
    double pct = total ? 100.0 * (double)mig / (double)total : 0.0;
    std::fprintf(stderr, "[ACE gate] launches=%llu ace_kernel=%llu (%.2f%%) blocked=%llu "
                         "migrated_funcs=%d mode=%s\n",
                 total, mig, pct, blk, g_migrated_count,
                 g_kernels_only ? "KERNELS_ONLY" : "diagnostic");
}

void profile_dump() {
    coverage_dump();
    int n = std::min(g_profile_used.load(), PROFILE_CAP);
    std::vector<std::pair<unsigned long long, const void*>> rows;
    rows.reserve(n);
    for (int i = 0; i < n; ++i)
        rows.emplace_back(g_profile_tab[i].count.load(), g_profile_tab[i].func);
    std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    std::fprintf(stderr, "[ACE profile] distinct native kernels=%d, top by launch count "
                         "(off=file offset for nm lookup):\n", n);
    for (int i = 0; i < n && i < 80; ++i) {
        const void* p = rows[i].second;
        unsigned long long off = g_exe_base ? (unsigned long long)((uintptr_t)p - (uintptr_t)g_exe_base) : 0;
        std::fprintf(stderr, "[ACE profile] %8llu  off=0x%llx  %s\n",
                     rows[i].first, off, demangle_name(p));
    }
}

/* 已调优原生内核的零开销直通：只做一次 ACE 回调适配，不复制参数、不额外同步 */
ace_error_t gateway_native(const void* func, const size_t grid[3], const size_t block[3],
                           void** args, size_t shared_mem, void* stream) {
    hipError_t e = __real_hipLaunchKernel(
        func,
        dim3((unsigned)grid[0], (unsigned)grid[1], (unsigned)grid[2]),
        dim3((unsigned)block[0], (unsigned)block[1], (unsigned)block[2]),
        args, shared_mem, (hipStream_t)stream);
    return e == hipSuccess ? ACE_OK : ACE_ERROR_LAUNCH;
}

/* GDN 热算子兼容性判定：仅当形状与 ABI 与 ace_gdn_step_norm_multi 完全一致时放行，
 * 其余（含 groups 窗口、q8 融合输出、n_keep/t_out_begin 变体）交回原生内核。 */
int gdn_filter(const void*, const size_t grid[3], const size_t block[3],
               void** args, size_t shared_mem, void*) {
    if (grid[1] != 1 || block[0] != 128 || block[1] != 4 || block[2] != 1 || shared_mem != 0)
        return 0;
    float* state = *(float**)args[0];
    int C = *(int*)args[2];
    int h_k = *(int*)args[9];
    int h_v = *(int*)args[10];
    int n_tok = *(int*)args[11];
    const int32_t* n_keep = *(const int32_t**)args[12];
    int t_out_begin = *(int*)args[13];
    void* xq = *(void**)args[14];
    if (!state || n_keep || xq || t_out_begin != 0 || grid[0] != (size_t)h_v) return 0;
    if (h_k <= 0 || h_v <= 0 || (h_v % h_k) || n_tok < 1 || n_tok > 8) return 0;
    if (C != 2 * 128 * h_k + 128 * h_v) return 0;
    return 1;
}

void register_migrated(const void* native_func, ace_kernel_t kernel,
                       ace_dtype_t dtype, const int* arg_sizes, int nargs,
                       ace_gateway_filter_fn filter) {
    if (!native_func || !kernel) return;
    ace_error_t e = ace_gateway_register_kernel(native_func, kernel, dtype,
                                                arg_sizes, nargs, filter);
    if (e != ACE_OK) {
        if (std::getenv("STRATA_ACE_GATEWAY_DEBUG"))
            std::fprintf(stderr, "[ACE gate] register failed: %s\n", ace_error_string(e));
        return;
    }
    if (g_migrated_count < MIGRATED_CAP) {
        g_migrated[g_migrated_count].native_func = native_func;
        g_migrated[g_migrated_count].filter = filter;
        ++g_migrated_count;
    }
}

/* 迁移表条目：按 ELF mangled 符号名登记，避免改动任何 .cu 内核源码。
 * arg_sizes: >0 为按值传递的字节数，<=0 为设备指针。 */
struct migration_entry_t {
    const char* symbol;
    ace_kernel_t (*get_kernel)(void);
    ace_dtype_t dtype;
    const int* arg_sizes;
    int nargs;
    ace_gateway_filter_fn filter;
};

void register_migrations() {
    static const int gdn_args[14] = {
        0, 0, (int)sizeof(int), 0, 0, 0, 0, (int)sizeof(float),
        0, (int)sizeof(int), (int)sizeof(int), (int)sizeof(int), 0, (int)sizeof(int)
    };
    static const int widen_args[3] = {0, 0, (int)sizeof(long long)};
    static const int swiglu_args[4] = {0, 0, 0, (int)sizeof(long long)};
    static const int q8_1_ll_args[3] = {0, 0, (int)sizeof(long long)};
    static const int q8_1_i_args[3] = {0, 0, (int)sizeof(int)};
    static const int gate_args[5] = {0, 0, 0, (int)sizeof(int), (int)sizeof(int)};
    static const int vec4_args[3] = {0, 0, (int)sizeof(int)};
    static const int ptr3_args[3] = {0, 0, 0};
    static const int post_args[7] = {0, 0, 0, 0, (int)sizeof(int), (int)sizeof(int), (int)sizeof(float)};
    static const int swiglu_il_args[3] = {0, 0, (int)sizeof(long long)};

    const migration_entry_t table[] = {
        {"_ZN6strata7kernels12_GLOBAL__N_126gdn_step_norm_multi_kernelILb1ELb0EEEvPfPKfiS5_S5_S5_S5_fS3_iiiPKiiPNS1_6GdnQ81ENS0_9GdnGroupsE",
         strata_ace_get_gdn_step_norm_multi, ACE_DTYPE_FLOAT32, gdn_args, 14, gdn_filter},
        {"_ZN6strata7prefill12_GLOBAL__N_123rdna2_f16_to_f32_kernelEPK6__halfPfl",
         strata_ace_get_rdna2_f16_to_f32, ACE_DTYPE_FLOAT32, widen_args, 3, nullptr},
        {"_ZN6strata7prefill12_GLOBAL__N_124rdna2_bf16_to_f32_kernelEPKtPfl",
         strata_ace_get_rdna2_bf16_to_f32, ACE_DTYPE_FLOAT32, widen_args, 3, nullptr},
        {"_ZN6strata7kernels12_GLOBAL__N_121swiglu_entries_kernelEPKfS3_Pfx",
         strata_ace_get_swiglu_entries, ACE_DTYPE_FLOAT32, swiglu_args, 4, nullptr},
        {"_ZN6strata7prefill12_GLOBAL__N_115copy_i32_kernelEPiPKil",
         strata_ace_get_copy_i32, ACE_DTYPE_FLOAT32, widen_args, 3, nullptr},
        {"_ZN6strata7kernels12_GLOBAL__N_120quantize_q8_1_kernelEPKfP10block_q8_1x",
         strata_ace_get_quantize_q8_1, ACE_DTYPE_FLOAT32, q8_1_ll_args, 3, nullptr},
        {"_ZN6strata7kernels12_GLOBAL__N_127native_quantize_q8_1_kernelEPKfPNS1_8Q81BlockEi",
         strata_ace_get_quantize_q8_1_i32, ACE_DTYPE_FLOAT32, q8_1_i_args, 3, nullptr},
        {"_ZN6strata7kernels12_GLOBAL__N_14gateEPKfS3_Pfii",
         strata_ace_get_gate, ACE_DTYPE_FLOAT32, gate_args, 5, nullptr},
        {"_ZN6strata7kernels12_GLOBAL__N_130sigmoid_scale_rows_vec4_kernelEP15HIP_vector_typeIfLj4EEPKfi",
         strata_ace_get_sigmoid_scale_rows_vec4, ACE_DTYPE_FLOAT32, vec4_args, 3, nullptr},
        {"_ZN6strata7kernels12_GLOBAL__N_116broadcast_kernelEPKfS3_Pf",
         strata_ace_get_broadcast, ACE_DTYPE_FLOAT32, ptr3_args, 3, nullptr},
        {"_ZN6strata7kernels12_GLOBAL__N_14postEPKfS3_S3_Pfiif",
         strata_ace_get_post, ACE_DTYPE_FLOAT32, post_args, 7, nullptr},
        {"_ZN6strata7prefill12_GLOBAL__N_116swiglu_il_kernelEPKfPtl",
         strata_ace_get_swiglu_il, ACE_DTYPE_FLOAT32, swiglu_il_args, 3, nullptr},
        /* native_swiglu_quantize_q8_1_kernel 暂不启用：SwiGLU→q8_1 量化路径对
         * 除法/指数 1-ULP 差异敏感，ACE_KERNEL 实现保留待下一阶段位级对齐。 */
    };
    /* STRATA_ACE_SKIP_SUBSTR 支持 ':' 分隔的多个子串，便于逐批/逐算子隔离诊断 */
    std::vector<std::string> skips;
    if (const char* skip = std::getenv("STRATA_ACE_SKIP_SUBSTR")) {
        std::string all(skip);
        size_t pos = 0;
        while (pos <= all.size()) {
            size_t sep = all.find(':', pos);
            std::string tok = all.substr(pos, sep == std::string::npos ? sep : sep - pos);
            if (!tok.empty()) skips.push_back(tok);
            if (sep == std::string::npos) break;
            pos = sep + 1;
        }
    }
    for (const auto& e : table) {
        bool skipped = false;
        for (const auto& s : skips)
            if (std::strstr(e.symbol, s.c_str())) { skipped = true; break; }
        if (skipped) continue;
        const void* fn = resolve_kernel_by_name(e.symbol);
        ace_kernel_t ak = e.get_kernel ? e.get_kernel() : nullptr;
        if (fn && ak) register_migrated(fn, ak, e.dtype, e.arg_sizes, e.nargs, e.filter);
        else if (std::getenv("STRATA_ACE_GATEWAY_DEBUG"))
            std::fprintf(stderr, "[ACE gate] migrate resolve failed: fn=%p ak=%p %s\n",
                         fn, (const void*)ak, e.symbol);
    }
}

void register_hot_kernels() {
    const char* hot = std::getenv("STRATA_ACE_HOT");
    /* 默认（未设置或含 all）迁移全部已登记的 ACE_KERNEL；可用 STRATA_ACE_HOT=none 关闭。 */
    if (hot && std::strcmp(hot, "none") == 0) return;
    register_migrations();
    (void)strata_ace_gdn_native_func;  /* 保留既有导出兼容 */
}

void gateway_bootstrap() {
    g_profile = std::getenv("STRATA_ACE_GATEWAY_PROFILE") != nullptr;
    const char* only = std::getenv("STRATA_ACE_KERNELS_ONLY");
    g_kernels_only = only && only[0] && only[0] != '0';
    if (g_profile || std::getenv("STRATA_ACE_GATEWAY_STATS"))
        std::atexit(coverage_dump);
    if (g_profile) std::atexit(profile_dump);
    /* ROCm/rocBLAS 的 main() 析构偶发崩溃会在 atexit 之前终止进程，
     * 额外挂 SIGUSR1 使诊断可在推理完成后主动落盘，不受析构竞态影响。 */
    if (g_profile) {
        struct sigaction sa{};
        sa.sa_handler = [](int) {
            coverage_dump();
            profile_dump();
            std::fflush(stderr);
            _exit(0);
        };
        sigemptyset(&sa.sa_mask);
        if (sigaction(SIGUSR1, &sa, nullptr) != 0 && std::getenv("STRATA_ACE_GATEWAY_DEBUG"))
            std::fprintf(stderr, "[ACE gate] SIGUSR1 handler install failed\n");
    }
    /* PIE 主程序的 dli_fbase 与真实加载基址可能有偏移；用 /proc/self/maps 中
     * 本可执行文件 offset=0 的首个映射起始地址作为精确加载基址，使 addr-base 等于 nm 偏移。 */
    char exe_path[1024] = {0};
    ssize_t plen = readlink("/proc/self/exe", exe_path, sizeof(exe_path) - 1);
    if (plen > 0) exe_path[plen] = '\0';
    if (FILE* maps = std::fopen("/proc/self/maps", "r")) {
        char line[512];
        while (std::fgets(line, sizeof(line), maps)) {
            unsigned long long start = 0, off = 0;
            char perms[8] = {0};
            if (std::sscanf(line, "%llx-%*llx %7s %llx", &start, perms, &off) == 3 &&
                off == 0 && plen > 0 && std::strstr(line, exe_path))
                { g_exe_base = (void*)(uintptr_t)start; break; }
        }
        std::fclose(maps);
    }
    if (std::getenv("STRATA_ACE_GATEWAY_DEBUG"))
        std::fprintf(stderr, "[ACE gate] exe_base=%p wrap_addr=%p\n",
                     g_exe_base, (const void*)&__wrap_hipLaunchKernel);
    if (!std::getenv("ACE_BACKEND_DIR") && STRATA_ACE_BACKEND_DIR[0])
        setenv("ACE_BACKEND_DIR", STRATA_ACE_BACKEND_DIR, 0);
    if (!std::getenv("ACE_GATEWAY_DEVICE") && STRATA_ACE_BACKEND_DEFAULT[0])
        setenv("ACE_GATEWAY_DEVICE", STRATA_ACE_BACKEND_DEFAULT, 0);
    if (!ace_gateway_device() && std::getenv("STRATA_ACE_GATEWAY_DEBUG"))
        std::fprintf(stderr, "[ACE gateway] failed to bind ACE device\n");
    register_hot_kernels();
}

} // namespace

/* 供 Strata 侧其它翻译单元登记已迁移的 ACE_KERNEL（独占门禁据此放行）。 */
extern "C" void strata_ace_gateway_register(const void* native_func, ace_kernel_t kernel,
                                            ace_dtype_t dtype, const int* arg_sizes, int nargs,
                                            ace_gateway_filter_fn filter) {
    register_migrated(native_func, kernel, dtype, arg_sizes, nargs, filter);
}

extern "C" hipError_t __wrap_hipLaunchKernel(const void* function_address,
                                             dim3 numBlocks, dim3 dimBlocks,
                                             void** args, size_t sharedMemBytes,
                                             hipStream_t stream) {
    static const bool booted = []() { gateway_bootstrap(); return true; }();
    (void)booted;
    profile_record(function_address);

    const size_t grid[3] = {numBlocks.x, numBlocks.y, numBlocks.z};
    const size_t block[3] = {dimBlocks.x, dimBlocks.y, dimBlocks.z};
    bool migrated = is_migrated(function_address, grid, block, args, sharedMemBytes, stream);
    if (migrated) g_migrated_launches.fetch_add(1, std::memory_order_relaxed);

    /* 独占模式：未迁移内核绝不执行 Strata 原有 .cu 内核，直接拒绝并记录符号 */
    if (g_kernels_only && !migrated) {
        g_blocked_launches.fetch_add(1, std::memory_order_relaxed);
        if (std::getenv("STRATA_ACE_GATEWAY_DEBUG"))
            std::fprintf(stderr, "[ACE gate] rejected unmigrated kernel off=%llx %s\n",
                         g_exe_base ? (unsigned long long)((uintptr_t)function_address - (uintptr_t)g_exe_base) : 0,
                         demangle_name(function_address));
        return hipErrorUnknown;
    }

    ace_error_t e = ace_gateway_launch(function_address, grid, block, args,
                                       sharedMemBytes, stream, gateway_native);
    if (e != ACE_OK && std::getenv("STRATA_ACE_GATEWAY_DEBUG"))
        std::fprintf(stderr, "[ACE gateway] launch failed: %s\n", ace_error_string(e));
    return e == ACE_OK ? hipSuccess : hipErrorUnknown;
}
