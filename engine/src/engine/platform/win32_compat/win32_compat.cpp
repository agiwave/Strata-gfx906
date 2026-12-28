// win32_compat.cpp - Windows 宿主侧 POSIX 兼容层的最小实现（仅 WIN32 编译）。
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <io.h>
#include <fcntl.h>
#include <process.h>
#include <cstdarg>
#include <cstdlib>
#include <cstring>
#include <cerrno>
#include <algorithm>
#include <mutex>
#include <string>

#include "win32_compat_force.hpp"
#include "sys/mman.h"
#include "sched.h"
#include "sys/vfs.h"
#include "sys/statvfs.h"
#include "sys/resource.h"
#include "sys/auxv.h"
#include "dlfcn.h"
#include "execinfo.h"

extern "C" {

int setenv(const char* name, const char* value, int overwrite) {
    if (name == nullptr || *name == '\0' || std::strchr(name, '=') != nullptr) { errno = EINVAL; return -1; }
    if (!overwrite && std::getenv(name) != nullptr) return 0;
    return _putenv_s(name, value != nullptr ? value : "") == 0 ? 0 : -1;
}

int unsetenv(const char* name) {
    if (name == nullptr || *name == '\0') { errno = EINVAL; return -1; }
    return _putenv_s(name, "") == 0 ? 0 : -1;
}

char* realpath(const char* path, char* resolved_path) {
    if (path == nullptr) { errno = EINVAL; return nullptr; }
    if (resolved_path == nullptr) {
        resolved_path = (char*) std::malloc(MAX_PATH);
        if (resolved_path == nullptr) return nullptr;
    }
    return _fullpath(resolved_path, path, MAX_PATH);
}

long sysconf(int name) {
    SYSTEM_INFO si{};
    GetSystemInfo(&si);
    if (name == _SC_PAGESIZE || name == _SC_PAGE_SIZE) return (long) si.dwPageSize;
    if (name == _SC_PHYS_PAGES || name == _SC_AVPHYS_PAGES) {
        MEMORYSTATUSEX ms{};
        ms.dwLength = sizeof ms;
        if (!GlobalMemoryStatusEx(&ms)) return 0;
        const uint64_t bytes = name == _SC_PHYS_PAGES ? ms.ullTotalPhys : ms.ullAvailPhys;
        return (long) (bytes / (si.dwPageSize ? si.dwPageSize : 4096));
    }
    errno = EINVAL;
    return -1;
}

long getpagesize(void) {
    SYSTEM_INFO si{};
    GetSystemInfo(&si);
    return (long) si.dwPageSize;
}

int fsync(int fd) { return _commit(fd) == 0 ? 0 : -1; }

int posix_fadvise(int, long long, long long, int) { return 0; }

int kill(int pid, int sig) {
    if (sig != 0) { errno = ENOSYS; return -1; }
    HANDLE h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, (DWORD) pid);
    if (h == nullptr) { errno = ESRCH; return -1; }
    CloseHandle(h);
    return 0;
}

long syscall(long, ...) { errno = ENOSYS; return -1; }

static std::mutex g_fd_mutex;

long pread(int fd, void* buf, unsigned long count, long long offset) {
    std::lock_guard<std::mutex> lk(g_fd_mutex);
    if (_lseeki64(fd, offset, SEEK_SET) < 0) return -1;
    unsigned long total = 0;
    while (total < count) {
        const unsigned long chunk = std::min<unsigned long>(count - total, 0x3fffffffUL);
        const int r = _read(fd, (char*) buf + total, (unsigned int) chunk);
        if (r < 0) return total > 0 ? (long) total : -1;
        if (r == 0) break;
        total += (unsigned long) r;
    }
    return (long) total;
}

long pwrite(int fd, const void* buf, unsigned long count, long long offset) {
    std::lock_guard<std::mutex> lk(g_fd_mutex);
    if (_lseeki64(fd, offset, SEEK_SET) < 0) return -1;
    const int r = _write(fd, buf, (unsigned int) std::min<unsigned long>(count, 0x3fffffffUL));
    return r;
}

int openat(int, const char*, int, ...) { errno = ENOSYS; return -1; }
long readlink(const char*, char*, unsigned long) { errno = ENOSYS; return -1; }
int flock(int, int) { return 0; }

int posix_memalign(void** memptr, std::size_t alignment, std::size_t size) {
    if (memptr == nullptr || (alignment & (alignment - 1)) != 0 || alignment < sizeof(void*)) return EINVAL;
    void* p = _aligned_malloc(size, alignment);
    if (p == nullptr) return ENOMEM;
    *memptr = p;
    return 0;
}

int mincore(void*, std::size_t, unsigned char*) { errno = ENOSYS; return -1; }

void* mmap(void*, std::size_t length, int prot, int flags, int fd, long long offset) {
    if (length == 0) { errno = EINVAL; return MAP_FAILED; }
    if ((flags & MAP_ANONYMOUS) != 0) {
        const DWORD p = PAGE_READWRITE;
        void* v = VirtualAlloc(nullptr, length, MEM_COMMIT | MEM_RESERVE, p);
        if (v == nullptr) { errno = ENOMEM; return MAP_FAILED; }
        return v;
    }
    HANDLE h = (HANDLE) _get_osfhandle(fd);
    if (h == INVALID_HANDLE_VALUE) { errno = EBADF; return MAP_FAILED; }
    const bool writable = (prot & PROT_WRITE) != 0;
    const DWORD p = writable ? PAGE_READWRITE : PAGE_READONLY;
    HANDLE m = CreateFileMappingA(h, nullptr, p, 0, 0, nullptr);
    if (m == nullptr) { errno = EACCES; return MAP_FAILED; }
    const DWORD access = writable ? FILE_MAP_WRITE : FILE_MAP_READ;
    void* v = MapViewOfFile(m, access, (DWORD) ((uint64_t) offset >> 32), (DWORD) ((uint64_t) offset & 0xffffffffu), length);
    CloseHandle(m);
    if (v == nullptr) { errno = EACCES; return MAP_FAILED; }
    return v;
}

int munmap(void* addr, std::size_t) {
    if (addr == nullptr) return -1;
    MEMORY_BASIC_INFORMATION mbi{};
    if (VirtualQuery(addr, &mbi, sizeof mbi) == 0) return -1;
    if (mbi.Type == MEM_MAPPED || mbi.Type == MEM_IMAGE) {
        return UnmapViewOfFile(mbi.AllocationBase != nullptr ? mbi.AllocationBase : addr) ? 0 : -1;
    }
    if (mbi.AllocationBase == addr) return VirtualFree(addr, 0, MEM_RELEASE) ? 0 : -1;
    return 0;
}

int madvise(void*, std::size_t, int) { return 0; }

int sched_getaffinity(int, std::size_t, cpu_set_t*) { errno = ENOSYS; return -1; }
int sched_setaffinity(int, std::size_t, const cpu_set_t*) { errno = ENOSYS; return -1; }
int fstatfs(int, struct statfs*) { errno = ENOSYS; return -1; }
int statvfs(const char*, struct statvfs*) { errno = ENOSYS; return -1; }
int getrlimit(int, struct rlimit*) { errno = ENOSYS; return -1; }
int setrlimit(int, const struct rlimit*) { errno = ENOSYS; return -1; }
int getrusage(int, struct rusage*) { errno = ENOSYS; return -1; }
unsigned long getauxval(unsigned long) { return 0; }

void* dlopen(const char* filename, int) {
    return (void*) LoadLibraryA(filename);
}
void* dlsym(void* handle, const char* symbol) {
    return handle != nullptr ? (void*) GetProcAddress((HMODULE) handle, symbol) : nullptr;
}
char* dlerror(void) { return (char*) ""; }
int dlclose(void* handle) { return handle != nullptr ? (FreeLibrary((HMODULE) handle) ? 0 : -1) : 0; }

int backtrace(void**, int) { return 0; }
void backtrace_symbols_fd(void* const*, int, int) {}

}  // extern "C"

namespace strata::platform {
void name_this_thread(const char* base, int index) {
    char name[64];
    if (index >= 0) std::snprintf(name, sizeof name, "%s-%d", base != nullptr ? base : "strata", index);
    else std::snprintf(name, sizeof name, "%s", base != nullptr ? base : "strata");
    wchar_t wname[64];
    if (MultiByteToWideChar(CP_UTF8, 0, name, -1, wname, 64) <= 0) return;
    using SetThreadDescriptionFn = HRESULT(WINAPI*)(HANDLE, PCWSTR);
    HMODULE k32 = GetModuleHandleW(L"kernel32.dll");
    if (k32 == nullptr) return;
    auto fn = (SetThreadDescriptionFn)(void*) GetProcAddress(k32, "SetThreadDescription");
    if (fn != nullptr) (void) fn(GetCurrentThread(), wname);
}
}  // namespace strata::platform
