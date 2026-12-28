// win32_compat_force.hpp - Windows 宿主侧 POSIX 兼容层（仅 WIN32 构建时强制包含）。
//
// strata 的宿主代码面向 Linux 编写，Windows 本地构建/验证时由本层提供缺失的 POSIX 声明与
// 最小实现（实现位于 win32_compat.cpp）。不改变 Linux 构建。
#pragma once
#ifndef STRATA_WIN32_COMPAT_FORCE_HPP
#define STRATA_WIN32_COMPAT_FORCE_HPP

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cerrno>
#include <sys/types.h>
#include <csignal>
#ifndef SIGBUS
#define SIGBUS 7
#endif

#ifndef _SC_PAGESIZE
#define _SC_PAGESIZE 1
#define _SC_PAGE_SIZE 1
#define _SC_PHYS_PAGES 2
#define _SC_AVPHYS_PAGES 3
#endif

#ifndef O_CLOEXEC
#define O_CLOEXEC 0
#endif
#ifndef O_DIRECT
#define O_DIRECT 0
#endif
#ifndef O_NOFOLLOW
#define O_NOFOLLOW 0
#endif
#ifndef O_DIRECTORY
#define O_DIRECTORY 0
#endif
#ifndef O_NONBLOCK
#define O_NONBLOCK 0
#endif
#ifndef POSIX_FADV_DONTNEED
#define POSIX_FADV_RANDOM 1
#define POSIX_FADV_DONTNEED 4
#define POSIX_FADV_SEQUENTIAL 2
#define POSIX_FADV_WILLNEED 3
#endif
#ifndef LOCK_EX
#define LOCK_EX 2
#define LOCK_NB 4
#endif

extern "C" {
int setenv(const char* name, const char* value, int overwrite);
int unsetenv(const char* name);
char* realpath(const char* path, char* resolved_path);
long sysconf(int name);
long getpagesize(void);
int fsync(int fd);
int posix_fadvise(int fd, long long offset, long long len, int advice);
int kill(int pid, int sig);
long syscall(long number, ...);
long pread(int fd, void* buf, unsigned long count, long long offset);
long pwrite(int fd, const void* buf, unsigned long count, long long offset);
int openat(int dirfd, const char* path, int flags, ...);
long readlink(const char* path, char* buf, unsigned long bufsiz);
int flock(int fd, int operation);
int posix_memalign(void** memptr, std::size_t alignment, std::size_t size);
int mincore(void* addr, std::size_t length, unsigned char* vec);
}

#endif
