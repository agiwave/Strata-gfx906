#pragma once
struct statvfs { unsigned long f_bsize; unsigned long f_frsize; unsigned long long f_blocks; unsigned long long f_bfree; unsigned long long f_bavail; };
extern "C" int statvfs(const char* path, struct statvfs* buf);
