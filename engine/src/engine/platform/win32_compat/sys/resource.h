#pragma once
#define RLIMIT_MEMLOCK 8
#define RLIM_INFINITY (~0ull)
#define RUSAGE_THREAD 1
struct rlimit { unsigned long long rlim_cur; unsigned long long rlim_max; };
struct rusage { long ru_minflt; long ru_majflt; long ru_maxrss; };
extern "C" {
int getrlimit(int resource, struct rlimit* rlim);
int setrlimit(int resource, const struct rlimit* rlim);
int getrusage(int who, struct rusage* usage);
}
