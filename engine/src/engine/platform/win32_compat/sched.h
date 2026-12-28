#pragma once
#include_next <sched.h>
#include <cstring>
#ifndef CPU_SETSIZE
#define CPU_SETSIZE 1024
typedef struct { unsigned char bits[(CPU_SETSIZE + 7) / 8]; } cpu_set_t;
#define CPU_ZERO(s) std::memset((s), 0, sizeof(*(s)))
#define CPU_SET(c, s) do { if ((c) >= 0 && (c) < CPU_SETSIZE) (s)->bits[(c) / 8] |= (unsigned char)(1u << ((c) % 8)); } while (0)
#define CPU_CLR(c, s) do { if ((c) >= 0 && (c) < CPU_SETSIZE) (s)->bits[(c) / 8] &= (unsigned char)~(1u << ((c) % 8)); } while (0)
#define CPU_ISSET(c, s) (((c) >= 0 && (c) < CPU_SETSIZE) ? (((s)->bits[(c) / 8] >> ((c) % 8)) & 1u) != 0 : 0)
#define CPU_COUNT(s) 0
#define CPU_EQUAL(a, b) (std::memcmp((a), (b), sizeof(*(a))) == 0)
#endif
extern "C" {
int sched_getaffinity(int pid, std::size_t cpusetsize, cpu_set_t* mask);
int sched_setaffinity(int pid, std::size_t cpusetsize, const cpu_set_t* mask);
}
