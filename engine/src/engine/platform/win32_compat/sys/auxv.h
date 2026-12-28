#pragma once
#ifndef AT_HWCAP
#define AT_HWCAP 16
#endif
extern "C" unsigned long getauxval(unsigned long type);
