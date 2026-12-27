/* Strata ACE 设备库注册拉入点。
 *
 * 设备库源码位于 device_lib/*.inl：CPU 侧由 strata_ace_device_lib.hpp 在
 * 各内核 TU 中展开；GPU 侧源码字符串由 CMake 根据同一份 .inl 生成并通过
 * ace_device_lib_register 注册。这里提供链接锚点，避免静态库丢弃注册目标。 */
#include "ace.h"

extern void strata_ace_register_devlibs_impl(void);

extern "C" void strata_ace_kernels_devlib_pullin(void) {
    strata_ace_register_devlibs_impl();
}
