# cmake/backends/ace.cmake - AgierCompute (ACE) 一等计算后端（opt-in，默认 OFF）。
#
# 与 cuda.cmake / hip.cmake 同级：提供 STRATA_ENABLE_ACE 开关、ACE_ROOT 路径、
# strata_ace_runtime 接口目标（设备/流/内核运行时）与 strata_ace 适配库，
# 并把适配库挂到 strata_engine（以及 strata）上。默认 OFF 时整个引擎构建不变。

if(NOT STRATA_ENABLE_ACE)
  return()
endif()

set(STRATA_ACE_ROOT "/home/bing/agierCompute" CACHE PATH "AgierCompute checkout (include/, build*/lib/)")
if(NOT EXISTS "${STRATA_ACE_ROOT}/include/ace.h")
  message(FATAL_ERROR "STRATA_ENABLE_ACE=ON but ${STRATA_ACE_ROOT}/include/ace.h is missing (-DSTRATA_ACE_ROOT=...)")
endif()

# 优先使用带运行时扩展的新构建（build-main），回退到旧构建目录
set(_strata_ace_lib_dir "")
foreach(_cand "${STRATA_ACE_ROOT}/build-main/lib" "${STRATA_ACE_ROOT}/build/lib")
  if(EXISTS "${_cand}/libace_core.so" OR EXISTS "${_cand}/libace_core.dylib")
    set(_strata_ace_lib_dir "${_cand}")
    break()
  endif()
endforeach()
if(NOT _strata_ace_lib_dir)
  message(FATAL_ERROR "STRATA_ENABLE_ACE=ON but no libace_core shared library under ${STRATA_ACE_ROOT}")
endif()

set(_strata_ace_core "")
foreach(_ext so dylib)
  if(EXISTS "${_strata_ace_lib_dir}/libace_core.${_ext}")
    set(_strata_ace_core "${_strata_ace_lib_dir}/libace_core.${_ext}")
    break()
  endif()
endforeach()

# 后端库与 Strata 的 GPU 后端匹配
set(_strata_ace_be "")
if(STRATA_HIP_GFX906 OR STRATA_ENABLE_HIP)
  foreach(_ext so dylib)
    if(EXISTS "${_strata_ace_lib_dir}/libace_be_hip.${_ext}")
      set(_strata_ace_be "${_strata_ace_lib_dir}/libace_be_hip.${_ext}")
      set(STRATA_ACE_BACKEND_DEFAULT "hip")
      break()
    endif()
  endforeach()
elseif(STRATA_ENABLE_CUDA)
  foreach(_ext so dylib)
    if(EXISTS "${_strata_ace_lib_dir}/libace_be_cuda.${_ext}")
      set(_strata_ace_be "${_strata_ace_lib_dir}/libace_be_cuda.${_ext}")
      set(STRATA_ACE_BACKEND_DEFAULT "cuda")
      break()
    endif()
  endforeach()
endif()
if(NOT STRATA_HIP_GFX906 AND NOT STRATA_ENABLE_HIP AND NOT STRATA_ENABLE_CUDA)
  message(STATUS "Strata: ACE backend skipped (no HIP/CUDA GPU backend configured)")
  return()
endif()
if(NOT _strata_ace_core OR NOT _strata_ace_be)
  message(FATAL_ERROR "STRATA_ENABLE_ACE=ON but matching ACE core/backend library is missing in ${_strata_ace_lib_dir}")
endif()

add_library(strata_ace_runtime INTERFACE)
target_include_directories(strata_ace_runtime INTERFACE "${STRATA_ACE_ROOT}/include")
target_link_libraries(strata_ace_runtime INTERFACE "${_strata_ace_core}" "${_strata_ace_be}")
# ACE 运行时按自身库所在目录加载 libace_be_*；把库目录写入 RUNPATH 保证可执行文件可找到
if(UNIX AND NOT APPLE)
  target_link_options(strata_ace_runtime INTERFACE "LINKER:-rpath,${_strata_ace_lib_dir}")
elseif(APPLE)
  target_link_options(strata_ace_runtime INTERFACE "LINKER:-rpath,${_strata_ace_lib_dir}")
endif()
if(TARGET strata_core)
  target_include_directories(strata_core PRIVATE "${STRATA_ACE_ROOT}/include")
  target_compile_definitions(strata_core PRIVATE STRATA_ACE_BACKEND_DIR="${_strata_ace_lib_dir}")
  if(STRATA_HIP_GFX906)
    target_compile_definitions(strata_core PRIVATE STRATA_ACE_TARGET_ARCH="gfx906")
  endif()
endif()
enable_language(C)
add_library(strata_ace STATIC src/backends/ace/ace_backend.cpp)
target_include_directories(strata_ace PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(strata_ace PUBLIC strata_ace_runtime)
if(TARGET ${_strata_gpu_runtime_target})
  target_link_libraries(strata_ace PRIVATE ${_strata_gpu_runtime_target})
endif()
# ace_backend.cpp 查询 Strata 的 Q8_0 packed/in-place 注册表以避免 ABI 冲突
if(TARGET strata_kernels)
  target_link_libraries(strata_ace PRIVATE strata_kernels)
endif()
target_compile_definitions(strata_ace PRIVATE
  STRATA_ACE_BACKEND_DEFAULT="${STRATA_ACE_BACKEND_DEFAULT}"
  STRATA_ACE_BACKEND_DIR="${_strata_ace_lib_dir}")
# 网关桥接与 ACE_KERNEL 实现直接编入 strata_kernels：每个链接内核库的目标
# 都自动带上 __wrap_hipLaunchKernel 与热算子 getter，无静态库循环依赖。
find_path(_strata_ace_hip_inc hip/hip_runtime.h HINTS /opt/rocm /usr/local /usr PATH_SUFFIXES include)
if(TARGET strata_kernels)
  set(_strata_ace_kernel_sources
    "${CMAKE_CURRENT_SOURCE_DIR}/src/backends/ace/ace_kernels.c"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/backends/ace/ace_kernels_gdn.c"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/backends/ace/ace_kernels_quant.c"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/backends/ace/ace_kernels_gr.c"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/backends/ace/ace_kernels_moe.c"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/backends/ace/ace_kernels_tq.c"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/backends/ace/ace_kernels_attn.c"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/backends/ace/ace_kernels_gemv.c")
  target_sources(strata_kernels PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src/backends/ace/ace_gateway.cpp"
    ${_strata_ace_kernel_sources})
  set_source_files_properties("${CMAKE_CURRENT_SOURCE_DIR}/src/backends/ace/ace_gateway.cpp"
                              PROPERTIES LANGUAGE CXX)
  set_source_files_properties(${_strata_ace_kernel_sources}
                              PROPERTIES LANGUAGE C)
  target_link_libraries(strata_kernels PUBLIC strata_ace_runtime)
  target_compile_definitions(strata_kernels PRIVATE
    STRATA_ACE_BACKEND_DEFAULT="${STRATA_ACE_BACKEND_DEFAULT}"
    STRATA_ACE_BACKEND_DIR="${_strata_ace_lib_dir}")
  if(_strata_ace_hip_inc)
    target_include_directories(strata_kernels PRIVATE ${_strata_ace_hip_inc})
    target_compile_definitions(strata_kernels PRIVATE __HIP_PLATFORM_AMD__=1)
  endif()
endif()
if(_strata_ace_hip_inc)
  target_include_directories(strata_ace PRIVATE ${_strata_ace_hip_inc})
  target_compile_definitions(strata_ace PRIVATE __HIP_PLATFORM_AMD__=1)
endif()

if(TARGET strata_engine)
  target_link_libraries(strata_engine PUBLIC strata_ace)
elseif(TARGET strata)
  target_link_libraries(strata PRIVATE strata_ace)
endif()

# 后端编译测试：验证零拷贝互操作 + 三个算子与 Strata 原生路径的一致性
if(STRATA_BUILD_TESTS)
  add_executable(ace_backend_parity_test tests/backends/ace_backend_parity_test.cpp)
  if(_strata_ace_hip_inc)
    target_include_directories(ace_backend_parity_test PRIVATE ${_strata_ace_hip_inc})
    target_compile_definitions(ace_backend_parity_test PRIVATE __HIP_PLATFORM_AMD__=1)
    find_library(_strata_ace_amdhip64 amdhip64 HINTS /opt/rocm/lib /usr/lib)
    if(_strata_ace_amdhip64)
      target_link_libraries(ace_backend_parity_test PRIVATE ${_strata_ace_amdhip64})
    endif()
  endif()
  target_link_libraries(ace_backend_parity_test PRIVATE strata_ace strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME ace_backend_parity COMMAND ace_backend_parity_test)
  set_tests_properties(ace_backend_parity PROPERTIES TIMEOUT 120)

  # 逐内核逐位迁移验证：原生内核（__real_hipLaunchKernel）与 ACE_KERNEL 在
  # 同一合成输入下输出 memcmp 逐位对比。链接 strata_prefill 以拉入
  # rdna2 widen / copy_i32 / swiglu_il 所在对象（符号在 libstrata_prefill.a）。
  add_executable(ace_migration_bitwise_test tests/backends/ace_migration_bitwise_test.cpp)
  if(_strata_ace_hip_inc)
    target_include_directories(ace_migration_bitwise_test PRIVATE ${_strata_ace_hip_inc})
    target_compile_definitions(ace_migration_bitwise_test PRIVATE __HIP_PLATFORM_AMD__=1)
    find_library(_strata_ace_mbt_amdhip64 amdhip64 HINTS /opt/rocm/lib /usr/lib)
    if(_strata_ace_mbt_amdhip64)
      target_link_libraries(ace_migration_bitwise_test PRIVATE ${_strata_ace_mbt_amdhip64})
    endif()
  endif()
  target_compile_definitions(ace_migration_bitwise_test PRIVATE
    STRATA_ACE_BACKEND_DEFAULT="${STRATA_ACE_BACKEND_DEFAULT}"
    STRATA_ACE_BACKEND_DIR="${_strata_ace_lib_dir}")
  target_link_libraries(ace_migration_bitwise_test PRIVATE
    strata_ace strata_kernels strata_prefill ${_strata_gpu_runtime_target})
  add_test(NAME ace_migration_bitwise COMMAND ace_migration_bitwise_test)
  set_tests_properties(ace_migration_bitwise PROPERTIES TIMEOUT 300)

  # MoE K-quant（Q4_K/Q5_K/Q6_K/IQ4_XS）selftest：逐位对齐宿主参考（max_ulp=0）。
  add_executable(ace_moe_selftest src/backends/ace/strata_ace_moe_selftest.c)
  target_compile_definitions(ace_moe_selftest PRIVATE
    STRATA_ACE_BACKEND_DEFAULT="${STRATA_ACE_BACKEND_DEFAULT}"
    STRATA_ACE_BACKEND_DIR="${_strata_ace_lib_dir}")
  target_link_libraries(ace_moe_selftest PRIVATE strata_ace ${_strata_gpu_runtime_target})
  target_link_options(ace_moe_selftest PRIVATE -Wl,-u,strata_ace_kernels_devlib_pullin)
  add_test(NAME ace_moe_selftest COMMAND ace_moe_selftest)
  set_tests_properties(ace_moe_selftest PROPERTIES TIMEOUT 120
    ENVIRONMENT "STRATA_ACE_SELFTEST_DEVICE=${STRATA_ACE_BACKEND_DEFAULT};ACE_BACKEND_DIR=${_strata_ace_lib_dir}")
endif()

message(STATUS "Strata: ACE backend enabled (root ${STRATA_ACE_ROOT}, backend ${STRATA_ACE_BACKEND_DEFAULT}, lib ${_strata_ace_lib_dir})")
