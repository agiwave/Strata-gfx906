# Strata Engine - ACE-only build.
#
# Strata 的计算后端只有 AgierCompute / ACE：所有算子是 ACE_KERNEL（src/modules/*/kernels/*.c），
# 宿主侧通过 strata::rt（基于 ACE）完成设备、内存、流与内核启动。不存在 CUDA/HIP/CPU 原生内核后端。
cmake_minimum_required(VERSION 3.24)
project(strata VERSION 0.1.93 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_C_STANDARD 11)

# 模型几何：Qwen4 使用 q4_lite（可由 -DSTRATA_GEOMETRY 覆盖）。
set(STRATA_GEOMETRY "q4_lite" CACHE STRING "model shape the kernels are compiled for")
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/strata_geometry.cmake)

# ACE 运行时与后端插件目录（AgierCompute 构建产物）。
set(STRATA_ACE_ROOT "/home/bing/agierCompute" CACHE PATH "AgierCompute source root")
set(STRATA_ACE_BUILD_DIR "${STRATA_ACE_ROOT}/build-main" CACHE PATH "AgierCompute build directory")
if(WIN32)
    set(_strata_ace_backend_default "${STRATA_ACE_BUILD_DIR}/bin")
else()
    set(_strata_ace_backend_default "${STRATA_ACE_BUILD_DIR}/lib")
endif()
set(STRATA_ACE_BACKEND_DIR "${_strata_ace_backend_default}" CACHE PATH "ACE backend plugin directory")
set(STRATA_ACE_INCLUDE_DIR "${STRATA_ACE_ROOT}/include")
if(WIN32)
    set(STRATA_ACE_CORE "${STRATA_ACE_BUILD_DIR}/lib/libace_core.dll.a")
    set(STRATA_ACE_LINK_LIBS ${STRATA_ACE_CORE})
    set(STRATA_WIN32_COMPAT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/src/engine/platform/win32_compat")
    include_directories(BEFORE "${STRATA_WIN32_COMPAT_DIR}")
    add_compile_definitions(_FILE_OFFSET_BITS=64 _WIN32_WINNT=0x0A00 WINVER=0x0A00)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -include ${STRATA_WIN32_COMPAT_DIR}/win32_compat_force.hpp")
else()
    set(STRATA_ACE_CORE "${STRATA_ACE_BUILD_DIR}/lib/libace_core.so")
    set(STRATA_ACE_LINK_LIBS ${STRATA_ACE_CORE} dl pthread)
endif()

add_compile_definitions(
    STRATA_VERSION="${PROJECT_VERSION}"
    STRATA_WITH_ACE=1
    STRATA_HAVE_DFLASH2=1
    STRATA_KV_FP8=1
    STRATA_NATIVE_EXPERTS=1
    STRATA_OWN_CPU_QUANT=1
    STRATA_SK_TIER_BASE=1
    ZSTD_DISABLE_ASM=1
    STRATA_PREFILL_FUSED=1
    STRATA_Q4_OPT=1
    STRATA_Q4_PLE_BATCH_BUILD=1
    STRATA_Q6K_EXPERTS=1
    STRATA_VERIFY_MAX_T=8
    STRATA_WITH_LOOP=1
    STRATA_ACE_BACKEND_DIR="${STRATA_ACE_BACKEND_DIR}"
)

include_directories(BEFORE ${CMAKE_BINARY_DIR}/strata_geometry)
include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${STRATA_ACE_INCLUDE_DIR}
)

# 各计算模块私有内核头根目录（保持 strata/kernels/... 虚拟路径，供模块/ACE 启动封装内部使用）。
file(GLOB STRATA_MODULE_KERNEL_ROOTS LIST_DIRECTORIES true CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/src/modules/*/kernels")
include_directories(${STRATA_MODULE_KERNEL_ROOTS})
# 跨模块共享的 ACE 内核基础头（位运算/架构/RoPE/公共启动封装），仅后端内部使用。
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/src/engine/ace_backend/kernels)

set(STRATA_ACE_KERNEL_SOURCES
    src/engine/ace_backend/ace_kernels.c
)
# 各计算模块私有 ACE_KERNEL C 源文件自动发现。
file(GLOB STRATA_MODULE_ACE_KERNEL_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/src/modules/*/kernels/*.c")
list(APPEND STRATA_ACE_KERNEL_SOURCES ${STRATA_MODULE_ACE_KERNEL_SOURCES})

# 所有 ACE 内核源按 C++ 编译以启用 CPU 静态入口，并共享设备库 CPU 定义。
set(STRATA_ACE_DEVLIB_DIR "${CMAKE_CURRENT_SOURCE_DIR}/src/engine/ace_backend/device_lib")
set(STRATA_ACE_DEVLIB_NAMES
    strata_ace_common
    strata_ace_ext
    strata_ace_rn
    strata_ace_dequant
    strata_ace_sampler
    strata_ace_prefill_kv
)
foreach(_devlib_name IN LISTS STRATA_ACE_DEVLIB_NAMES)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
        "${STRATA_ACE_DEVLIB_DIR}/${_devlib_name}.inl")
endforeach()
set(STRATA_ACE_DEVLIB_REGISTER_SRC "${CMAKE_CURRENT_BINARY_DIR}/generated/strata_ace_devlib_sources.cpp")
file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/generated")
file(WRITE "${STRATA_ACE_DEVLIB_REGISTER_SRC}" "// 自动生成：设备库源码字符串与注册入口。\n#include \"ace.h\"\nnamespace {\n")
foreach(_devlib_name IN LISTS STRATA_ACE_DEVLIB_NAMES)
    if(_devlib_name STREQUAL "strata_ace_rn")
        file(READ "${STRATA_ACE_DEVLIB_DIR}/${_devlib_name}.inl" _devlib_body)
    else()
        execute_process(
            COMMAND "${CMAKE_C_COMPILER}" -E -P -x c "${STRATA_ACE_DEVLIB_DIR}/${_devlib_name}.inl"
            OUTPUT_VARIABLE _devlib_body
            RESULT_VARIABLE _devlib_rc)
        if(NOT _devlib_rc EQUAL 0)
            message(FATAL_ERROR "预处理设备库 ${_devlib_name}.inl 失败")
        endif()
    endif()
    file(APPEND "${STRATA_ACE_DEVLIB_REGISTER_SRC}"
        "const char ${_devlib_name}_src[] = R\"STRATADEVLIB(\n${_devlib_body})STRATADEVLIB\";\n")
endforeach()
file(APPEND "${STRATA_ACE_DEVLIB_REGISTER_SRC}" "}\nextern void strata_ace_register_devlibs_impl(void);\nvoid strata_ace_register_devlibs_impl(void) {\n    static bool once = false;\n    if (once) return;\n    once = true;\n")
foreach(_devlib_name IN LISTS STRATA_ACE_DEVLIB_NAMES)
    file(APPEND "${STRATA_ACE_DEVLIB_REGISTER_SRC}" "    ace_device_lib_register(${_devlib_name}_src);\n")
endforeach()
file(APPEND "${STRATA_ACE_DEVLIB_REGISTER_SRC}" "}\n")

set_source_files_properties(${STRATA_ACE_KERNEL_SOURCES} PROPERTIES
    LANGUAGE CXX
    COMPILE_FLAGS "-include ${CMAKE_CURRENT_SOURCE_DIR}/src/engine/ace_backend/strata_ace_device_lib.hpp")

file(GLOB STRATA_ACE_OP_SOURCES CONFIGURE_DEPENDS
    ${CMAKE_CURRENT_SOURCE_DIR}/src/engine/ace_backend/kernels/ops/*.cpp
)

set(STRATA_HOST_SOURCES
    src/framework/bootstrap.cpp
    src/engine/scheduler/block_types.cpp
    src/engine/scheduler/conversation_file.cpp
    src/engine/scheduler/conversation_memory.cpp
    src/engine/runtime/device.cpp
    src/engine/runtime/device_topology.cpp
    src/engine/memory/expert_cache.cpp
    src/engine/memory/expert_source.cpp
    src/engine/runtime/graph.cpp
    src/engine/scheduler/layout.cpp
    src/engine/artifact/native_dense.cpp
    src/engine/artifact/native_head.cpp
    src/engine/runtime/pinned.cpp
    src/engine/memory/remote_expert_opt.cpp
    src/engine/memory/remote_experts.cpp
    src/engine/memory/weights.cpp
    src/engine/scheduler/plan.cpp
    src/engine/scheduler/prefill_plan.cpp
    src/engine/scheduler/orchestrator.cpp
    src/engine/scheduler/model.cpp
    src/engine/scheduler/graph.cpp
    src/engine/scheduler/op_binding.cpp
    src/engine/runtime/direct_file.cpp
    src/engine/runtime/io_priority.cpp
    src/engine/runtime/memory.cpp
    src/engine/runtime/runtime.cpp
    src/engine/runtime/vram_guard.cpp
    src/engine/scheduler/expert_layout.cpp
    src/engine/scheduler/hadamard.cpp
    src/engine/scheduler/cpu_pool_host.cpp
    src/engine/artifact/quant/types.cpp
    src/engine/artifact/quant/dequant.cpp
    src/engine/artifact/quant/act_ref.cpp
    src/engine/artifact/quant/sk_codecs.cpp
    src/engine/artifact/strata_reader.cpp
    src/engine/artifact/q4lite/q4_file.cpp
    src/engine/ace_backend/ace_launch.cpp
    src/engine/scheduler/loop_adapter_stub.cpp
    src/engine/scheduler/unsupported_paths.cpp
)
if(WIN32)
    list(APPEND STRATA_HOST_SOURCES src/engine/platform/win32_compat/win32_compat.cpp)
endif()

file(GLOB_RECURSE STRATA_ZSTD_SOURCES CONFIGURE_DEPENDS third_party/zstd-dec/common/*.c third_party/zstd-dec/decompress/*.c)

# ---------------------------------------------------------------------------
# 各计算模块私有 include 根（仅内部头，不进入公共 include）。
file(GLOB STRATA_MODULE_INTERNAL_ROOTS LIST_DIRECTORIES true CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/src/modules/*/include")
include_directories(${STRATA_MODULE_INTERNAL_ROOTS})

# 计算模块自动发现：扫描 src/modules/* 平级目录生成 module id -> 入口索引。
# 新增计算模块只需添加平级目录并定义唯一 STRATA_MODULE_ENTRY 入口，无需改公共头或注册表。
# ---------------------------------------------------------------------------
file(GLOB STRATA_MODULE_DIRS LIST_DIRECTORIES true CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/src/modules/*")
list(SORT STRATA_MODULE_DIRS)
set(STRATA_MODULE_SOURCES "")
set(STRATA_MODULES_INDEX_CONTENT
"// 自动生成：请勿手改。\n#include \"strata/module/module.hpp\"\n#include <cstring>\n\nnamespace {\nstruct Entry { const char* id; const strata::module::ModuleInterface* (*get)() noexcept; };\n")
set(STRATA_MODULE_IDS "")
foreach(module_dir IN LISTS STRATA_MODULE_DIRS)
    if(IS_DIRECTORY "${module_dir}")
        get_filename_component(module_id "${module_dir}" NAME)
        list(APPEND STRATA_MODULE_IDS "${module_id}")
        file(GLOB_RECURSE module_srcs CONFIGURE_DEPENDS "${module_dir}/*.cpp")
        list(APPEND STRATA_MODULE_SOURCES ${module_srcs})
        set_property(SOURCE ${module_srcs} APPEND PROPERTY COMPILE_DEFINITIONS "STRATA_ACE_MODULE_ID=${module_id}")
        string(APPEND STRATA_MODULES_INDEX_CONTENT
            "extern \"C\" const strata::module::ModuleInterface* strata_module_entry_${module_id}() noexcept;\n")
        if(EXISTS "${module_dir}/kernels/ace_kernel_table.cpp")
            list(APPEND STRATA_KERNEL_MODULE_IDS "${module_id}")
        else()
            list(APPEND STRATA_KERNEL_MODULE_STUB_IDS "${module_id}")
        endif()
    endif()
endforeach()
string(APPEND STRATA_MODULES_INDEX_CONTENT
"\nconst Entry kEntries[] = {\n")
foreach(module_id IN LISTS STRATA_MODULE_IDS)
    string(APPEND STRATA_MODULES_INDEX_CONTENT
        "    {\"${module_id}\", &strata_module_entry_${module_id}},\n")
endforeach()
string(APPEND STRATA_MODULES_INDEX_CONTENT
"};\n}  // namespace\n\nnamespace strata::module {\nconst ModuleInterface* get(ModuleId id) noexcept {\n    if (id == nullptr) return nullptr;\n    for (const Entry& e : kEntries) {\n        if (std::strcmp(e.id, id) == 0) return e.get();\n    }\n    return nullptr;\n}\nstd::size_t module_count() noexcept { return sizeof(kEntries) / sizeof(kEntries[0]); }\nconst ModuleInterface* module_at(std::size_t index) noexcept { return index < module_count() ? kEntries[index].get() : nullptr; }\n}  // namespace strata::module\n")
file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/generated")
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/generated/modules_index.cpp" "${STRATA_MODULES_INDEX_CONTENT}")

# 各模块私有 ACE 内核表的自动查询索引：全局只保存模块查询入口，不保存任何内核目录。
set(STRATA_KERNEL_INDEX_CONTENT
"// 自动生成：请勿手改。\n#include <cstdio>\n#include <cstdlib>\n\nnamespace {\nstruct KernelModule { const char* id; const void* (*lookup)(const char*, const char*); };\n")
foreach(module_id IN LISTS STRATA_KERNEL_MODULE_IDS)
    string(APPEND STRATA_KERNEL_INDEX_CONTENT
        "extern \"C\" const void* strata_ace_module_lookup_${module_id}(const char* base, const char* tkey);\n")
endforeach()
foreach(module_id IN LISTS STRATA_KERNEL_MODULE_STUB_IDS)
    string(APPEND STRATA_KERNEL_INDEX_CONTENT
        "extern \"C\" const void* strata_ace_module_lookup_${module_id}(const char*, const char*) { return nullptr; }\n")
endforeach()
string(APPEND STRATA_KERNEL_INDEX_CONTENT "\nconst KernelModule kKernelModules[] = {\n")
foreach(module_id IN LISTS STRATA_KERNEL_MODULE_IDS)
    string(APPEND STRATA_KERNEL_INDEX_CONTENT
        "    {\"${module_id}\", &strata_ace_module_lookup_${module_id}},\n")
endforeach()
string(APPEND STRATA_KERNEL_INDEX_CONTENT
"};\n}  // namespace\n\nextern \"C\" const void* strata_ace_desc_lookup(const char* base, const char* tkey) {\n    if (!base) return nullptr;\n    if (!tkey) tkey = \"\";\n    for (const KernelModule& m : kKernelModules) {\n        const void* p = m.lookup(base, tkey);\n        if (p) return p;\n    }\n    if (std::getenv(\"STRATA_ACE_DEBUG\"))\n        std::fprintf(stderr, \"[ACE] unmapped kernel: %s<%s>\\n\", base, tkey);\n    return nullptr;\n}\n")
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/generated/kernel_modules_index.cpp" "${STRATA_KERNEL_INDEX_CONTENT}")

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/third_party/zstd-dec ${CMAKE_CURRENT_SOURCE_DIR}/src/engine/artifact/q4lite)
add_library(strata_objs OBJECT
    ${STRATA_HOST_SOURCES}
    ${STRATA_MODULE_SOURCES}
    ${CMAKE_CURRENT_BINARY_DIR}/generated/modules_index.cpp
    ${CMAKE_CURRENT_BINARY_DIR}/generated/kernel_modules_index.cpp
    src/framework/module.cpp
    ${STRATA_ACE_OP_SOURCES}
    ${STRATA_ACE_KERNEL_SOURCES}
    ${STRATA_ACE_DEVLIB_REGISTER_SRC}
    ${STRATA_ZSTD_SOURCES}
)
target_compile_options(strata_objs PRIVATE -O2 -fvisibility=hidden -Wno-unused-function -Wno-unused-variable -Wno-deprecated-declarations)
add_executable(strata
    src/program/main.cpp
    $<TARGET_OBJECTS:strata_objs>
)
target_link_libraries(strata PRIVATE ${STRATA_ACE_LINK_LIBS})
set_target_properties(strata PROPERTIES
    BUILD_RPATH "${STRATA_ACE_BUILD_DIR}/lib"
    INSTALL_RPATH "${STRATA_ACE_BUILD_DIR}/lib"
)

option(STRATA_BUILD_TESTS "Build host-only engine tests" ON)
if(STRATA_BUILD_TESTS)
    enable_testing()
    add_executable(test_compute_plan
        tests/compute/test_compute_plan.cpp
        src/engine/scheduler/plan.cpp
        src/engine/scheduler/model.cpp
        src/engine/scheduler/graph.cpp
        src/engine/scheduler/op_binding.cpp
        src/engine/scheduler/prefill_plan.cpp
        $<$<BOOL:${WIN32}>:src/engine/platform/win32_compat/win32_compat.cpp>
    )
    target_include_directories(test_compute_plan PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_BINARY_DIR}/strata_geometry)
    target_compile_definitions(test_compute_plan PRIVATE STRATA_ENGINE_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
    target_compile_options(test_compute_plan PRIVATE -O2)
    add_test(NAME compute_plan COMMAND test_compute_plan)

    add_executable(test_modules
        tests/module/test_modules.cpp
        $<TARGET_OBJECTS:strata_objs>
    )
    target_include_directories(test_modules PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_BINARY_DIR}/strata_geometry)
    target_compile_definitions(test_modules PRIVATE STRATA_ENGINE_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
    target_compile_options(test_modules PRIVATE -O2)
    target_link_libraries(test_modules PRIVATE ${STRATA_ACE_LINK_LIBS})
    set_target_properties(test_modules PROPERTIES
        BUILD_RPATH "${STRATA_ACE_BUILD_DIR}/lib"
        INSTALL_RPATH "${STRATA_ACE_BUILD_DIR}/lib"
    )
    add_test(NAME modules COMMAND test_modules)

    add_executable(test_module_kernels
        tests/module/test_module_kernels.cpp
        $<TARGET_OBJECTS:strata_objs>
    )
    target_include_directories(test_module_kernels PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src/modules/sampler/kernels ${CMAKE_CURRENT_SOURCE_DIR}/src/modules/speculative_decoding/include ${CMAKE_BINARY_DIR}/strata_geometry)
    target_compile_options(test_module_kernels PRIVATE -O2)
    target_link_libraries(test_module_kernels PRIVATE ${STRATA_ACE_LINK_LIBS})
    set_target_properties(test_module_kernels PROPERTIES
        BUILD_RPATH "${STRATA_ACE_BUILD_DIR}/lib"
        INSTALL_RPATH "${STRATA_ACE_BUILD_DIR}/lib"
    )
    add_test(NAME module_kernels COMMAND test_module_kernels)

    add_executable(test_module_bitwise
        tests/module/test_module_bitwise.cpp
        $<TARGET_OBJECTS:strata_objs>
    )
    target_include_directories(test_module_bitwise PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src/modules/speculative_decoding/include ${CMAKE_CURRENT_SOURCE_DIR}/src/modules/feed_forward ${CMAKE_BINARY_DIR}/strata_geometry)
    target_compile_options(test_module_bitwise PRIVATE -O2)
    target_link_libraries(test_module_bitwise PRIVATE ${STRATA_ACE_LINK_LIBS})
    set_target_properties(test_module_bitwise PROPERTIES
        BUILD_RPATH "${STRATA_ACE_BUILD_DIR}/lib"
        INSTALL_RPATH "${STRATA_ACE_BUILD_DIR}/lib"
    )
    add_test(NAME module_bitwise COMMAND test_module_bitwise)
    # module_bitwise's default golden path is relative to the repository root (engine/tests/module/...).
    get_filename_component(STRATA_REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}" DIRECTORY)
    set_tests_properties(module_bitwise PROPERTIES WORKING_DIRECTORY "${STRATA_REPO_ROOT}")

    add_executable(test_multi_model
        tests/module/test_multi_model.cpp
        $<TARGET_OBJECTS:strata_objs>
    )
    target_include_directories(test_multi_model PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_BINARY_DIR}/strata_geometry)
    target_compile_options(test_multi_model PRIVATE -O2)
    target_link_libraries(test_multi_model PRIVATE ${STRATA_ACE_LINK_LIBS})
    set_target_properties(test_multi_model PROPERTIES
        BUILD_RPATH "${STRATA_ACE_BUILD_DIR}/lib"
        INSTALL_RPATH "${STRATA_ACE_BUILD_DIR}/lib"
    )
    add_test(NAME multi_model COMMAND test_multi_model)
endif()
