# Strata Engine - ACE-only build.
#
# Strata 的计算后端只有 AgierCompute / ACE：所有算子是 ACE_KERNEL（src/backends/ace/ace_kernels*.c），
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
set(STRATA_ACE_BACKEND_DIR "${STRATA_ACE_BUILD_DIR}/lib" CACHE PATH "ACE backend plugin directory")
set(STRATA_ACE_INCLUDE_DIR "${STRATA_ACE_ROOT}/include")
set(STRATA_ACE_CORE "${STRATA_ACE_BUILD_DIR}/lib/libace_core.so")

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
    STRATA_HIP_GFX906=1
    STRATA_ACE_BACKEND_DIR="${STRATA_ACE_BACKEND_DIR}"
    STRATA_ACE_TARGET_ARCH="gfx906"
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
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/src/backends/ace/kernels)

set(STRATA_ACE_KERNEL_SOURCES
    src/backends/ace/ace_kernels.c
    src/backends/ace/ace_kernels_attn.c
    src/modules/gated_deltanet/kernels/ace_kernels_gdn.c
    src/backends/ace/ace_kernels_gemv.c
    src/backends/ace/ace_kernels_gr.c
    src/backends/ace/ace_kernels_moe.c
    src/backends/ace/ace_kernels_quant.c
    src/modules/gemm/kernels/ace_kernels_gemm.c
    src/modules/mixture_of_experts/kernels/ace_kernels_router.c
    src/modules/sampler/kernels/ace_kernels_sampler.c
    src/backends/ace/ace_kernels_tq.c
)

file(GLOB STRATA_ACE_OP_SOURCES CONFIGURE_DEPENDS
    ${CMAKE_CURRENT_SOURCE_DIR}/src/backends/ace/kernels/ops/*.cpp
)

set(STRATA_HOST_SOURCES
    src/core/arch_defaults.cpp
    src/core/block_types.cpp
    src/core/conversation_file.cpp
    src/core/conversation_memory.cpp
    src/core/cpu_moe_pool.cpp
    src/core/device.cpp
    src/core/expert_cache.cpp
    src/core/expert_source.cpp
    src/core/graph.cpp
    src/core/layout.cpp
    src/core/native_dense.cpp
    src/core/native_head.cpp
    src/core/nv_defaults.cpp
    src/core/peer_experts.cpp
    src/core/peer_helper_client.cpp
    src/core/pinned.cpp
    src/core/remote_expert_opt.cpp
    src/core/remote_experts.cpp
    src/core/vmm.cpp
    src/core/weights.cpp
    src/compute/plan.cpp
    src/model/model.cpp
    src/graph/graph.cpp
    src/compute/op_binding.cpp
    src/platform/direct_file.cpp
    src/platform/io_priority.cpp
    src/platform/memory.cpp
    src/platform/runtime.cpp
    src/platform/vram_guard.cpp
    src/ngram/ngram.cpp
    src/ngram/ple_reader.cpp
    src/host/expert_layout.cpp
    src/host/hadamard.cpp
    src/host/cpu_pool_host.cpp
    src/quant/types.cpp
    src/quant/dequant.cpp
    src/quant/act_ref.cpp
    src/quant/sk_codecs.cpp
    src/spec/controller.cpp
    src/spec/draft_policy.cpp
    src/spec/draft_source.cpp
    src/spec/pack_bpe_codec.cpp
    src/spec/suffix_drafter.cpp
    src/host/nvfp4_decode_sm120_absent.cpp
    src/artifact/strata_reader.cpp
    src/q4lite/q4_file.cpp
    src/backends/ace/ace_launch.cpp
    src/backends/ace/ace_prefill_gemm.cpp
    src/host/loop_adapter_stub.cpp
)

file(GLOB_RECURSE STRATA_ZSTD_SOURCES CONFIGURE_DEPENDS third_party/zstd-dec/common/*.c third_party/zstd-dec/decompress/*.c)

# ---------------------------------------------------------------------------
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
        string(APPEND STRATA_MODULES_INDEX_CONTENT
            "extern \"C\" const strata::module::ModuleInterface* strata_module_entry_${module_id}() noexcept;\n")
    endif()
endforeach()
string(APPEND STRATA_MODULES_INDEX_CONTENT
"\nconst Entry kEntries[] = {\n")
foreach(module_id IN LISTS STRATA_MODULE_IDS)
    string(APPEND STRATA_MODULES_INDEX_CONTENT
        "    {\"${module_id}\", &strata_module_entry_${module_id}},\n")
endforeach()
string(APPEND STRATA_MODULES_INDEX_CONTENT
"};\n}  // namespace\n\nnamespace strata::module {\nconst ModuleInterface* get(ModuleId id) noexcept {\n    if (id == nullptr) return nullptr;\n    for (const Entry& e : kEntries) {\n        if (std::strcmp(e.id, id) == 0) return e.get();\n    }\n    return nullptr;\n}\n}  // namespace strata::module\n")
file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/generated")
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/generated/modules_index.cpp" "${STRATA_MODULES_INDEX_CONTENT}")

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/third_party/zstd-dec ${CMAKE_CURRENT_SOURCE_DIR}/src/modules/qwen4/prefill ${CMAKE_CURRENT_SOURCE_DIR}/src/q4lite)
add_library(strata_objs OBJECT
    ${STRATA_HOST_SOURCES}
    ${STRATA_MODULE_SOURCES}
    ${CMAKE_CURRENT_BINARY_DIR}/generated/modules_index.cpp
    src/module/module.cpp
    ${STRATA_ACE_OP_SOURCES}
    ${STRATA_ACE_KERNEL_SOURCES}
    ${STRATA_ZSTD_SOURCES}
)
target_compile_options(strata_objs PRIVATE -O2 -fvisibility=hidden -Wno-unused-function -Wno-unused-variable -Wno-deprecated-declarations)
add_executable(strata
    src/program/main.cpp
    $<TARGET_OBJECTS:strata_objs>
)
target_link_libraries(strata PRIVATE ${STRATA_ACE_CORE} dl pthread)
set_target_properties(strata PROPERTIES
    BUILD_RPATH "${STRATA_ACE_BUILD_DIR}/lib"
    INSTALL_RPATH "${STRATA_ACE_BUILD_DIR}/lib"
)

option(STRATA_BUILD_TESTS "Build host-only engine tests" ON)
if(STRATA_BUILD_TESTS)
    enable_testing()
    add_executable(test_compute_plan
        tests/compute/test_compute_plan.cpp
        src/compute/plan.cpp
        src/model/model.cpp
        src/graph/graph.cpp
        src/compute/op_binding.cpp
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
    target_link_libraries(test_modules PRIVATE ${STRATA_ACE_CORE} dl pthread)
    set_target_properties(test_modules PROPERTIES
        BUILD_RPATH "${STRATA_ACE_BUILD_DIR}/lib"
        INSTALL_RPATH "${STRATA_ACE_BUILD_DIR}/lib"
    )
    add_test(NAME modules COMMAND test_modules)

    add_executable(test_module_kernels
        tests/module/test_module_kernels.cpp
        $<TARGET_OBJECTS:strata_objs>
    )
    target_include_directories(test_module_kernels PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_BINARY_DIR}/strata_geometry)
    target_compile_options(test_module_kernels PRIVATE -O2)
    target_link_libraries(test_module_kernels PRIVATE ${STRATA_ACE_CORE} dl pthread)
    set_target_properties(test_module_kernels PROPERTIES
        BUILD_RPATH "${STRATA_ACE_BUILD_DIR}/lib"
        INSTALL_RPATH "${STRATA_ACE_BUILD_DIR}/lib"
    )
    add_test(NAME module_kernels COMMAND test_module_kernels)
endif()
