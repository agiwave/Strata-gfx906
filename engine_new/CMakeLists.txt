cmake_minimum_required(VERSION 3.16)

# 新架构库
add_library(strata_engine_new
    src/engine/engine.cpp
    src/engine/session.cpp
    src/engine/ace_runtime.cpp
    src/engine/weight_loader.cpp
    src/models/qwen4.cpp
    src/models/qwen4_forward.cpp
    src/models/qwen4_kernels.cpp
)

target_include_directories(strata_engine_new PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/engine/include
)

target_compile_features(strata_engine_new PUBLIC cxx_std_17)

# 测试程序
add_executable(test_engine_new tests/test_engine.cpp)
target_link_libraries(test_engine_new PRIVATE strata_engine_new)

add_executable(test_qwen4_load tests/test_qwen4_load.cpp)
target_link_libraries(test_qwen4_load PRIVATE strata_engine_new)
