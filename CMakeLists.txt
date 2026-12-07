cmake_minimum_required(VERSION 3.28)
# sm_120a keeps the native Blackwell Tensor Core paths; sm_86 builds the
# software NVFP4 fallbacks so the engine also runs on RTX 3080-class GPUs.
set(CMAKE_CUDA_ARCHITECTURES "86-real;120a-real")
project(inkling2_cuda_engine VERSION 1.5.5 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)

set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)

find_package(CUDAToolkit 13.5 REQUIRED)
if(NOT CUDAToolkit_VERSION VERSION_LESS 13.6)
    message(FATAL_ERROR "The Inkling2 validation baseline requires CUDA 13.5")
endif()

if(WIN32)
    set(os_runtime src/os_runtime.cpp)
    set(os_libraries bcrypt advapi32)
elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    find_package(OpenSSL 3 REQUIRED COMPONENTS Crypto)
    find_package(PkgConfig REQUIRED)
    pkg_check_modules(URING REQUIRED IMPORTED_TARGET liburing)
    set(os_runtime src/os_runtime_linux.cpp)
    set(os_libraries OpenSSL::Crypto PkgConfig::URING ${CMAKE_DL_LIBS})
else()
    message(FATAL_ERROR "Inkling2 supports Windows and Linux")
endif()

set(core_sources
    src/logging.cpp
    ${os_runtime}
    src/strata_format.cpp
    src/tiered_cache.cpp
    src/expert_scratch.cpp
    src/tokenizer.cpp
    src/lora_adapter.cpp
    src/cuda_kernels.cu
    src/engine.cpp
)
# Only the companion vocabulary kernel and the verified full-rate GEMM run on sm_86.
# Keep the primary sm_120a ISA isolated.
add_library(inkling2_ampere STATIC src/ampere_head.cu src/ampere_gemm.cu)
set_target_properties(inkling2_ampere PROPERTIES CUDA_ARCHITECTURES 86-real)
target_compile_options(inkling2_ampere PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math>")
if(MSVC)
    target_compile_options(inkling2_ampere PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8,/EHsc>")
endif()
target_include_directories(inkling2_ampere PRIVATE include)
target_link_libraries(inkling2_ampere PUBLIC CUDA::cudart)
add_library(inkling2_core STATIC ${core_sources})

if(MSVC AND CMAKE_GENERATOR MATCHES "Ninja")
    # Localised MSVC /showIncludes output can leave Ninja with an empty dependency set.
    file(GLOB public_headers CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/include/inkling2/*.hpp"
                                               "${CMAKE_CURRENT_SOURCE_DIR}/include/inkling2/*.cuh")
    set_property(SOURCE src/ampere_head.cu tests/test_engine.cpp APPEND PROPERTY OBJECT_DEPENDS
                 "${CMAKE_CURRENT_SOURCE_DIR}/third_party/rtx3080/cuda_runtime_utils.hpp")
    set_property(SOURCE src/ampere_head.cu APPEND PROPERTY OBJECT_DEPENDS
                 "${CMAKE_CURRENT_SOURCE_DIR}/third_party/rtx3080/warp_sum.cuh")
    set_property(SOURCE src/ampere_gemm.cu APPEND PROPERTY OBJECT_DEPENDS
                 "${CMAKE_CURRENT_SOURCE_DIR}/include/inkling2/ampere_gemm.hpp")
    set_property(SOURCE ${os_runtime} APPEND PROPERTY OBJECT_DEPENDS
                 "${CMAKE_CURRENT_SOURCE_DIR}/src/primary_cuda_device.hpp")
    set_property(SOURCE ${core_sources} src/ampere_head.cu src/main.cpp tests/test_engine.cpp APPEND
                 PROPERTY OBJECT_DEPENDS "${public_headers}")
endif()

target_include_directories(inkling2_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CUDAToolkit_INCLUDE_DIRS}
    ${CUDAToolkit_INCLUDE_DIRS}/cccl
)

target_link_libraries(inkling2_core PUBLIC
    CUDA::cudart
    inkling2_ampere
    ${os_libraries}
)

if(MSVC)
    target_compile_definitions(inkling2_core PUBLIC NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)
    set(host_options /W4 /O2 /arch:AVX2 /utf-8 /EHsc /permissive-)
    set(cuda_host_options /W3,/O2,/arch:AVX2,/utf-8,/EHsc)
else()
    set(host_options -Wall -Wextra -Wpedantic -mavx2)
    set(cuda_host_options -Wall,-Wextra,-mavx2)
endif()

target_compile_options(inkling2_core PRIVATE
    "$<$<COMPILE_LANGUAGE:CXX>:${host_options}>"
    "$<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math;-O3;--expt-relaxed-constexpr;--generate-line-info;-Xcompiler=${cuda_host_options}>"
)

set_target_properties(inkling2_core PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
)

add_executable(inkling2-engine src/main.cpp)
target_compile_definitions(inkling2-engine PRIVATE INKLING2_VERSION="${PROJECT_VERSION}")
target_link_libraries(inkling2-engine PRIVATE inkling2_core)
target_compile_options(inkling2-engine PRIVATE ${host_options})
install(TARGETS inkling2-engine RUNTIME DESTINATION bin)

add_executable(inkling2-tests tests/test_engine.cpp)
target_link_libraries(inkling2-tests PRIVATE inkling2_core)
target_compile_options(inkling2-tests PRIVATE ${host_options})
enable_testing()
add_test(NAME inkling2_cuda_sm120a COMMAND inkling2-tests)
add_test(NAME inkling2_companion_sm86 COMMAND inkling2-tests --ampere-head)
set_tests_properties(inkling2_companion_sm86 PROPERTIES SKIP_RETURN_CODE 77 ENVIRONMENT "INKLING2_AMPERE_HEAD=1")
add_test(NAME inkling2_ampere_gemm_sm86 COMMAND inkling2-tests --ampere-gemm)
set_tests_properties(inkling2_ampere_gemm_sm86 PROPERTIES SKIP_RETURN_CODE 77)
set(INKLING2_RELEASE_MODEL "" CACHE FILEPATH "Original SQ-10 fixture for the GPU release suite")
if(INKLING2_RELEASE_MODEL)
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    add_test(NAME inkling2_sq10_directory COMMAND inkling2-tests --sq10-directory "${INKLING2_RELEASE_MODEL}")
    add_test(NAME inkling2_sq10_reference COMMAND ${Python3_EXECUTABLE}
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/sq10_release.py" $<TARGET_FILE:inkling2-engine> "${INKLING2_RELEASE_MODEL}")
    set_tests_properties(inkling2_sq10_reference PROPERTIES TIMEOUT 630 RUN_SERIAL TRUE)
endif()
