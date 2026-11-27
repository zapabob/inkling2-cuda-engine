cmake_minimum_required(VERSION 3.28)
project(inkling2_cuda_engine VERSION 1.0.0 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)

# Target Blackwell RTX 5060 Ti (sm_120a) with CUDA 13.5 native Tensor Core PTX
set(CMAKE_CUDA_ARCHITECTURES 120a)

find_package(CUDAToolkit 13.5 REQUIRED)

add_library(inkling2_core STATIC
    src/logging.cpp
    src/os_runtime.cpp
    src/strata_format.cpp
    src/tiered_cache.cpp
    src/tokenizer.cpp
    src/cuda_kernels.cu
    src/engine.cpp
)

target_include_directories(inkling2_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CUDAToolkit_INCLUDE_DIRS}
    ${CUDAToolkit_INCLUDE_DIRS}/cccl
)

target_link_libraries(inkling2_core PUBLIC
    CUDA::cudart
    CUDA::cublas
    CUDA::cublasLt
    bcrypt
    advapi32
)

target_compile_definitions(inkling2_core PUBLIC
    NOMINMAX
    WIN32_LEAN_AND_MEAN
    _CRT_SECURE_NO_WARNINGS
)

target_compile_options(inkling2_core PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:/W4 /O2 /Oi /Ot /arch:AVX2 /MP /utf-8 /EHsc /permissive->
    $<$<COMPILE_LANGUAGE:CUDA>:
        --use_fast_math
        -O3
        --expt-relaxed-constexpr
        --generate-line-info
        -Xcompiler=/W3,/O2,/arch:AVX2,/utf-8,/EHsc
        -gencode=arch=compute_120a,code=sm_120a
    >
)

set_target_properties(inkling2_core PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
)

add_executable(inkling2-engine src/main.cpp)
target_link_libraries(inkling2-engine PRIVATE inkling2_core)
target_compile_options(inkling2-engine PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:/W4 /O2 /arch:AVX2 /utf-8 /EHsc /permissive->
)

add_executable(inkling2-tests tests/test_engine.cpp)
target_link_libraries(inkling2-tests PRIVATE inkling2_core)
target_compile_options(inkling2-tests PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:/W4 /O2 /arch:AVX2 /utf-8 /EHsc /permissive->
)
