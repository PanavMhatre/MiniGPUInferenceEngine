cmake_minimum_required(VERSION 3.18)

project(MiniGPUInferenceEngine LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(MGE_ENABLE_CUDA "Build CUDA kernels and GPU engine (requires nvcc + NVIDIA GPU)" ON)

include(CheckLanguage)
check_language(CUDA)

if(MGE_ENABLE_CUDA AND CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES 70 75 80 86 89 90)
    endif()
    set(MGE_HAVE_CUDA TRUE)
    message(STATUS "CUDA compiler found: building GPU kernels and engine")
else()
    set(MGE_HAVE_CUDA FALSE)
    message(WARNING "No CUDA compiler found (or MGE_ENABLE_CUDA=OFF) - building CPU-only reference "
                     "implementation. GPU kernels/engine/benchmarks will be skipped. See README.md "
                     "for remote GPU setup instructions.")
endif()

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

# --- CPU reference implementation (always built, no CUDA required) ---
add_library(mge_cpu STATIC
    src/cpu/matmul_cpu.cpp
    src/cpu/activations_cpu.cpp
    src/cpu/model_io.cpp
)
target_include_directories(mge_cpu PUBLIC include)

add_executable(bench_cpu src/apps/bench_cpu_main.cpp)
target_link_libraries(bench_cpu PRIVATE mge_cpu)

# --- GPU engine (only built when a CUDA compiler is available) ---
if(MGE_HAVE_CUDA)
    add_library(mge_cuda STATIC
        src/cuda/matmul_naive.cu
        src/cuda/matmul_tiled.cu
        src/cuda/matmul_optimized.cu
        src/cuda/elementwise.cu
        src/cuda/softmax.cu
        src/cuda/reduction.cu
        src/cuda/engine.cu
        src/cuda/batch_engine.cu
    )
    target_include_directories(mge_cuda PUBLIC include)
    set_target_properties(mge_cuda PROPERTIES CUDA_SEPARABLE_COMPILATION ON)

    add_executable(bench_matmul src/apps/bench_matmul_main.cu)
    target_link_libraries(bench_matmul PRIVATE mge_cuda mge_cpu)

    add_executable(run_inference src/apps/run_inference_main.cu)
    target_link_libraries(run_inference PRIVATE mge_cuda mge_cpu)

    add_executable(bench_inference src/apps/bench_inference_main.cu)
    target_link_libraries(bench_inference PRIVATE mge_cuda mge_cpu)
endif()

enable_testing()
add_subdirectory(tests)
