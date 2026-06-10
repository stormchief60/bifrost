cmake_minimum_required(VERSION 3.21)
project(bifrost LANGUAGES CXX)

# ── Find ROCm / HIP ───────────────────────────────────────────────────────────
list(APPEND CMAKE_PREFIX_PATH /opt/rocm)
find_package(hip REQUIRED)
find_package(Python3 COMPONENTS Interpreter Development REQUIRED)

# pybind11
include(FetchContent)
FetchContent_Declare(pybind11 URL https://github.com/pybind/pybind11/archive/v2.13.1.tar.gz)
FetchContent_MakeAvailable(pybind11)

# ── HIP kernels → shared library ─────────────────────────────────────────────
set(KERNEL_SOURCES
    src/kernels/matmul.hip
    src/kernels/attention.hip
    src/kernels/normalization.hip
    src/kernels/activations.hip
    src/kernels/optimizer.hip
)

set_source_files_properties(${KERNEL_SOURCES} PROPERTIES LANGUAGE HIP)

add_library(bifrost_kernels STATIC ${KERNEL_SOURCES})
target_include_directories(bifrost_kernels PUBLIC src/kernels)
target_compile_options(bifrost_kernels PRIVATE
    --offload-arch=gfx1201        # RX 9070 XT
    -O3
    -ffast-math
    -mwavefrontsize64             # AMD wavefront = 64 threads
)
set_target_properties(bifrost_kernels PROPERTIES
    POSITION_INDEPENDENT_CODE ON
)

# ── Python extension ──────────────────────────────────────────────────────────
pybind11_add_module(bifrost_cuda src/bindings/bindings.cpp)
target_link_libraries(bifrost_cuda PRIVATE bifrost_kernels hip::host)
target_include_directories(bifrost_cuda PRIVATE src/kernels)

install(TARGETS bifrost_cuda DESTINATION ${Python3_SITEARCH})
