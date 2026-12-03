# CMakeLists.txt
# Distributed Matrix Multiply + NCCL MVP
# DelftBlue: module load 2026 gpu nvhpc cmake && cmake -B build -DCMAKE_CUDA_ARCHITECTURES=70 . && cmake --build build -j

cmake_minimum_required(VERSION 3.20)
project(distributed_matmul LANGUAGES CXX CUDA)

# C++20 (NVHPC nvcc doesn't support C++23 yet)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Default architectures: V100 (sm_70) and A100 (sm_80)
# Override with: -DCMAKE_CUDA_ARCHITECTURES=80
if(NOT CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 70 80)
endif()

# Policies for modern CUDA
cmake_policy(SET CMP0105 NEW)  # CUDA runtime library selection
cmake_policy(SET CMP0118 NEW)  # CUDA standard

# Find dependencies
find_package(MPI REQUIRED)
find_package(CUDA REQUIRED)

# Find NCCL manually (NVHPC doesn't provide CMake config)
set(NCCL_ROOT "$ENV{NVHPC_ROOT}/comm_libs/nccl")
if(EXISTS "${NCCL_ROOT}/include/nccl.h" AND EXISTS "${NCCL_ROOT}/lib/libnccl.so")
    message(STATUS "Found NCCL at: ${NCCL_ROOT}")
else()
    # Fallback: try common locations
    set(NCCL_ROOT "/usr/local/nccl" CACHE PATH "NCCL root directory")
endif()

find_path(NCCL_INCLUDE_DIR nccl.h PATHS ${NCCL_ROOT}/include)
find_library(NCCL_LIBRARY nccl PATHS ${NCCL_ROOT}/lib)

if(NOT NCCL_INCLUDE_DIR OR NOT NCCL_LIBRARY)
    message(FATAL_ERROR "NCCL not found. Ensure 'module load nvhpc' is loaded.")
endif()

message(STATUS "NCCL include: ${NCCL_INCLUDE_DIR}")
message(STATUS "NCCL library: ${NCCL_LIBRARY}")

# Executable - note: mpi_utils.h and nccl_utils.h are header-only
add_executable(distributed_matmul
    src/main.cu
    src/matrix_mul.cu
    src/verify.cpp
)

# Include directories
target_include_directories(distributed_matmul PRIVATE ${NCCL_INCLUDE_DIR})

# Compile options
target_compile_options(distributed_matmul PRIVATE
    -Wall -Wextra -O3
    $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo -use_fast_math>
)

# Link libraries - use raw library names for NVHPC
target_link_libraries(distributed_matmul PRIVATE
    MPI::MPI_CXX
    cudart
    ${NCCL_LIBRARY}
)

# CUDA separable compilation (faster incremental builds)
set_target_properties(distributed_matmul PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
)

# Output directory
set_target_properties(distributed_matmul PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
)