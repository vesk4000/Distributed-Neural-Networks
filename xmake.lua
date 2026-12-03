-- xmake.lua
-- Distributed Matrix Multiply + NCCL MVP
-- DelftBlue: module load 2026 gpu nvhpc && xmake

set_languages("cxx23")
set_arch("x86_64")
set_toolchains("clang")

add_rules("mode.debug", "mode.release")
add_rules("cuda")

-- Target architectures: V100 (sm_70), A100 (sm_80)
-- Override with: xmake f --cudacodes=sm_80
set_cudacodes("sm_70", "sm_80")

-- Find dependencies (MPI, CUDA, NCCL from NVHPC module)
find_package("mpi", {required = true})
find_package("cuda", {required = true})
find_package("nccl", {required = true, system = true})

target("distributed_matmul")
    set_kind("binary")
    add_files("src/main.cu")
    add_files("src/matrix_mul.cu")
    add_files("src/nccl_utils.cu")
    add_files("src/mpi_utils.cpp")
    add_files("src/verify.cpp")

    -- C++23 modules support
    set_policy("build.c++.modules", true)
    add_cxxflags("-fmodules-ts", "-std=c++23")
    add_cuflags("-std=c++23")

    -- Packages
    add_packages("mpi", "cuda", "nccl")
    add_links("nccl")

    -- Compiler flags
    add_cxxflags("-Wall", "-Wextra", "-O3")
    add_cuflags("-O3", "-lineinfo", "-use_fast_math")

    -- NVHPC paths (when module loaded)
    if os.getenv("NVHPC_ROOT") then
        add_includedirs("$(env NVHPC_ROOT)/comm_libs/mpi/include")
        add_includedirs("$(env NVHPC_ROOT)/comm_libs/nccl/include")
        add_linkdirs("$(env NVHPC_ROOT)/comm_libs/mpi/lib")
        add_linkdirs("$(env NVHPC_ROOT)/comm_libs/nccl/lib")
        add_rpathdirs("$(env NVHPC_ROOT)/comm_libs/mpi/lib")
        add_rpathdirs("$(env NVHPC_ROOT)/comm_libs/nccl/lib")
    end

    -- Output directory
    set_targetdir("$(buildir)/bin")