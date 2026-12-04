#!/bin/bash
# Build wrapper — run ON LOGIN NODE
# Usage: ./scripts/build.sh [debug|release] [arch]
#   arch: sm_70 (V100), sm_80 (A100), or "70;80" for both

set -euo pipefail

MODE=${1:-release}
ARCH=${2:-70;80}

# DelftBlue module setup
module purge
module load 2026 gpu nvhpc cmake

# Build directory
BUILD_DIR="build"

# Configure
cmake -B ${BUILD_DIR} \
    -DCMAKE_BUILD_TYPE=${MODE^^} \
    -DCMAKE_CUDA_ARCHITECTURES=${ARCH} \
    .

# Build
cmake --build ${BUILD_DIR} -j$(nproc)

echo "Build complete. Binary at: ${BUILD_DIR}/bin/distributed_matmul"