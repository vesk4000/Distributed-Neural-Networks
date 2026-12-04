#!/bin/bash
# Build wrapper — run ON LOGIN NODE
# Usage: ./scripts/build.sh [debug|release] [arch] [--clean]
#   arch: 70 (V100), 80 (A100), "70;80" (both)

set -euo pipefail

MODE=${1:-release}
ARCH=${2:-70;80}
CLEAN=false

# Check for --clean flag
for arg in "$@"; do
    if [[ "$arg" == "--clean" ]]; then
        CLEAN=true
    fi
done

# DelftBlue module setup
module purge
module load 2026 gpu nvhpc cmake

BUILD_DIR="build"

# Clean if requested or if CMakeCache doesn't exist (first build)
if [[ "$CLEAN" == true ]] || [[ ! -f "${BUILD_DIR}/CMakeCache.txt" ]]; then
    echo "Cleaning build directory..."
    rm -rf "${BUILD_DIR}"
fi

# Configure (only re-runs if needed)
cmake -B ${BUILD_DIR} \
    -DCMAKE_BUILD_TYPE=${MODE^^} \
    -DCMAKE_CUDA_ARCHITECTURES=${ARCH} \
    .

# Build
cmake --build ${BUILD_DIR} -j$(nproc)

echo "Build complete. Binary at: ${BUILD_DIR}/bin/distributed_matmul"