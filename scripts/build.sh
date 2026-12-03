#!/bin/bash
# Build wrapper — run ON LOGIN NODE
# Usage: ./scripts/build.sh [debug|release]

set -euo pipefail

MODE=${1:-release}

# DelftBlue module setup
module purge
module load 2026 gpu
module load nvhpc

# Build
xmake build -m $MODE

echo "Build complete. Binary at: $(xmake output -t binary distributed_matmul 2>/dev/null || echo './build/bin/distributed_matmul')"