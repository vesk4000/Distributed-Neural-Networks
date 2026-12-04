#!/bin/bash
set -euo pipefail

MODE=${1:-run}
mkdir -p logs

case $MODE in
    run)
        sbatch scripts/run.sh
        ;;
    *)
        echo "Usage: $0 [run]"
        echo "  run  - 2 GPUs on 1 node (education account limit)"
        exit 1
        ;;
esac