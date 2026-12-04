#!/bin/bash
set -euo pipefail

MODE=${1:-singlenode}
mkdir -p logs

case $MODE in
    singlenode)
        sbatch scripts/run_singlenode.sh
        ;;
    multinode)
        sbatch scripts/run_multinode.sh
        ;;
    diagnose)
        sbatch scripts/run_diagnose.sh
        ;;
    *)
        echo "Usage: $0 [singlenode|multinode|diagnose]"
        exit 1
        ;;
esac