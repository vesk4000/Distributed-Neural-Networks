#!/bin/bash
#SBATCH --job-name=dist_matmul_2node
#SBATCH --partition=gpu-v100
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --gpus-per-task=1
#SBATCH --mem-per-cpu=4G
#SBATCH --time=00:30:00
#SBATCH --account=education-eemcs-courses-wi4049tu
#SBATCH --output=logs/multinode_%j.out
#SBATCH --error=logs/multinode_%j.err

module purge
module load 2026 gpu
module load nvhpc

export NCCL_P2P_DISABLE=1
export NCCL_SHM_DISABLE=1
export NCCL_SOCKET_IFNAME=ib0
export NCCL_IB_DISABLE=0
export NCCL_DEBUG=WARN

BINARY=./build/bin/distributed_matmul

echo "=== Multi-node job on $(scontrol show hostnames $SLURM_JOB_NODELIST) ==="
srun --mpi=pmix $BINARY