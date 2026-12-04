#!/bin/bash
#SBATCH --job-name=dist_matmul_2gpu
#SBATCH --partition=gpu-v100
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-task=1
#SBATCH --mem-per-cpu=4G
#SBATCH --time=00:05:00
#SBATCH --account=education-eemcs-courses-wi4049tu
#SBATCH --output=logs/singlenode_%j.out
#SBATCH --error=logs/singlenode_%j.err

# Environment
module purge
module load 2026 gpu
module load nvhpc

# ============================================================
# NCCL Configuration (REQUIRED for DelftBlue NUMA topology)
# ============================================================
export NCCL_P2P_DISABLE=1       # GPUs on different CPU sockets
export NCCL_SHM_DISABLE=1       # Disable shared memory (cross-NUMA)
export NCCL_SOCKET_IFNAME=^docker0,lo,virbr0  # Auto-detect interface

# ============================================================
# MPI Configuration for NVHPC OpenMPI on SLURM
# ============================================================
export OMPI_MCA_plm=rsh
export OMPI_MCA_btl=vader,tcp,self
export OMPI_MCA_btl_vader_single_copy_mechanism=none
export OMPI_MCA_opal_warn_on_missing_libcuda=0
export PMIX_MCA_gds=hash

# ============================================================
# DEBUG OPTIONS (uncomment to enable)
# ============================================================
# export NCCL_DEBUG=INFO
# export NCCL_DEBUG_SUBSYS=ALL
# export OMPI_MCA_opal_debug=1
# export OMPI_MCA_orte_debug=1

# Binary path
BINARY="${SLURM_SUBMIT_DIR}/build/bin/distributed_matmul"

echo "=== Job started on $(hostname) at $(date) ==="
echo "SLURM_JOB_ID: $SLURM_JOB_ID"
echo "SLURM_NTASKS: $SLURM_NTASKS"
echo "SLURM_NODELIST: $SLURM_NODELIST"
echo "Binary: $BINARY"
ls -la $BINARY
nvidia-smi

# Use mpirun (works with NVHPC OpenMPI on single node)
mpirun -n $SLURM_NTASKS \
    -x NCCL_P2P_DISABLE \
    -x NCCL_SHM_DISABLE \
    -x NCCL_SOCKET_IFNAME \
    -x OMPI_MCA_plm \
    -x OMPI_MCA_btl \
    -x OMPI_MCA_btl_vader_single_copy_mechanism \
    -x OMPI_MCA_opal_warn_on_missing_libcuda \
    -x PMIX_MCA_gds \
    $BINARY

echo "=== Job finished at $(date) ==="