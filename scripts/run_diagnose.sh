#!/bin/bash
#SBATCH --job-name=mpi_diagnose
#SBATCH --partition=gpu-v100
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-task=1
#SBATCH --mem-per-cpu=4G
#SBATCH --time=00:01:00
#SBATCH --account=education-eemcs-courses-wi4049tu
#SBATCH --output=logs/diagnose_%j.out
#SBATCH --error=logs/diagnose_%j.err

# Environment
module purge
module load 2026 gpu
module load nvhpc

# ============ DEBUGGING ENABLED ============
export NCCL_DEBUG=INFO
export NCCL_DEBUG_SUBSYS=ALL
export NCCL_P2P_DISABLE=1
export NCCL_SHM_DISABLE=1
export NCCL_SOCKET_IFNAME=^docker0,lo,virbr0
export NCCL_IB_DISABLE=1

# MPI Configuration for NVHPC OpenMPI on SLURM
export OMPI_MCA_plm=rsh
export OMPI_MCA_btl=vader,tcp,self
export OMPI_MCA_btl_vader_single_copy_mechanism=none
export OMPI_MCA_opal_warn_on_missing_libcuda=0
export PMIX_MCA_gds=hash
export OMPI_MCA_opal_debug=1
export OMPI_MCA_orte_debug=1

# Binary path
BINARY="${SLURM_SUBMIT_DIR}/build/bin/distributed_matmul"

echo "=== MPI Diagnostics Started on $(hostname) at $(date) ==="
echo "SLURM_JOB_ID: $SLURM_JOB_ID"
echo "SLURM_NTASKS: $SLURM_NTASKS"
echo "SLURM_NODELIST: $SLURM_NODELIST"
echo "SLURM_SUBMIT_DIR: $SLURM_SUBMIT_DIR"
echo "Binary: $BINARY"
ls -la $BINARY
nvidia-smi

echo ""
echo "=== Network interfaces ==="
ip link show

echo ""
echo "=== Test 1: Check MPI installation ==="
which mpirun
mpirun --version

echo ""
echo "=== Test 2: Simple MPI hello world (mpirun) ==="
mpirun -n 2 hostname

echo ""
echo "=== Test 3: Simple MPI hello world (srun) ==="
srun --export=ALL hostname

echo ""
echo "=== Test 4: Check binary dependencies ==="
ldd $BINARY

echo ""
echo "=== Test 5: Run binary with mpirun (WITH DEBUG NCCL SETTINGS) ==="
mpirun -n 2 \
    -x NCCL_DEBUG -x NCCL_DEBUG_SUBSYS \
    -x NCCL_P2P_DISABLE -x NCCL_SHM_DISABLE \
    -x NCCL_SOCKET_IFNAME -x NCCL_IB_DISABLE \
    $BINARY 2>&1 || echo "mpirun failed with exit code $?"

echo ""
echo "=== Test 6: Run binary with srun ==="
srun --export=ALL $BINARY 2>&1 || echo "srun failed with exit code $?"

echo ""
echo "=== MPI Diagnostics Finished at $(date) ==="