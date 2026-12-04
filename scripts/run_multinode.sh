#!/bin/bash
#SBATCH --job-name=dist_matmul_2node
#SBATCH --partition=gpu-v100
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-task=1
#SBATCH --mem-per-cpu=2G
#SBATCH --time=00:01:00
#SBATCH --account=education-eemcs-courses-wi4049tu
#SBATCH --output=logs/multinode_%j.out
#SBATCH --error=logs/multinode_%j.err

# Environment
module purge
module load 2026 gpu
module load nvhpc

# NCCL Configuration (CRITICAL for DelftBlue NUMA topology)
export NCCL_DEBUG=INFO
export NCCL_DEBUG_SUBSYS=ALL
export NCCL_P2P_DISABLE=1
export NCCL_SHM_DISABLE=1
export NCCL_SOCKET_IFNAME=^docker0,lo,virbr0
export NCCL_IB_DISABLE=1

# MPI Configuration for NVHPC OpenMPI
export OMPI_MCA_plm=rsh
export OMPI_MCA_btl=vader,tcp,self
export OMPI_MCA_btl_vader_single_copy_mechanism=none
export OMPI_MCA_opal_warn_on_missing_libcuda=0
export PMIX_MCA_gds=hash
export OMPI_MCA_opal_debug=1
export OMPI_MCA_orte_debug=1

# Binary path
BINARY="${SLURM_SUBMIT_DIR}/build/bin/distributed_matmul"

echo "=== Multi-node Job started on $(hostname) at $(date) ==="
echo "SLURM_JOB_ID: $SLURM_JOB_ID"
echo "SLURM_NTASKS: $SLURM_NTASKS"
echo "SLURM_NODELIST: $SLURM_NODELIST"
echo "SLURM_SUBMIT_DIR: $SLURM_SUBMIT_DIR"
echo "Binary: $BINARY"
ls -la $BINARY
nvidia-smi

echo "=== Network interfaces ==="
ip link show

# Generate hostfile from SLURM nodelist
HOSTFILE="/tmp/hostfile_${SLURM_JOB_ID}"
scontrol show hostnames $SLURM_NODELIST > $HOSTFILE
echo "=== Hostfile ==="
cat $HOSTFILE

# Use srun to launch mpirun with the hostfile
# srun launches one process on the first node, which then uses mpirun to spawn across all nodes
srun -n 1 -N 1 mpirun -n $SLURM_NTASKS \
    -hostfile $HOSTFILE \
    -x NCCL_DEBUG \
    -x NCCL_DEBUG_SUBSYS \
    -x NCCL_P2P_DISABLE \
    -x NCCL_SHM_DISABLE \
    -x NCCL_SOCKET_IFNAME \
    -x NCCL_IB_DISABLE \
    -x OMPI_MCA_plm \
    -x OMPI_MCA_btl \
    -x OMPI_MCA_btl_vader_single_copy_mechanism \
    -x OMPI_MCA_opal_warn_on_missing_libcuda \
    -x PMIX_MCA_gds \
    -x OMPI_MCA_opal_debug \
    -x OMPI_MCA_orte_debug \
    $BINARY

rm -f $HOSTFILE

echo "=== Job finished at $(date) ==="