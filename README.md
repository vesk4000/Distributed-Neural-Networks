# Distributed Neural Network MVP — DelftBlue

Minimal CUDA + MPI + NCCL prototype: 2 GPUs multiply matrices, all-gather products, rank 0 sums them.

**Status: ✅ Working on DelftBlue (single-node, 2 GPUs)**

---

## Quick Start (on DelftBlue login node)

```bash
# 1. Go to scratch (fast I/O, large quota)
cd /scratch/<your-netid>

# 2. Clone repo
git clone <this-repo>
cd Distributed-Neural-Networks

# 3. Build (login node)
module load 2026 gpu nvhpc cmake
./scripts/build.sh release 70   # V100 (sm_70)
# or for A100:
# ./scripts/build.sh release 80

# 4. Submit job (2 GPUs on 1 node)
./scripts/submit.sh run

# 5. Check output
squeue -u <netid>
cat logs/run_<jobid>.out
```

---

## Expected Output

```
=== Job started on gpu004.ethernet.delftblue ===
[Rank 0] Using GPU 0
[Rank 1] Using GPU 1
[Rank 0] C1 (A1*B1): max error = 0.000004 PASS
[Rank 0] C2 (A2*B2): max error = 0.000003 PASS
[Rank 0] Sum of all 4 products computed (first 5: -0.2035 6.1513 0.5364 -9.2610 5.2046 )
=== Job finished ===
```

---

## What This Validates

| Component | Status |
|-----------|--------|
| MPI initialization (`MPI_Init`) | ✅ |
| CUDA device assignment per rank | ✅ |
| NCCL bootstrap via MPI (`ncclUniqueId`) | ✅ |
| CUDA kernel launch (matrix multiply) | ✅ |
| NCCL `AllGather` (2 GPUs → 1 GPU) | ✅ |
| Result verification (GPU vs CPU) | ✅ |
| DelftBlue SLURM syntax (`--gpus-per-task`) | ✅ |
| NCCL NUMA workarounds (`P2P_DISABLE`) | ✅ |

---

## Key DelftBlue Settings

| Setting | Value | Why |
|---------|-------|-----|
| `--gpus-per-task=1` | Required | DelftBlue rejects `--gres`/`--gpus` |
| `NCCL_P2P_DISABLE=1` | Required | GPUs on different NUMA sockets |
| `NCCL_SHM_DISABLE=1` | Required | Cross-NUMA shared memory fails |
| `mpirun` (not `srun`) | Required | NVHPC OpenMPI doesn't support SLURM PMIx |
| `module load nvhpc` | Required | CUDA + MPI + NCCL in one |
| `sm_70` / `sm_80` | V100 / A100 | Set via `-DCMAKE_CUDA_ARCHITECTURES` |

---

## Education Account Limits

- **Max GPUs**: 2 (single-node only)
- **Max CPUs**: 64 (fits 1 node)
- **Max Nodes**: 2 (but multi-node requires SSH keys not configured)
- **Partition**: `gpu-v100` (10 nodes, faster queue) or `gpu-a100` (9 nodes)

---

## Build Script

```bash
# Normal incremental build
./scripts/build.sh release 70

# Force clean (switching arch, debug/release)
./scripts/build.sh release 80 --clean
```

---

## Project Structure

```
Distributed-Neural-Networks/
├── CMakeLists.txt          # Build config (CUDA, MPI, NCCL)
├── README.md               # This file
├── .gitignore
├── docs/
│   └── DELFTBLUE_NOTES.md  # Cluster-specific reference
├── scripts/
│   ├── build.sh            # Build wrapper (loads modules, runs cmake)
│   ├── run.sh              # SLURM batch script (2 GPUs, 1 node)
│   └── submit.sh           # Submit wrapper: ./scripts/submit.sh run
└── src/
    ├── main.cu             # Entry: MPI→NCCL→compute→AllGather→verify
    ├── matrix_mul.cu/.h    # Tiled GEMM kernel
    ├── nccl_utils.h        # NCCL bootstrap via MPI
    ├── mpi_utils.h         # MPI error checking
    └── verify.h            # CPU verification
```

---

## Extending (for when you get research access)

- **4 GPUs single-node**: Change `--ntasks=4` in SLURM script
- **Multi-node**: Requires `module load 2026 cpu openmpi` + `srun --mpi=pmix` (NVHPC MPI doesn't support PMIx)
- **Tensor cores**: Replace GEMM with `wmma`/`mma.h` for A100
- **Overlap compute/comm**: Split matrices → pipeline with CUDA streams
- **Real NN layers**: Replace matmul with conv/linear + all-reduce gradients

---

## Debugging

Uncomment in `scripts/run.sh`:
```bash
export NCCL_DEBUG=INFO
export NCCL_DEBUG_SUBSYS=ALL
export OMPI_MCA_opal_debug=1
export OMPI_MCA_orte_debug=1
```

---

## Why Not Multi-Node?

DelftBlue's NVHPC module provides an OpenMPI build **without PMIx support** (required for `srun --mpi=pmix`), and compute nodes **lack passwordless SSH** (required for `mpirun` multi-node). This is a cluster configuration issue, not a code issue. The education account's 2-GPU limit also makes multi-node pointless.