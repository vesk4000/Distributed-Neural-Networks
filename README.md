# Distributed Neural Network MVP — DelftBlue

Minimal CUDA + MPI + NCCL prototype: 2 GPUs multiply matrices, all-gather products, rank 0 sums them.

## Quick Start (on DelftBlue login node)

```bash
# 1. Clone to scratch (faster I/O, more space)
cd /scratch/<your-netid>
git clone <this-repo>
cd distributed-neural-networks

# 2. Build (login node)
module load 2026 gpu nvhpc cmake
./scripts/build.sh release 70   # V100 (sm_70)
# or
./scripts/build.sh release 80   # A100 (sm_80)
# or both:
./scripts/build.sh release "70;80"

# 3. Submit job (2 GPUs on 1 node)
./scripts/submit.sh singlenode

# 4. Check output
cat logs/singlenode_<jobid>.out
```

## Build Script Options
```bash
./scripts/build.sh [debug|release] [arch]
# arch: 70 (V100), 80 (A100), "70;80" (both)
```

## Expected Output
```
[Rank 0] Using GPU 0
[Rank 1] Using GPU 1
[Rank 0] C1 (A1*B1): max error = 0.000012 PASS
[Rank 0] C2 (A2*B2): max error = 0.000009 PASS
[Rank 0] Sum of all 4 products computed (first 5: 1.2345 -0.5678 ...)
```

## Key DelftBlue Settings
| Setting | Value | Why |
|---------|-------|-----|
| `--gpus-per-task=1` | Required | DelftBlue rejects `--gres`/`--gpus` |
| `NCCL_P2P_DISABLE=1` | Required | GPUs on different NUMA sockets |
| `srun --mpi=pmix` | Required | Proper MPI launch via SLURM |
| `module load nvhpc` | Recommended | CUDA + MPI + NCCL in one |
| `sm_70` / `sm_80` | V100 / A100 | Set via `-DCMAKE_CUDA_ARCHITECTURES` |

## Education Account Limits
- Max 64 cores / 2 GPUs per job
- Max walltime: 24h (education share)
- Use `--account=education-eemcs-courses-wi4049tu`

## Extending
- Add more collectives: `ncclReduce`, `ncclAllReduce`, `ncclReduceScatter`
- Overlap compute/comm with CUDA streams
- Add tensor cores (`wmma`/`mma.h`) for A100
- Scale to 4 GPUs (single node) or multi-node
- Real NN: Replace matmul with conv/linear layers