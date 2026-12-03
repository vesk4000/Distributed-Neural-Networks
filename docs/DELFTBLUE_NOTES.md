# DelftBlue-Specific Notes

## GPU Partitions
| Partition | GPU | VRAM | Nodes | Best For |
|-----------|-----|------|-------|----------|
| gpu-v100 | V100S | 32GB | 10 | Legacy, sm_70, faster queue |
| gpu-a100 | A100 | 80GB | 9 | Main, sm_80, tensor cores |
| gpu-a100-small | A100 MIG | 10GB | 1 (28 slices) | Small jobs, fast queue |

## Compilation Flags
```bash
# V100 (Volta)
-arch=sm_70

# A100 (Ampere)
-arch=sm_80

# Auto-detect (if running on target node)
-gpu=cc80  # NVHPC nvc++
```

## NCCL Environment Variables
```bash
export NCCL_P2P_DISABLE=1      # Mandatory: GPUs across NUMA sockets
export NCCL_SHM_DISABLE=1      # Optional: if shared mem causes hangs
export NCCL_SOCKET_IFNAME=ib0  # Use InfiniBand
export NCCL_IB_DISABLE=0       # Enable IB (0=enable, 1=disable)
export NCCL_DEBUG=WARN         # Info/Warn/Error
export NCCL_DEBUG_SUBSYS=ALL   # For deep debugging
```

## Common Errors & Fixes
| Error | Fix |
|-------|-----|
| `ncclInternalError` / hang | `NCCL_P2P_DISABLE=1` |
| `MPI_Init` fails | `srun --mpi=pmix` not `mpirun` |
| `cudaSetDevice` invalid device | Check `--gpus-per-task` matches tasks |
| `module load cuda` version mismatch | Use `nvhpc` for consistent stack |

## Monitoring
```bash
# In job script:
nvidia-smi --query-accounted-apps='gpu_utilization,mem_utilization,max_memory_usage,time' --format=csv

# Live (interactive):
watch -n 1 nvidia-smi
```

## Scratch vs Home
- **Home** (`/home/<netid>`): Small quota, backed up — code, scripts
- **Scratch** (`/scratch/<netid>`: Large, fast, **purged** — build dirs, datasets, logs