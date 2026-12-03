#pragma once
#include <nccl.h>
#include <mpi.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

inline void nccl_check(ncclResult_t err, const char* file, int line) {
    if (err != ncclSuccess) {
        fprintf(stderr, "NCCL Error %s:%d: %s\n", file, line, ncclGetErrorString(err));
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}
#define NCCL_CHECK(call) nccl_check(call, __FILE__, __LINE__)

struct NCCLContext {
    ncclComm_t comm = nullptr;
    int rank = -1;
    int size = -1;
    int local_rank = -1;  // GPU index on this node
};

inline NCCLContext nccl_init(MPI_Comm mpi_comm) {
    NCCLContext ctx;
    MPI_CHECK(MPI_Comm_rank(mpi_comm, &ctx.rank));
    MPI_CHECK(MPI_Comm_size(mpi_comm, &ctx.size));

    // Each rank gets one GPU
    int ngpus;
    cudaGetDeviceCount(&ngpus);
    ctx.local_rank = ctx.rank % ngpus;
    cudaSetDevice(ctx.local_rank);

    // Bootstrap NCCL via MPI
    ncclUniqueId id;
    if (ctx.rank == 0) NCCL_CHECK(ncclGetUniqueId(&id));
    MPI_CHECK(MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0, mpi_comm));

    NCCL_CHECK(ncclCommInitRank(&ctx.comm, ctx.size, id, ctx.rank));
    return ctx;
}

inline void nccl_finalize(NCCLContext& ctx) {
    if (ctx.comm) ncclCommDestroy(ctx.comm);
}