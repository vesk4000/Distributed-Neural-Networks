#include <mpi.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <random>

#include "mpi_utils.h"
#include "nccl_utils.h"
#include "matrix_mul.h"
#include "verify.cpp"

#define CUDA_CHECK(call) do { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA Error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        MPI_Abort(MPI_COMM_WORLD, 1); \
    } \
} while(0)

int main(int argc, char** argv) {
    MPI_CHECK(MPI_Init(&argc, &argv));

    // Matrix dimensions (small for testing)
    const int M = 128, N = 128, K = 128;
    const int elems = M * N;
    const size_t bytes = elems * sizeof(float);

    // NCCL init
    NCCLContext ctx = nccl_init(MPI_COMM_WORLD);
    printf("[Rank %d] Using GPU %d\n", ctx.rank, ctx.local_rank);

    // Host data: each rank has 2 input matrices
    std::vector<float> h_A1(elems), h_B1(elems), h_A2(elems), h_B2(elems);
    std::mt19937 rng(42 + ctx.rank);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (auto& v : h_A1) v = dist(rng);
    for (auto& v : h_B1) v = dist(rng);
    for (auto& v : h_A2) v = dist(rng);
    for (auto& v : h_B2) v = dist(rng);

    // Device allocations
    float *d_A1, *d_B1, *d_A2, *d_B2;
    float *d_C1, *d_C2;           // Products (local)
    float *d_all_products;        // All-gather receive buffer

    CUDA_CHECK(cudaMalloc(&d_A1, bytes));
    CUDA_CHECK(cudaMalloc(&d_B1, bytes));
    CUDA_CHECK(cudaMalloc(&d_A2, bytes));
    CUDA_CHECK(cudaMalloc(&d_B2, bytes));
    CUDA_CHECK(cudaMalloc(&d_C1, bytes));
    CUDA_CHECK(cudaMalloc(&d_C2, bytes));

    // For all-gather: each rank sends 2 products, receives 2*size products
    const int total_products = 2 * ctx.size;
    CUDA_CHECK(cudaMalloc(&d_all_products, total_products * bytes));

    CUDA_CHECK(cudaMemcpy(d_A1, h_A1.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B1, h_B1.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_A2, h_A2.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B2, h_B2.data(), bytes, cudaMemcpyHostToDevice));

    // Compute: C1 = A1*B1, C2 = A2*B2
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    launch_matrix_mul(d_A1, d_B1, d_C1, M, N, K, stream);
    launch_matrix_mul(d_A2, d_B2, d_C2, M, N, K, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    // NCCL All-Gather: each rank contributes 2 products
    // First product
    NCCL_CHECK(ncclAllGather((const void*)d_C1, d_all_products, elems, ncclFloat, ctx.comm, stream));
    // Second product (offset by elems)
    NCCL_CHECK(ncclAllGather((const void*)d_C2, d_all_products + elems, elems, ncclFloat, ctx.comm, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    // Rank 0: verify
    if (ctx.rank == 0) {
        // Copy all products to host
        std::vector<float> h_all_products(total_products * elems);
        CUDA_CHECK(cudaMemcpy(h_all_products.data(), d_all_products,
                              total_products * bytes, cudaMemcpyDeviceToHost));

        // CPU reference for rank 0's own matrices
        std::vector<float> cpu_C1(elems), cpu_C2(elems);
        for (int i = 0; i < M; ++i)
            for (int j = 0; j < N; ++j) {
                float sum1 = 0, sum2 = 0;
                for (int k = 0; k < K; ++k) {
                    sum1 += h_A1[i*K + k] * h_B1[k*N + j];
                    sum2 += h_A2[i*K + k] * h_B2[k*N + j];
                }
                cpu_C1[i*N + j] = sum1;
                cpu_C2[i*N + j] = sum2;
            }

        // Verify our own products arrived correctly (first 2 blocks)
        verify_results(h_all_products.data(), cpu_C1.data(), elems, "C1 (A1*B1)");
        verify_results(h_all_products.data() + elems, cpu_C2.data(), elems, "C2 (A2*B2)");

        // Sum all products element-wise (simulating reduction)
        std::vector<float> sum_result(elems, 0.0f);
        for (int p = 0; p < total_products; ++p) {
            for (int i = 0; i < elems; ++i) {
                sum_result[i] += h_all_products[p * elems + i];
            }
        }
        printf("[Rank 0] Sum of all %d products computed (first 5: ", total_products);
        for (int i = 0; i < 5; ++i) printf("%.4f ", sum_result[i]);
        printf(")\n");
    }

    // Cleanup
    cudaFree(d_A1); cudaFree(d_B1); cudaFree(d_A2); cudaFree(d_B2);
    cudaFree(d_C1); cudaFree(d_C2); cudaFree(d_all_products);
    cudaStreamDestroy(stream);
    nccl_finalize(ctx);

    MPI_CHECK(MPI_Finalize());
    return 0;
}