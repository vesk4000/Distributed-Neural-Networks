#include "matrix_mul.h"

__global__ void matrix_mul_kernel(const float* __restrict__ A,
                                   const float* __restrict__ B,
                                   float* __restrict__ C,
                                   int M, int N, int K) {
    // Simple 2D tiling (32x32 tiles)
    const int TILE = 32;
    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;

    if (row >= M || col >= N) return;

    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        sum += A[row * K + k] * B[k * N + col];
    }
    C[row * N + col] = sum;
}

void launch_matrix_mul(const float* A, const float* B, float* C,
                       int M, int N, int K, cudaStream_t stream) {
    const int TILE = 32;
    dim3 block(TILE, TILE);
    dim3 grid((N + TILE - 1) / TILE, (M + TILE - 1) / TILE);
    matrix_mul_kernel<<<grid, block, 0, stream>>>(A, B, C, M, N, K);
}