#pragma once
#include <cuda_runtime.h>

void launch_matrix_mul(const float* A, const float* B, float* C,
                       int M, int N, int K, cudaStream_t stream = 0);