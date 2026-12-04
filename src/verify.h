#pragma once
#include <cstdio>
#include <cmath>

inline void verify_results(const float* gpu_result, const float* cpu_expected,
                           int size, const char* name, float tol = 1e-4f) {
    float max_err = 0.0f;
    for (int i = 0; i < size; ++i) {
        float err = std::abs(gpu_result[i] - cpu_expected[i]);
        max_err = fmaxf(max_err, err);
    }
    printf("[Rank 0] %s: max error = %.6f %s\n", name, max_err,
           max_err < tol ? "PASS" : "FAIL");
}