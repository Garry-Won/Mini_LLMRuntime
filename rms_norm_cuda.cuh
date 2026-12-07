#pragma once

#include <cuda_runtime.h>

#include <cstddef>

namespace cuda_backend {

// Step 2 kernel. Each thread normalizes one row.
static __global__ void rms_norm_rows(const float* input, const float* weight, float* output,
                                     int rows, int hidden_width, float epsilon) {
    const std::size_t row = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row < static_cast<std::size_t>(rows)) {
        const float* x = input + row * hidden_width;
        float* y = output + row * hidden_width;

        float sum_sq = 0.0f;
        for (int i = 0; i < hidden_width; ++i) {
            const float v = x[i];
            sum_sq += v * v;
        }
        const float mean_sq = sum_sq / static_cast<float>(hidden_width);
        const float rms = sqrtf(mean_sq + epsilon);
        const float inv_rms = 1.0f / rms;

        for (int i = 0; i < hidden_width; ++i) {
            y[i] = x[i] * inv_rms * weight[i];
        }
    }
}

}  // namespace cuda_backend
