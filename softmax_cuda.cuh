#pragma once

#include <cuda_runtime.h>

// Normalize one nonempty row of finite scores over its visible key positions.
__device__ inline void stable_softmax_row(const float* scores, float* probabilities, int width) {
    float max_score = scores[0];
    for (int i = 1; i < width; ++i) {
        max_score = fmaxf(max_score, scores[i]);
    }

    float sum = 0.0f;
    for (int i = 0; i < width; ++i) {
        const float shifted_exp = expf(scores[i] - max_score);
        probabilities[i] = shifted_exp;
        sum += shifted_exp;
    }

    const float inverse_sum = 1.0f / sum;
    for (int i = 0; i < width; ++i) {
        probabilities[i] *= inverse_sum;
    }
}
