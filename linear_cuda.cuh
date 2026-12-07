#pragma once

#include "gpu_buffer.cuh"

#include <cublas_v2.h>

namespace cuda_backend {

// Packed row-major X[T,H], W[O,H], Y[T,O] with distinct buffers.
// The handle uses host pointer mode for alpha and beta.
inline cublasStatus_t linear_cuda(cublasHandle_t handle, int tokens, int input_width, int output_width,
                                  const GpuBuffer& input, const GpuBuffer& weight, GpuBuffer& output) {
    if (tokens <= 0 || input_width <= 0 || output_width <= 0 ||
        input.capacity() < static_cast<std::size_t>(tokens) * input_width ||
        weight.capacity() < static_cast<std::size_t>(output_width) * input_width ||
        output.capacity() < static_cast<std::size_t>(tokens) * output_width) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }

    const float alpha = 1.0f;
    const float beta = 0.0f;
    if (tokens == 1) {
        return cublasSgemv(handle, CUBLAS_OP_T, input_width, output_width,
                       &alpha, weight.data(), input_width,
                       input.data(), 1, &beta, output.data(), 1);
    }

    // The same bytes are Y^T[O,T], W^T[H,O], and X^T[H,T] in column-major.
    // Compute Y^T = W * X^T by transposing the first operand.
    return cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, output_width, tokens, input_width,
                       &alpha, weight.data(), input_width, input.data(), input_width,
                       &beta, output.data(), output_width);
}

}  // namespace cuda_backend
