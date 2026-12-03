#pragma once

#include <cuda_runtime.h>

namespace vtq
{

// y = (x - mean) / sqrt(var + eps) * gamma + beta over the last dim.
// x, y: [rows, cols] row-major, T = float or __half. gamma, beta: [cols] float.
// Supports cols <= 1024; returns cudaErrorInvalidValue otherwise.
template <typename T>
cudaError_t layerNorm(T const* x, float const* gamma, float const* beta, T* y, int rows, int cols, float eps,
    cudaStream_t stream);

} // namespace vtq
