// LayerNorm, one warp per row.
//
// LayerNorm is memory bound (a handful of FLOPs per element), so the goal is to touch
// global memory exactly once per element: each lane loads its slice of the row into
// registers, the mean and variance are reduced with warp shuffles (no shared memory,
// no __syncthreads), and the normalized row is written back from registers.
//
// Lane l owns columns l, l+32, l+64, ... so every load/store instruction across the
// warp hits consecutive addresses (coalesced). Variance is computed as a second pass
// over the registers, sum((x - mean)^2), rather than E[x^2] - mean^2, which cancels
// badly when |mean| >> std. All math is FP32 even for FP16 I/O.

#include "layernorm_kernel.h"

#include <cuda_fp16.h>

namespace vtq
{
namespace
{

constexpr int kWarp = 32;
constexpr int kWarpsPerBlock = 4;

__device__ __forceinline__ float toFloat(float v)
{
    return v;
}

__device__ __forceinline__ float toFloat(__half v)
{
    return __half2float(v);
}

template <typename T>
__device__ __forceinline__ T fromFloat(float v);

template <>
__device__ __forceinline__ float fromFloat<float>(float v)
{
    return v;
}

template <>
__device__ __forceinline__ __half fromFloat<__half>(float v)
{
    return __float2half(v);
}

__device__ __forceinline__ float warpSum(float v)
{
#pragma unroll
    for (int offset = kWarp / 2; offset > 0; offset /= 2)
    {
        v += __shfl_xor_sync(0xffffffff, v, offset);
    }
    return v;
}

// kVPT = values per thread, a compile-time upper bound on ceil(cols / 32) so the row
// slice lives in registers.
template <typename T, int kVPT>
__global__ void layerNormKernel(T const* __restrict__ x, float const* __restrict__ gamma,
    float const* __restrict__ beta, T* __restrict__ y, int rows, int cols, float eps)
{
    int const row = blockIdx.x * kWarpsPerBlock + threadIdx.x / kWarp;
    int const lane = threadIdx.x % kWarp;
    if (row >= rows)
    {
        return; // the whole warp shares a row, so shuffles below never see a partial warp
    }
    x += static_cast<size_t>(row) * cols;
    y += static_cast<size_t>(row) * cols;

    float v[kVPT];
    float sum = 0.f;
#pragma unroll
    for (int i = 0; i < kVPT; ++i)
    {
        int const c = lane + i * kWarp;
        v[i] = c < cols ? toFloat(x[c]) : 0.f;
        sum += v[i];
    }
    float const mean = warpSum(sum) / cols;

    float sq = 0.f;
#pragma unroll
    for (int i = 0; i < kVPT; ++i)
    {
        int const c = lane + i * kWarp;
        if (c < cols)
        {
            float const d = v[i] - mean;
            sq += d * d;
        }
    }
    float const rstd = rsqrtf(warpSum(sq) / cols + eps);

#pragma unroll
    for (int i = 0; i < kVPT; ++i)
    {
        int const c = lane + i * kWarp;
        if (c < cols)
        {
            y[c] = fromFloat<T>((v[i] - mean) * rstd * gamma[c] + beta[c]);
        }
    }
}

template <typename T, int kVPT>
void launch(T const* x, float const* gamma, float const* beta, T* y, int rows, int cols, float eps, cudaStream_t stream)
{
    dim3 const block(kWarp * kWarpsPerBlock);
    dim3 const grid((rows + kWarpsPerBlock - 1) / kWarpsPerBlock);
    layerNormKernel<T, kVPT><<<grid, block, 0, stream>>>(x, gamma, beta, y, rows, cols, eps);
}

} // namespace

template <typename T>
cudaError_t layerNorm(T const* x, float const* gamma, float const* beta, T* y, int rows, int cols, float eps,
    cudaStream_t stream)
{
    if (rows == 0)
    {
        return cudaSuccess;
    }
    int const vpt = (cols + kWarp - 1) / kWarp;
    if (vpt <= 4)
        launch<T, 4>(x, gamma, beta, y, rows, cols, eps, stream);
    else if (vpt <= 8)
        launch<T, 8>(x, gamma, beta, y, rows, cols, eps, stream);
    else if (vpt <= 12) // DeiT-S: 384 = 12 * 32
        launch<T, 12>(x, gamma, beta, y, rows, cols, eps, stream);
    else if (vpt <= 16)
        launch<T, 16>(x, gamma, beta, y, rows, cols, eps, stream);
    else if (vpt <= 24)
        launch<T, 24>(x, gamma, beta, y, rows, cols, eps, stream);
    else if (vpt <= 32)
        launch<T, 32>(x, gamma, beta, y, rows, cols, eps, stream);
    else
        return cudaErrorInvalidValue;
    return cudaGetLastError();
}

template cudaError_t layerNorm<float>(float const*, float const*, float const*, float*, int, int, float, cudaStream_t);
template cudaError_t layerNorm<__half>(
    __half const*, float const*, float const*, __half*, int, int, float, cudaStream_t);

} // namespace vtq
