// PyTorch binding for the LayerNorm kernel, used for correctness tests and the
// standalone microbenchmark (scripts/06_plugin.py).

#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <torch/extension.h>

#include "layernorm_kernel.h"

torch::Tensor layerNorm(torch::Tensor x, torch::Tensor gamma, torch::Tensor beta, double eps)
{
    TORCH_CHECK(x.is_cuda() && x.is_contiguous(), "x must be a contiguous CUDA tensor");
    TORCH_CHECK(gamma.scalar_type() == torch::kFloat32 && beta.scalar_type() == torch::kFloat32,
        "gamma/beta must be float32");
    int const cols = x.size(-1);
    int const rows = x.numel() / cols;
    TORCH_CHECK(gamma.numel() == cols && beta.numel() == cols, "gamma/beta must have x.size(-1) elements");

    auto y = torch::empty_like(x);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    cudaError_t err;
    if (x.scalar_type() == torch::kFloat32)
    {
        err = vtq::layerNorm<float>(x.data_ptr<float>(), gamma.data_ptr<float>(), beta.data_ptr<float>(),
            y.data_ptr<float>(), rows, cols, static_cast<float>(eps), stream);
    }
    else if (x.scalar_type() == torch::kHalf)
    {
        err = vtq::layerNorm<__half>(reinterpret_cast<__half const*>(x.data_ptr<at::Half>()),
            gamma.data_ptr<float>(), beta.data_ptr<float>(), reinterpret_cast<__half*>(y.data_ptr<at::Half>()), rows,
            cols, static_cast<float>(eps), stream);
    }
    else
    {
        TORCH_CHECK(false, "x must be float32 or float16");
    }
    TORCH_CHECK(err == cudaSuccess, "layerNorm failed: ", cudaGetErrorString(err));
    return y;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("layer_norm", &layerNorm, "LayerNorm over the last dim (one warp per row)");
}
