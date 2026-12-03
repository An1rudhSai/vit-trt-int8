# Notes

Running log of what broke and what was learned along the way.

## Setup

- TensorRT's calibrator API (`IInt8EntropyCalibrator2` etc., "implicit quantization") is
  deprecated since 10.1 and removed in 11. Went with explicit quantization instead: ModelOpt
  writes Q/DQ nodes into the ONNX graph and TensorRT reads the scales from there.
  Pinned `tensorrt-cu12<11` because the build uses the weakly typed precision flags
  (`BuilderFlag.FP16/INT8`).
- `torch.onnx.export` now defaults to the dynamo exporter. ModelOpt's quantizers emit
  QuantizeLinear/DequantizeLinear through their TorchScript symbolic, so export uses
  `dynamo=False`.

## Calibration

- ModelOpt's `algorithm="max"` only does max calibration for activations. Percentile and
  entropy are available on its `HistogramCalibrator` but not wired into `mtq.quantize`, so
  `vtq/quant.py` runs the calibration loop by hand (calib mode on, forward the calib set,
  `load_calib_amax(method)`, quant mode on).
- MSE calibration gave 0% top-1. Every activation amax was pinned at the smallest candidate
  (bin 128 of 2048, e.g. 0.165 for the patch embedding input whose real range is ~2.6).
  Cause: in modelopt 0.48, `_compute_amax_mse` calls
  `fake_tensor_quant(centers, amax, num_bits, unsigned)` positionally, but the function's
  third parameter is now `bias`, so `num_bits=8` lands in `bias` and `unsigned=False` in
  `num_bits`. Wrote a replacement (`_mse_amax`) that does the same histogram search.
- CPU smoke test on Imagenette (64 calib images, 512 eval, all 50 layers INT8):
  max 85.35, percentile-99.9 66.80, percentile-99.99 80.08, entropy 78.52 (FP32: 85.74).
  Clipping-based methods did worse than max here: ViT activations have a few large-magnitude
  channels and clipping them hurts more than the coarser resolution of a max-based scale.
  Preliminary, needs the real ImageNet run with 512 calib images.

## Sensitivity

- Top-1 on a 2k-image subset is too coarse to rank 50 layers (one image = 0.05%), so the
  ranking uses KL divergence of the outputs vs FP32.

## Benchmarking

- The latency sweep at 200 iterations is fine on GPU but takes forever on CPU; added
  `--bench-iters` for smoke tests.

## Custom LayerNorm kernel / plugin

- Plugin uses `IPluginV3` (the `IPluginV2*` family is deprecated in TensorRT 10). The boilerplate
  follows NVIDIA's `sampleNonZeroPlugin`.
- The pip TensorRT wheel ships `libnvinfer.so.10` but no headers, so `kernels/build.sh` pulls
  the headers from the NVIDIA/TensorRT repo at the branch matching the installed version and links
  against the wheel's library (`-l:libnvinfer.so.10`, no unversioned symlink in the wheel).
- No NVIDIA GPU locally, so before the first GPU build: type-checked the plugin with clang against
  the real 10.16 headers (CUDA types stubbed) to catch override signature mismatches, and
  emulated the warp's indexing/reduction on the CPU for cols in {37, 100, 384, 768, 1000, 1024}.

## Colab run

(fill in after the GPU run: GPU, TensorRT version, anything that differed from the CPU run)
