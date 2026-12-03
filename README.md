# vit-trt-int8

Mixed-precision INT8 inference for a Vision Transformer (DeiT-Small) with TensorRT.

PyTorch → ONNX → TensorRT at FP32, FP16 and INT8, then a per-layer sensitivity analysis to
find which layers lose accuracy under INT8 and keep only those in FP16. Every engine is
checked for both ImageNet top-1 and latency/throughput, and profiled down to the CUDA
kernels TensorRT actually launches. Also includes a hand-written CUDA LayerNorm kernel,
wrapped as a TensorRT IPluginV3 and swapped into the engine.

## Results

<!-- RESULTS:START -->
Not run yet. Run `notebooks/colab.ipynb` on a GPU runtime; `scripts/make_report.py` fills this section in.
<!-- RESULTS:END -->

## Pipeline

```
timm DeiT-S (FP32)
   ├─ 01_baseline      PyTorch FP32/FP16, ONNX export, TRT FP32/FP16 engines
   ├─ 02_calibration   full-INT8 accuracy under max / percentile / entropy / mse activation calibration
   ├─ 03_sensitivity   per-layer sensitivity (fake quant) → greedy "top-k layers in FP16" sweep
   ├─ 04_trt_int8      Q/DQ ONNX → TRT INT8 engines (full + mixed), real accuracy + latency
   ├─ 05_profile       engine inspector, per-layer timing, kernel-level breakdown
   ├─ 06_plugin        custom CUDA LayerNorm: correctness, microbenchmark, plugin inside the engine
   └─ make_report      plots + tables → this README
```

## Design notes

**Explicit quantization (Q/DQ), not a TensorRT calibrator.** TensorRT's calibrator API
(implicit quantization) is deprecated since TensorRT 10.1 and removed in 11. Instead, NVIDIA
ModelOpt inserts QuantizeLinear/DequantizeLinear nodes into the ONNX graph with the scales
baked in. That also gives per-layer control: a layer without Q/DQ nodes simply runs in FP16,
which is what makes mixed precision possible.

**Quantization scheme.** Weights: symmetric INT8, per output channel. Activations: symmetric
INT8, per tensor. Quantized ops are the 50 Linear/Conv layers (patch embedding, `qkv`,
`proj`, `fc1`, `fc2` in each of the 12 blocks, and the head). Softmax, LayerNorm, GELU and the
attention matmuls stay in FP16.

**Calibration.** ModelOpt's built-in calibration only does max for activations, so
`vtq/quant.py` runs the stats collection itself and asks each activation quantizer's
histogram calibrator for the range under the chosen method (max, 99.9 / 99.99 percentile,
entropy/KL, MSE). 512 calibration images, disjoint from the eval set.

**Sensitivity in fake quant, verification in TensorRT.** Building a TensorRT engine takes
minutes; a fake-quant forward pass in PyTorch takes seconds. So the per-layer search runs in
PyTorch, and only the final configs get built as engines (script 04 reports fake-quant and
TensorRT top-1 side by side to check they agree). Layers are ranked by output KL divergence
vs FP32 instead of top-1, because on a 2k-image subset one flipped image is 0.05% and the
per-layer differences drown in that noise.

**Benchmarking.** Inputs are already on the GPU, so numbers are compute only. Latency is
timed per iteration with CUDA events after warmup (p50/p90/p99); throughput enqueues all
iterations back to back and syncs once.

**Profiling.** TensorRT 10 compiles most of a transformer into a few fused Myelin
("ForeignNode") layers, so the per-layer view is coarse. `05_profile` also captures the CUDA
kernels with `torch.profiler` (CUPTI), which shows whether the GEMMs actually ran as INT8 or
FP16 and how many reformat kernels sit between precision boundaries.

**Custom LayerNorm kernel (`kernels/`).** LayerNorm does a few FLOPs per element, so it is
memory bound and the target is DRAM bandwidth: read each element once, write it once. One warp
handles one row. Each lane keeps its slice of the row in registers (lane `l` owns columns
`l, l+32, ...`, so loads are coalesced), mean and variance are reduced with `__shfl_xor_sync`
(no shared memory, no `__syncthreads`), and variance is a second pass over the registers
(`Σ(x-μ)²`) instead of `E[x²]-μ²`, which loses precision when the mean is large. FP32 math for
FP16 I/O. The kernel is exposed to PyTorch for testing and wrapped as a TensorRT `IPluginV3`; the
ONNX graph's `LayerNormalization` nodes are renamed to `VtqLayerNorm`, which the ONNX parser
resolves through the plugin registry. Whether the plugin helps end to end is an open question
the benchmark answers: TensorRT normally fuses LayerNorm into neighbouring ops, and a plugin is
an opaque boundary it cannot fuse across.

## Running

On Colab (T4 works; L4/A100 is faster): open `notebooks/colab.ipynb`, pick a GPU runtime,
run all. ImageNet comes from the gated `ILSVRC/imagenet-1k` dataset on Hugging Face, so
accept its terms and log in when the notebook asks.

Manually:

```bash
pip install -e ".[trt]"
huggingface-cli login
python scripts/01_baseline.py
python scripts/02_calibration.py
python scripts/03_sensitivity.py
python scripts/04_trt_int8.py
python scripts/05_profile.py
bash kernels/build.sh && python scripts/06_plugin.py   # needs nvcc
python scripts/make_report.py
```

Without a GPU, scripts 01-03 run on CPU against any ImageFolder with synset dir names
(e.g. [Imagenette](https://github.com/fastai/imagenette)):

```bash
python scripts/01_baseline.py --data data/imagenette2-320/val --n-eval 512 --n-calib 64 --bench-iters 3 --skip-trt
```

## Layout

```
vtq/data.py        eval/calib splits, uint8 cache, on-device normalization
vtq/model.py       model loading, ONNX export, shared CLI args
vtq/quant.py       ModelOpt fake quant, calibration methods, per-layer toggling
vtq/evaluate.py    top-1, agreement and KL vs FP32
vtq/bench.py       latency / throughput harness
vtq/trt_utils.py   engine build, runtime wrapper, per-layer profiler
vtq/plugin.py      kernel loading (PyTorch + TensorRT), ONNX LayerNorm → plugin swap
kernels/           CUDA LayerNorm kernel, PyTorch binding, TensorRT IPluginV3, build script
scripts/           the pipeline above
```

## Limitations

- The calibration method is picked by accuracy on the same eval set it is reported on.
- One optimization profile (batch 1-64, tuned for 32), so batch-1 latency isn't tuned for.
- Attention matmuls and Softmax are not quantized; FP8 (Ada/Hopper) isn't covered.
