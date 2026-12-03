"""TensorRT 10 engine build + runtime, using torch tensors for device memory
(no pycuda / cuda-python dependency)."""

import json
import time
from collections import defaultdict
from pathlib import Path

import tensorrt as trt
import torch

LOGGER = trt.Logger(trt.Logger.WARNING)

_TO_TORCH = {
    trt.float32: torch.float32,
    trt.float16: torch.float16,
    trt.int8: torch.int8,
    trt.int32: torch.int32,
}


def build_engine(onnx_path, engine_path, precision, batch=(1, 32, 64), workspace_gb=4):
    """precision:
      fp32 - FP32 only, TF32 disabled so the baseline is real FP32
      fp16 - FP16 kernels allowed
      int8 - for a Q/DQ (explicitly quantized) ONNX: layers wrapped in Q/DQ run INT8,
             everything else may run FP16. No calibrator: scales come from the Q/DQ nodes.
    batch: (min, opt, max) for the optimization profile. Tactics are tuned for `opt`.
    """
    builder = trt.Builder(LOGGER)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, LOGGER)
    if not parser.parse_from_file(str(onnx_path)):
        errors = "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        raise RuntimeError(f"failed to parse {onnx_path}:\n{errors}")

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_gb << 30)
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED  # keeps layer info for the inspector
    if precision == "fp32":
        config.clear_flag(trt.BuilderFlag.TF32)
    elif precision == "fp16":
        config.set_flag(trt.BuilderFlag.FP16)
    elif precision == "int8":
        config.set_flag(trt.BuilderFlag.FP16)
        config.set_flag(trt.BuilderFlag.INT8)
    else:
        raise ValueError(precision)

    inp = network.get_input(0)
    chw = tuple(inp.shape[1:])
    profile = builder.create_optimization_profile()
    profile.set_shape(inp.name, *[(b, *chw) for b in batch])
    config.add_optimization_profile(profile)

    t0 = time.time()
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError(f"engine build failed for {onnx_path} ({precision})")
    Path(engine_path).parent.mkdir(parents=True, exist_ok=True)
    Path(engine_path).write_bytes(serialized)
    return time.time() - t0


class TRTModel:
    """Callable like a torch module: logits = model(x) with x a CUDA tensor.

    The returned tensor is a reused buffer; copy it before the next call if you keep it.
    """

    def __init__(self, engine_path):
        self.runtime = trt.Runtime(LOGGER)
        self.engine = self.runtime.deserialize_cuda_engine(Path(engine_path).read_bytes())
        self.context = self.engine.create_execution_context()
        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        self.input_name = next(n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT)
        self.output_name = next(n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT)
        self.in_dtype = _TO_TORCH[self.engine.get_tensor_dtype(self.input_name)]
        self.out_dtype = _TO_TORCH[self.engine.get_tensor_dtype(self.output_name)]
        self._outputs = {}

    def __call__(self, x):
        x = x.to(self.in_dtype).contiguous()
        self.context.set_input_shape(self.input_name, tuple(x.shape))
        shape = tuple(self.context.get_tensor_shape(self.output_name))
        if shape not in self._outputs:
            self._outputs[shape] = torch.empty(shape, dtype=self.out_dtype, device=x.device)
        out = self._outputs[shape]
        self.context.set_tensor_address(self.input_name, x.data_ptr())
        self.context.set_tensor_address(self.output_name, out.data_ptr())
        self.context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        return out

    def layer_info(self):
        inspector = self.engine.create_engine_inspector()
        return json.loads(inspector.get_engine_information(trt.LayerInformationFormat.JSON))


class LayerTimer(trt.IProfiler):
    """Per-layer GPU time reported by TensorRT. Attaching it makes execution synchronous
    per layer, so totals are a bit higher than unprofiled latency."""

    def __init__(self):
        super().__init__()
        self.times = defaultdict(list)

    def report_layer_time(self, layer_name, ms):
        self.times[layer_name].append(ms)

    def summary(self):
        rows = [{"layer": k, "mean_ms": sum(v) / len(v)} for k, v in self.times.items()]
        return sorted(rows, key=lambda r: -r["mean_ms"])
