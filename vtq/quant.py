"""INT8 fake quantization with ModelOpt, plus the calibration and per-layer toggling used
for the sensitivity analysis.

Scheme (what TensorRT's INT8 kernels expect):
  - weights:     symmetric, per-output-channel (axis 0), amax = max |w|
  - activations: symmetric, per-tensor, amax from calibration (max / percentile / entropy / mse)

ModelOpt's built-in `algorithm="max"` only does max calibration for activations, so the
calibration loop is done by hand here: collect stats with every quantizer in calib mode,
then ask each activation quantizer's HistogramCalibrator for the amax under the chosen
method.
"""

import copy

import torch
import modelopt.torch.quantization as mtq
from modelopt.torch.quantization.nn import TensorQuantizer

from vtq.data import batches

CALIB_METHODS = ["max", "percentile-99.9", "percentile-99.99", "entropy", "mse"]


def _config(method):
    act_calibrator = "max" if method == "max" else "histogram"
    return {
        "quant_cfg": [
            {"quantizer_name": "*", "enable": False},
            {"quantizer_name": "*weight_quantizer", "cfg": {"num_bits": 8, "axis": 0}},
            {"quantizer_name": "*input_quantizer",
             "cfg": {"num_bits": 8, "axis": None, "calibrator": act_calibrator}},
        ],
        "algorithm": None,  # calibrate manually below
    }


def _quantizers(model):
    """(layer_name, kind, quantizer) for every weight/input quantizer."""
    for name, m in model.named_modules():
        if isinstance(m, TensorQuantizer):
            layer, _, kind = name.rpartition(".")
            if kind in ("weight_quantizer", "input_quantizer"):
                yield layer, kind, m


@torch.no_grad()
def quantize(model, calib_images, norm, method="max", batch_size=64):
    """Returns a calibrated fake-quant copy of `model` with every layer quantized."""
    qmodel = mtq.quantize(copy.deepcopy(model), _config(method), forward_loop=None)

    active = [q for _, _, q in _quantizers(qmodel) if q.is_enabled]
    for q in active:
        q.disable_quant()
        q.enable_calib()
    for x in batches(calib_images, batch_size, norm):
        qmodel(x)

    for _, kind, q in _quantizers(qmodel):
        if not q.is_enabled:
            continue
        if kind == "weight_quantizer" or method == "max":
            q.load_calib_amax()
        elif method.startswith("percentile"):
            q.load_calib_amax("percentile", percentile=float(method.split("-")[1]))
        elif method == "mse":
            q.amax = _mse_amax(q._calibrator)
        else:
            q.load_calib_amax("entropy")
        q.enable_quant()
        q.disable_calib()
    return qmodel


def _mse_amax(calibrator, num_bits=8, start_bin=128):
    """amax minimizing the histogram-weighted squared quantization error.

    Done here instead of HistogramCalibrator.compute_amax("mse"): in modelopt 0.48 that path
    calls fake_tensor_quant(x, amax, num_bits, unsigned) positionally, but the function now
    takes `bias` third, so every candidate is scored with garbage and the smallest amax wins.
    """
    counts = torch.as_tensor(calibrator._calib_hist).float()
    edges = torch.as_tensor(calibrator._calib_bin_edges).float()
    centers = (edges[1:] + edges[:-1]) / 2  # histogram is of |x|, so centers are >= 0
    qmax = 2 ** (num_bits - 1) - 1

    candidates = centers[start_bin:]
    scale = candidates[:, None] / qmax
    quantized = torch.clamp(torch.round(centers[None, :] / scale), -qmax, qmax) * scale
    mse = ((quantized - centers[None, :]) ** 2 * counts[None, :]).sum(1)
    return candidates[mse.argmin()]


def set_fp_layers(qmodel, fp_layers=()):
    """Quantize every layer except `fp_layers`, which run unquantized (FP16 once in TensorRT).

    Disabled quantizers export no Q/DQ nodes, so TensorRT picks a float kernel for them.
    """
    fp_layers = set(fp_layers)
    for layer, _, q in _quantizers(qmodel):
        q.disable() if layer in fp_layers else q.enable()


def set_only_quantized(qmodel, layer):
    """Quantize only `layer` (everything else in float) to measure that layer's error alone."""
    for name, _, q in _quantizers(qmodel):
        q.enable() if name == layer else q.disable()


def activation_amax(qmodel):
    return {layer: float(q.amax) for layer, kind, q in _quantizers(qmodel)
            if kind == "input_quantizer" and q.amax is not None}
