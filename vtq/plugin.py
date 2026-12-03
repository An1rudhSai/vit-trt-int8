"""Custom LayerNorm kernel: PyTorch binding, TensorRT plugin loading, ONNX graph swap."""

import ctypes
from pathlib import Path

import onnx

KERNELS = Path(__file__).resolve().parent.parent / "kernels"
PLUGIN_LIB = KERNELS / "build" / "libvtq_plugins.so"
PLUGIN_OP = "VtqLayerNorm"


def load_torch_ext(verbose=False):
    """JIT-compiles the kernel + PyTorch binding (cached by torch after the first build)."""
    from torch.utils.cpp_extension import load

    return load(
        name="vtq_layernorm",
        sources=[str(KERNELS / "torch_binding.cpp"), str(KERNELS / "layernorm_kernel.cu")],
        extra_cuda_cflags=["-O3"],
        verbose=verbose,
    )


def load_trt_plugin(lib=PLUGIN_LIB):
    """Loading the library runs REGISTER_TENSORRT_PLUGIN, which adds the creator to the
    registry of the libnvinfer that the tensorrt module already loaded."""
    import tensorrt as trt

    if not Path(lib).exists():
        raise FileNotFoundError(f"{lib} missing - run kernels/build.sh")
    handle = ctypes.CDLL(str(lib), mode=ctypes.RTLD_GLOBAL)
    if trt.get_plugin_registry().get_creator(PLUGIN_OP, "1", "") is None:
        raise RuntimeError(f"{PLUGIN_OP} creator not registered after loading {lib}")
    return handle


def swap_layernorm(onnx_in, onnx_out):
    """Rewrites every last-axis LayerNormalization node into a VtqLayerNorm plugin node.
    Inputs (x, gamma, beta) and epsilon carry over; the parser maps the node to the plugin."""
    model = onnx.load(str(onnx_in))
    swapped = 0
    for node in model.graph.node:
        if node.op_type != "LayerNormalization" or len(node.output) != 1:
            continue
        attrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
        if attrs.get("axis", -1) != -1:
            continue
        node.op_type = PLUGIN_OP
        del node.attribute[:]
        node.attribute.append(onnx.helper.make_attribute("epsilon", float(attrs.get("epsilon", 1e-5))))
        swapped += 1
    onnx.save(model, str(onnx_out))
    return swapped
