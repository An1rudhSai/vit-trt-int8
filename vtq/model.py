import argparse
from pathlib import Path

import torch
import timm
from timm.data import resolve_data_config

MODEL_NAME = "deit_small_patch16_224"


def load_model(name=MODEL_NAME):
    model = timm.create_model(name, pretrained=True).eval()
    return model, resolve_data_config({}, model=model)


def layer_names(model):
    """Every layer that gets a weight + input quantizer: patch_embed.proj, 12x (qkv, proj, fc1, fc2), head."""
    return [n for n, m in model.named_modules() if isinstance(m, (torch.nn.Linear, torch.nn.Conv2d))]


def layer_type(name):
    return name.split(".")[-1] if name.startswith("blocks.") else name.split(".")[0]


def export_onnx(model, path, input_size=(3, 224, 224), opset=17):
    """Dynamic batch dim; the TensorRT optimization profile decides the actual range.

    Uses the TorchScript exporter (dynamo=False) because ModelOpt's TensorQuantizer
    emits QuantizeLinear/DequantizeLinear through its TorchScript symbolic.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    device = next(model.parameters()).device
    dummy = torch.randn(1, *input_size, device=device)
    with torch.inference_mode(False), torch.no_grad():
        torch.onnx.export(
            model, dummy, str(path),
            input_names=["input"], output_names=["logits"],
            dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
            opset_version=opset, dynamo=False,
        )
    return path


def common_args(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--data", default="imagenet", help='"imagenet" (HF, gated) or a folder with synset subdirs')
    p.add_argument("--n-eval", type=int, default=10000)
    p.add_argument("--n-calib", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--bench-iters", type=int, default=200, help="timed iterations per batch size")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--cache-dir", default="cache")
    p.add_argument("--artifacts", default="artifacts", help="onnx files and engines")
    p.add_argument("--results", default="results")
    return p
