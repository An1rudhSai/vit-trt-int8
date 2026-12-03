"""Where does the time go? For each engine:
  - engine inspector: what TensorRT fused the graph into, layer precisions, reformat layers
  - TensorRT IProfiler: per-layer time
  - torch.profiler (CUPTI): the actual CUDA kernels TensorRT launched, so INT8 vs FP16
    kernels are visible even inside fused Myelin ("ForeignNode") layers
"""

from collections import Counter
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile

from common import load_json, save_json
from vtq.model import common_args
from vtq.trt_utils import LayerTimer, TRTModel


def layer_precision(fmt):
    fmt = fmt.lower()
    if "int8" in fmt:
        return "int8"
    if "fp16" in fmt or "half" in fmt:
        return "fp16"
    if "fp32" in fmt or "float" in fmt:
        return "fp32"
    return "other"


def kernel_precision(name):
    n = name.lower()
    if any(s in n for s in ("i8", "int8", "imma")):
        return "int8"
    if any(s in n for s in ("f16", "h16", "fp16", "hmma", "half", "h884", "h1688")):
        return "fp16"
    return "other"


def inspect_layers(model):
    layers = model.layer_info().get("Layers", [])
    rows = []
    for l in layers:
        if not isinstance(l, dict):  # non-detailed engines only give names
            rows.append({"name": str(l), "type": "?", "precision": "?"})
            continue
        fmt = (l.get("Inputs") or [{}])[0].get("Format/Datatype", "")
        rows.append({"name": l.get("Name", ""), "type": l.get("LayerType", ""), "precision": layer_precision(fmt)})
    return {
        "num_layers": len(rows),
        "layer_types": dict(Counter(r["type"] for r in rows)),
        "precisions": dict(Counter(r["precision"] for r in rows)),
        "reformat_layers": sum("reformat" in (r["type"] + r["name"]).lower() for r in rows),
        "layers": rows,
    }


def per_layer_time(model, x, iters=50):
    """`model` should be a separate TRTModel instance: the profiler stays attached to its context."""
    timer = LayerTimer()
    model.context.profiler = timer
    for _ in range(iters):
        model(x)
    torch.cuda.synchronize()
    rows = timer.summary()
    return {"total_ms": sum(r["mean_ms"] for r in rows), "top": rows[:15]}


def kernel_breakdown(model, x, iters=20, trace_path=None):
    for _ in range(10):
        model(x)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(iters):
            model(x)
        torch.cuda.synchronize()
    if trace_path:
        prof.export_chrome_trace(str(trace_path))

    kernels = []
    for e in prof.key_averages():
        t = getattr(e, "device_time_total", None) or getattr(e, "cuda_time_total", 0)
        if t > 0:
            kernels.append({"kernel": e.key, "calls_per_iter": e.count / iters,
                            "ms_per_iter": t / 1e3 / iters, "precision": kernel_precision(e.key)})
    kernels.sort(key=lambda k: -k["ms_per_iter"])
    total = sum(k["ms_per_iter"] for k in kernels)
    share = Counter()
    for k in kernels:
        share[k["precision"]] += k["ms_per_iter"]
    return {
        "total_ms": total,
        "time_share": {p: round(100 * v / total, 1) for p, v in share.items()},
        "num_kernel_launches": sum(k["calls_per_iter"] for k in kernels),
        "top": kernels[:20],
    }


def main():
    p = common_args(__doc__)
    p.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 32])
    args = p.parse_args()
    art = Path(args.artifacts)

    engines = {"trt-fp16": art / "deit_s_fp16.engine", "trt-int8": art / "deit_s_int8_k0.engine"}
    int8 = load_json(Path(args.results) / "trt_int8.json")
    if int8["auto_k"]:
        engines[f"trt-int8-mixed-k{int8['auto_k']}"] = art / f"deit_s_int8_k{int8['auto_k']}.engine"

    results = {}
    for name, path in engines.items():
        print(f"== {name}")
        model, profiled = TRTModel(path), TRTModel(path)
        r = {"layers": inspect_layers(model), "by_batch": {}}
        print(f"  {r['layers']['num_layers']} layers, precisions={r['layers']['precisions']}, "
              f"reformats={r['layers']['reformat_layers']}")
        for b in args.batch_sizes:
            x = torch.randn(b, 3, 224, 224, device="cuda")
            k = kernel_breakdown(model, x, trace_path=art / f"trace_{name}_bs{b}.json")
            r["by_batch"][b] = {"layer_time": per_layer_time(profiled, x), "kernels": k}
            print(f"  bs={b}: {k['num_kernel_launches']:.0f} kernels/iter, "
                  f"GPU time {k['total_ms']:.3f}ms, share={k['time_share']}")
        results[name] = r
        del model, profiled

    save_json(results, Path(args.results) / "profile.json")


if __name__ == "__main__":
    main()
