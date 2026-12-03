"""Custom CUDA LayerNorm kernel: correctness, standalone speed, and inside the engine.

1. Correctness vs torch.nn.functional.layer_norm (FP32 reference) over several shapes.
2. Microbenchmark at DeiT-S shapes ([batch*197, 384]) vs PyTorch's LayerNorm, with the
   effective memory bandwidth: LayerNorm reads x once and writes y once, so
   bytes = 2 * rows * cols * sizeof(T), and GB/s says how close to DRAM speed it runs.
3. Swap all 25 LayerNorms in the ONNX graph for the plugin, build an FP16 engine, and
   compare accuracy + latency with the stock TRT FP16 engine (from 01_baseline).

Requires kernels/build.sh to have been run.
"""

from pathlib import Path

import torch
import torch.nn.functional as F

from common import fp32_logits, load_json, save_json
from vtq.bench import benchmark, sweep
from vtq.data import Normalizer, load_splits
from vtq.evaluate import predict, summarize
from vtq.model import common_args, load_model
from vtq.plugin import load_torch_ext, load_trt_plugin, swap_layernorm
from vtq.trt_utils import TRTModel, build_engine

BATCH_SIZES = [1, 8, 32, 64]
TOKENS, HIDDEN, EPS = 197, 384, 1e-6


def check_correctness(ext):
    rows = []
    for dtype, tol in [(torch.float32, 1e-4), (torch.float16, 1e-2)]:
        for shape in [(197, 384), (64 * 197, 384), (5, 37), (300, 768), (17, 1000), (8, 1024)]:
            x = (torch.randn(shape, device="cuda") * 3 + 2).to(dtype)  # nonzero mean on purpose
            g = torch.randn(shape[-1], device="cuda")
            b = torch.randn(shape[-1], device="cuda")
            ref = F.layer_norm(x.float(), shape[-1:], g, b, EPS)
            err = (ext.layer_norm(x, g, b, EPS).float() - ref).abs().max().item()
            ok = err < tol
            rows.append({"dtype": str(dtype).split(".")[-1], "shape": list(shape), "max_abs_err": err, "ok": ok})
            print(f"  {rows[-1]['dtype']:8s} {str(shape):14s} max|err|={err:.2e} {'ok' if ok else 'FAIL'}")
    if not all(r["ok"] for r in rows):
        raise SystemExit("kernel does not match torch layer_norm")
    return rows


def microbench(ext, iters):
    g = torch.randn(HIDDEN, device="cuda")
    b = torch.randn(HIDDEN, device="cuda")
    rows = []
    for dtype in [torch.float32, torch.float16]:
        for batch in BATCH_SIZES:
            x = torch.randn(batch * TOKENS, HIDDEN, device="cuda", dtype=dtype)
            nbytes = 2 * x.numel() * x.element_size()
            # torch's fused LayerNorm wants matching dtypes for weight/bias
            gt, bt = g.to(dtype), b.to(dtype)
            for impl, fn in [("vtq", lambda t: ext.layer_norm(t, g, b, EPS)),
                             ("torch", lambda t: F.layer_norm(t, (HIDDEN,), gt, bt, EPS))]:
                r = benchmark(fn, x, iters=iters)
                r.update(impl=impl, dtype=str(dtype).split(".")[-1], rows=x.shape[0],
                         gb_s=round(nbytes / (r["p50_ms"] * 1e-3) / 1e9, 1))
                rows.append(r)
                print(f"  {impl:5s} {r['dtype']:8s} rows={r['rows']:<6d} p50={r['p50_ms'] * 1e3:7.1f}us  {r['gb_s']:6.1f} GB/s")
    return rows


def main():
    p = common_args(__doc__)
    args = p.parse_args()
    device = torch.device("cuda")
    results = {}

    print("building torch extension")
    ext = load_torch_ext()
    print("correctness")
    results["correctness"] = check_correctness(ext)
    print("microbenchmark (single LayerNorm)")
    results["microbench"] = microbench(ext, iters=max(args.bench_iters, 500))

    load_trt_plugin()
    art = Path(args.artifacts)
    plugin_onnx = art / "deit_s_fp32_vtqln.onnx"
    n = swap_layernorm(art / "deit_s_fp32.onnx", plugin_onnx)
    print(f"swapped {n} LayerNormalization nodes -> VtqLayerNorm")

    engine_path = art / "deit_s_fp16_vtqln.engine"
    print("trt fp16 + plugin: building")
    build_s = build_engine(plugin_onnx, engine_path, "fp16")

    model, data_cfg = load_model()
    _, (eval_x, eval_y) = load_splits(args, data_cfg)
    norm = Normalizer(data_cfg, device)
    trt_model = TRTModel(engine_path)
    r = summarize(predict(trt_model, eval_x, norm, args.batch_size), eval_y, fp32_logits(args))
    r.update(build_s=round(build_s, 1), swapped=n,
             latency=sweep(trt_model, lambda b: torch.randn(b, 3, 224, 224, device=device), BATCH_SIZES,
                           iters=args.bench_iters))
    results["engine"] = {"trt-fp16-vtqln": r}

    stock = load_json(Path(args.results) / "baseline.json")["runs"]["trt-fp16"]
    print(f"top1: plugin {r['top1']:.2f} vs stock {stock['top1']:.2f}")
    for mine, ref in zip(r["latency"], stock["latency"]):
        print(f"  bs={mine['batch']:<3d} plugin {mine['p50_ms']:.3f}ms vs stock {ref['p50_ms']:.3f}ms")
    save_json(results, Path(args.results) / "plugin.json")


if __name__ == "__main__":
    main()
