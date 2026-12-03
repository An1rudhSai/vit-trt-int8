"""Build TensorRT INT8 engines from Q/DQ ONNX: fully quantized, and mixed precision with the
k most sensitive layers left in FP16. Measures real TensorRT accuracy and latency.

k is picked automatically as the smallest k from the greedy sweep whose fake-quant top-1
is within --tol of the TensorRT FP16 engine. Extra k values can be added with --k.
"""

from pathlib import Path

import torch

from common import fp32_logits, load_json, save_json
from vtq.bench import sweep
from vtq.data import Normalizer, load_splits
from vtq.evaluate import predict, summarize
from vtq.model import common_args, export_onnx, load_model
from vtq.quant import quantize, set_fp_layers
from vtq.trt_utils import TRTModel, build_engine

BATCH_SIZES = [1, 8, 32, 64]


def pick_k(greedy, target, tol):
    for row in greedy:
        if row["top1"] >= target - tol:
            return row["k"]
    return greedy[-1]["k"]


def main():
    p = common_args(__doc__)
    p.add_argument("--tol", type=float, default=0.3, help="allowed top-1 drop vs TRT FP16, in %")
    p.add_argument("--k", type=int, nargs="*", default=[], help="extra k values to build")
    args = p.parse_args()
    device = torch.device(args.device)

    baseline = load_json(Path(args.results) / "baseline.json")
    sens = load_json(Path(args.results) / "sensitivity.json")
    greedy = {row["k"]: row for row in sens["greedy"]}
    fp16_top1 = baseline["runs"]["trt-fp16"]["top1"]
    auto_k = pick_k(sens["greedy"], fp16_top1, args.tol)
    print(f"auto k={auto_k} (target top1 >= {fp16_top1:.2f} - {args.tol})")

    model, data_cfg = load_model()
    model.to(device)
    (calib_x, _), (eval_x, eval_y) = load_splits(args, data_cfg)
    norm = Normalizer(data_cfg, device)
    ref = fp32_logits(args)
    qmodel = quantize(model, calib_x, norm, sens["calib"], args.batch_size)
    make_input = lambda b: torch.randn(b, 3, 224, 224, device=device)

    results = {"calib": sens["calib"], "tol": args.tol, "auto_k": auto_k, "runs": {}}
    for k in sorted({0, auto_k, *args.k}):
        if k not in greedy:
            print(f"skipping k={k}: not in the sensitivity sweep")
            continue
        name = "trt-int8" if k == 0 else f"trt-int8-mixed-k{k}"
        fp_layers = greedy[k]["fp_layers"]
        set_fp_layers(qmodel, fp_layers)

        onnx_path = export_onnx(qmodel, Path(args.artifacts) / f"deit_s_int8_k{k}.onnx")
        engine_path = Path(args.artifacts) / f"deit_s_int8_k{k}.engine"
        print(f"{name}: building ({len(fp_layers)} layers in FP16)")
        build_s = build_engine(onnx_path, engine_path, "int8")

        trt_model = TRTModel(engine_path)
        r = summarize(predict(trt_model, eval_x, norm, args.batch_size), eval_y, ref)
        print(f"  trt top1={r['top1']:.2f}  (fake-quant top1={greedy[k]['top1']:.2f})")
        results["runs"][name] = {
            **r,
            "k": k,
            "fp_layers": fp_layers,
            "fakequant_top1": greedy[k]["top1"],
            "build_s": round(build_s, 1),
            "engine_mb": round(engine_path.stat().st_size / 2**20, 2),
            "latency": sweep(trt_model, make_input, BATCH_SIZES, iters=args.bench_iters),
        }
        del trt_model

    save_json(results, Path(args.results) / "trt_int8.json")


if __name__ == "__main__":
    main()
