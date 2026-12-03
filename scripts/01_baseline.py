"""PyTorch FP32/FP16 and TensorRT FP32/FP16 baselines: accuracy + latency sweep.

Also caches the FP32 logits on the eval set; later scripts compare against them.
"""

from pathlib import Path

import torch

from common import env_info, save_json
from vtq.bench import sweep
from vtq.data import Normalizer, load_splits
from vtq.evaluate import predict, summarize
from vtq.model import common_args, export_onnx, load_model

BATCH_SIZES = [1, 8, 32, 64]


def main():
    p = common_args(__doc__)
    p.add_argument("--skip-trt", action="store_true")
    args = p.parse_args()
    device = torch.device(args.device)

    model, data_cfg = load_model()
    model.to(device)
    _, (eval_x, eval_y) = load_splits(args, data_cfg)
    norm = Normalizer(data_cfg, device)
    make_input = lambda b: torch.randn(b, 3, 224, 224, device=device)
    results = {"env": env_info(), "n_eval": len(eval_y), "runs": {}}

    print("pytorch fp32")
    ref = predict(model, eval_x, norm, args.batch_size)
    torch.save(ref, Path(args.cache_dir) / f"fp32_logits_{args.n_calib}_{args.n_eval}.pt")
    results["runs"]["pytorch-fp32"] = {**summarize(ref, eval_y),
                                       "latency": sweep(model, make_input, BATCH_SIZES, iters=args.bench_iters)}

    if device.type == "cuda":
        print("pytorch fp16")
        half = load_model()[0].half().to(device)
        logits = predict(half, eval_x, Normalizer(data_cfg, device, torch.float16), args.batch_size)
        results["runs"]["pytorch-fp16"] = {
            **summarize(logits, eval_y, ref),
            "latency": sweep(half, lambda b: make_input(b).half(), BATCH_SIZES, iters=args.bench_iters),
        }
        del half

    onnx_path = export_onnx(model.cpu(), Path(args.artifacts) / "deit_s_fp32.onnx")
    model.to(device)

    if not args.skip_trt:
        from vtq.trt_utils import TRTModel, build_engine

        for precision in ["fp32", "fp16"]:
            engine_path = Path(args.artifacts) / f"deit_s_{precision}.engine"
            print(f"trt {precision}: building")
            build_s = build_engine(onnx_path, engine_path, precision)
            trt_model = TRTModel(engine_path)
            logits = predict(trt_model, eval_x, norm, args.batch_size)
            results["runs"][f"trt-{precision}"] = {
                **summarize(logits, eval_y, ref),
                "build_s": round(build_s, 1),
                "engine_mb": round(engine_path.stat().st_size / 2**20, 2),
                "latency": sweep(trt_model, make_input, BATCH_SIZES, iters=args.bench_iters),
            }

    for name, r in results["runs"].items():
        print(f"{name:14s} top1={r['top1']:.2f}")
    save_json(results, Path(args.results) / "baseline.json")


if __name__ == "__main__":
    main()
