"""Per-layer INT8 sensitivity, then a greedy sweep of how many layers to keep in FP16.

1. Isolated sensitivity: quantize ONE layer at a time (rest in float) and measure KL
   divergence of the outputs vs FP32 on a subset. KL is used for ranking because top-1
   on a few thousand images is too coarse (one image = 1/N).
2. Greedy sweep: fully quantized model, put the top-k most sensitive layers back to
   float, measure top-1 on the full eval set for each k.
3. Layer-type ablation: keep a whole layer type (all fc2, all qkv, ...) in float.

All of this is fake quant in PyTorch, so it costs seconds per config instead of a
TensorRT engine build per config. scripts/04 checks the chosen configs in TensorRT.
"""

from pathlib import Path

import torch

from common import fp32_logits, load_json, save_json
from vtq.data import Normalizer, load_splits
from vtq.evaluate import kl_to_ref, predict, summarize
from vtq.model import common_args, layer_names, layer_type, load_model
from vtq.quant import quantize, set_fp_layers, set_only_quantized

SWEEP_K = [0, 1, 2, 3, 4, 6, 8, 12, 16, 24]


def main():
    p = common_args(__doc__)
    p.add_argument("--calib", default=None, help="calibration method (default: best from 02)")
    p.add_argument("--n-sens", type=int, default=2000, help="eval images used for per-layer ranking")
    args = p.parse_args()
    device = torch.device(args.device)
    method = args.calib or load_json(Path(args.results) / "calibration.json")["best"]

    model, data_cfg = load_model()
    model.to(device)
    (calib_x, _), (eval_x, eval_y) = load_splits(args, data_cfg)
    norm = Normalizer(data_cfg, device)
    ref = fp32_logits(args)
    qmodel = quantize(model, calib_x, norm, method, args.batch_size)
    layers = layer_names(model)

    sub_x, sub_ref = eval_x[:args.n_sens], ref[:args.n_sens]
    print(f"isolated sensitivity ({len(layers)} layers, {len(sub_x)} images, calib={method})")
    sens = []
    for layer in layers:
        set_only_quantized(qmodel, layer)
        kl = kl_to_ref(predict(qmodel, sub_x, norm, args.batch_size), sub_ref)
        sens.append({"layer": layer, "type": layer_type(layer), "kl_fp32": kl})
        print(f"  {layer:22s} kl={kl:.5f}")
    sens.sort(key=lambda r: -r["kl_fp32"])
    ranked = [r["layer"] for r in sens]

    print("greedy sweep (top-k most sensitive layers kept in float)")
    sweep = []
    for k in [k for k in SWEEP_K if k <= len(layers)]:
        set_fp_layers(qmodel, ranked[:k])
        r = summarize(predict(qmodel, eval_x, norm, args.batch_size), eval_y, ref)
        sweep.append({"k": k, "fp_layers": ranked[:k], **r})
        print(f"  k={k:<3d} top1={r['top1']:.2f} kl={r['kl_fp32']:.4f}")

    print("layer-type ablation")
    ablation = []
    for t in sorted({layer_type(l) for l in layers}):
        set_fp_layers(qmodel, [l for l in layers if layer_type(l) == t])
        r = summarize(predict(qmodel, eval_x, norm, args.batch_size), eval_y, ref)
        ablation.append({"fp_type": t, **r})
        print(f"  all {t:12s} in float: top1={r['top1']:.2f}")

    save_json({
        "calib": method,
        "fp32_top1": summarize(ref, eval_y)["top1"],
        "n_sens": len(sub_x),
        "sensitivity": sens,
        "greedy": sweep,
        "type_ablation": ablation,
    }, Path(args.results) / "sensitivity.json")


if __name__ == "__main__":
    main()
