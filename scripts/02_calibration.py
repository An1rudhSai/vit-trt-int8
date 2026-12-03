"""Full-INT8 accuracy under each activation calibration method (fake quant in PyTorch).

Every layer is quantized here; this isolates the effect of how activation ranges are
picked. Weights are always per-channel max.
"""

from pathlib import Path

import torch

from common import fp32_logits, save_json
from vtq.data import Normalizer, load_splits
from vtq.evaluate import predict, summarize
from vtq.model import common_args, load_model
from vtq.quant import CALIB_METHODS, activation_amax, quantize


def main():
    p = common_args(__doc__)
    p.add_argument("--methods", nargs="+", default=CALIB_METHODS)
    args = p.parse_args()
    device = torch.device(args.device)

    model, data_cfg = load_model()
    model.to(device)
    (calib_x, _), (eval_x, eval_y) = load_splits(args, data_cfg)
    norm = Normalizer(data_cfg, device)
    ref = fp32_logits(args)

    results = {"fp32_top1": summarize(ref, eval_y)["top1"], "methods": {}}
    for method in args.methods:
        print(f"calibrating: {method}")
        qmodel = quantize(model, calib_x, norm, method, args.batch_size)
        r = summarize(predict(qmodel, eval_x, norm, args.batch_size), eval_y, ref)
        r["act_amax"] = activation_amax(qmodel)
        print(f"  top1={r['top1']:.2f}  agree={r['agree_fp32']:.2f}  kl={r['kl_fp32']:.4f}")
        results["methods"][method] = r
        del qmodel

    best = max(results["methods"], key=lambda m: (results["methods"][m]["top1"], -results["methods"][m]["kl_fp32"]))
    results["best"] = best
    print(f"best: {best}")
    save_json(results, Path(args.results) / "calibration.json")


if __name__ == "__main__":
    main()
