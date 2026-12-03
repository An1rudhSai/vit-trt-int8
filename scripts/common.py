import json
from pathlib import Path

import torch


def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2))
    print(f"wrote {path}")


def load_json(path):
    return json.loads(Path(path).read_text())


def fp32_logits(args):
    path = Path(args.cache_dir) / f"fp32_logits_{args.n_calib}_{args.n_eval}.pt"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing - run scripts/01_baseline.py first")
    return torch.load(path)


def env_info():
    info = {"torch": torch.__version__}
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name()
    try:
        import tensorrt
        info["tensorrt"] = tensorrt.__version__
    except ImportError:
        pass
    return info
