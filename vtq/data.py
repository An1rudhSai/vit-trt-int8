"""Calibration / eval data.

Images are resized + center-cropped once and cached as uint8 (N, 3, 224, 224).
Normalization happens on the device at batch time, so the cache stays 4x smaller
than float32 and every backend (PyTorch, TensorRT) sees exactly the same pixels.

Splits are taken from one ordered stream so they never overlap:
    calib = items[0 : n_calib]
    eval  = items[n_calib : n_calib + n_eval]
"""

import random
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from timm.data import ImageNetInfo

HF_DATASET = "ILSVRC/imagenet-1k"


def build_transform(data_cfg):
    size = data_cfg["input_size"][-1]
    resize = int(size / data_cfg["crop_pct"])
    return transforms.Compose([
        transforms.Resize(resize, interpolation=InterpolationMode(data_cfg["interpolation"])),
        transforms.CenterCrop(size),
        transforms.PILToTensor(),
    ])


def _iter_hf(offset, n):
    from datasets import load_dataset

    ds = load_dataset(HF_DATASET, split="validation", streaming=True)
    for row in ds.skip(offset).take(n):
        yield row["image"], row["label"]


def _iter_folder(root, offset, n, seed=0):
    """ImageFolder layout with ImageNet synset dir names (n01440764/...), e.g. ImageNet val or Imagenette."""
    synset_to_idx = {s: i for i, s in enumerate(ImageNetInfo().label_names())}
    files = sorted(p for p in Path(root).glob("*/*") if p.suffix.lower() in {".jpeg", ".jpg", ".png"})
    if not files:
        raise FileNotFoundError(f"no images under {root}/<synset>/")
    random.Random(seed).shuffle(files)
    for p in files[offset:offset + n]:
        yield Image.open(p), synset_to_idx[p.parent.name]


def load_split(source, offset, n, data_cfg, cache_dir="cache"):
    """Returns (images uint8 [N,3,H,W], labels int64 [N]). `source` is "imagenet" or a folder path."""
    tag = "imagenet" if source == "imagenet" else "_".join(Path(source).parts[-2:])
    cache = Path(cache_dir) / f"{tag}_{offset}_{n}.pt"
    if cache.exists():
        return torch.load(cache)

    tf = build_transform(data_cfg)
    it = _iter_hf(offset, n) if source == "imagenet" else _iter_folder(source, offset, n)
    images, labels = [], []
    for img, label in it:
        images.append(tf(img.convert("RGB")))
        labels.append(label)
        if len(images) % 1000 == 0:
            print(f"  loaded {len(images)}/{n}")
    if not images:
        raise ValueError(f"split [{offset}:{offset + n}] of {source} is empty")

    out = (torch.stack(images), torch.tensor(labels, dtype=torch.int64))
    cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, cache)
    return out


def load_splits(args, data_cfg):
    calib = load_split(args.data, 0, args.n_calib, data_cfg, args.cache_dir)
    evals = load_split(args.data, args.n_calib, args.n_eval, data_cfg, args.cache_dir)
    print(f"calib: {len(calib[1])} images, eval: {len(evals[1])} images")
    return calib, evals


class Normalizer:
    def __init__(self, data_cfg, device, dtype=torch.float32):
        self.mean = torch.tensor(data_cfg["mean"], device=device).view(1, 3, 1, 1) * 255
        self.std = torch.tensor(data_cfg["std"], device=device).view(1, 3, 1, 1) * 255
        self.device, self.dtype = device, dtype

    def __call__(self, u8):
        x = u8.to(self.device, non_blocking=True).float()
        return ((x - self.mean) / self.std).to(self.dtype)


def batches(images, batch_size, norm):
    for i in range(0, len(images), batch_size):
        yield norm(images[i:i + batch_size])
