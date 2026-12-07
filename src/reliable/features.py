"""Frozen DINOv2 ViT-S/14 features (Oquab et al., 2023) for CIFAR-10 and for MNIST digits.

    python -m reliable.features --out features            # CIFAR-10 train and test, about an hour on a CPU
    python -m reliable.features --out features --mnist 2000  # far out-of-distribution digits

The 384-dimensional CLS embedding of every image is saved as float16. Images are resized to
168 x 168 pixels (12 x 12 patches). MNIST digits are converted to three channels and treated
exactly like CIFAR images.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .data import load_cifar10, load_mnist_test

MODEL_NAME = "vit_small_patch14_dinov2.lvd142m"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def build_backbone(img_size: int = 168) -> torch.nn.Module:
    import timm
    return timm.create_model(MODEL_NAME, pretrained=True, num_classes=0, img_size=img_size).eval()


@torch.inference_mode()
def embed(model: torch.nn.Module, images: np.ndarray, img_size: int = 168, batch_size: int = 128) -> np.ndarray:
    """images: uint8 (N, H, W, 3)."""
    feats, t0 = [], time.time()
    for b in range(0, len(images), batch_size):
        x = torch.from_numpy(images[b:b + batch_size]).permute(0, 3, 1, 2).float() / 255.0
        x = F.interpolate(x, size=(img_size, img_size), mode="bicubic", align_corners=False).clamp_(0, 1)
        feats.append(model((x - MEAN) / STD).numpy().astype(np.float16))
        done = min(b + batch_size, len(images))
        print(f"  {done}/{len(images)}  {done / (time.time() - t0):.1f} img/s", flush=True)
    return np.concatenate(feats)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="features")
    p.add_argument("--mnist", type=int, default=0, help="embed the first N MNIST test digits instead of CIFAR-10")
    p.add_argument("--threads", type=int, default=6)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model = build_backbone()
    if a.mnist:
        x, y = load_mnist_test(a.mnist)
        np.save(out / "dinov2_mnist.npy", embed(model, x))
        np.save(out / "labels_mnist.npy", y)
        return
    (xtr, ytr), (xte, yte) = load_cifar10()
    for split, x, y in (("test", xte, yte), ("train", xtr, ytr)):
        np.save(out / f"dinov2_{split}.npy", embed(model, x))
        np.save(out / f"labels_{split}.npy", y)


if __name__ == "__main__":
    main()
