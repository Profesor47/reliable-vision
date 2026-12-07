"""Data: CIFAR-10 images and labels, cached DINOv2 features, and the splits used throughout.

Splits (fixed seeds):
  pool   45,000 training images: the only images any classifier is fitted on
  val     5,000 training images (500 per class), held out exactly as in label-efficient-vision;
          1,000 of them fit the temperature, the other 4,000 join the test images as the
          held-out set from which conformal calibration sets are drawn
  test   10,000 official test images
"""

from __future__ import annotations

import os
import pickle
from pathlib import Path

import numpy as np

CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
KNOWN = [0, 1, 2, 6, 8, 9]     # airplane, automobile, bird, frog, ship, truck
UNKNOWN = [3, 4, 5, 7]         # cat, deer, dog, horse: never seen by the open-set model

_CIFAR_ROOTS = [
    Path(os.environ.get("CIFAR10_ROOT", "data/cifar-10-batches-py")),
    Path.home() / ".keras" / "datasets" / "cifar-10-batches-py-target" / "cifar-10-batches-py",
    Path.home() / ".keras" / "datasets" / "cifar-10-batches-py",
]
_MNIST = [Path(os.environ.get("MNIST_NPZ", "data/mnist.npz")), Path.home() / ".keras" / "datasets" / "mnist.npz"]


def _first(paths, check):
    for p in paths:
        if check(p):
            return p
    raise FileNotFoundError(f"none of {[str(p) for p in paths]} found")


def load_cifar10():
    r = _first(_CIFAR_ROOTS, lambda c: (c / "test_batch").is_file())

    def batch(path):
        with open(path, "rb") as f:
            d = pickle.load(f, encoding="bytes")
        return d[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1), np.asarray(d[b"labels"], dtype=np.int64)

    parts = [batch(r / f"data_batch_{i}") for i in range(1, 6)]
    xte, yte = batch(r / "test_batch")
    return (np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])), (xte, yte)


def load_mnist_test(n: int):
    path = _first(_MNIST, Path.is_file)
    with np.load(path) as d:
        x, y = d["x_test"][:n], d["y_test"][:n].astype(np.int64)
    return np.repeat(x[..., None], 3, axis=-1), y


def sample_per_class(labels: np.ndarray, k: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.sort(np.concatenate([rng.choice(np.flatnonzero(labels == c), k, replace=False)
                                   for c in np.unique(labels)]))


def splits(y_train: np.ndarray, seed: int = 12345):
    val = sample_per_class(y_train, 500, seed)            # same draw as label-efficient-vision
    pool = np.setdiff1d(np.arange(len(y_train)), val)
    rng = np.random.default_rng(7)
    perm = rng.permutation(val)
    return pool, np.sort(perm[:1000]), np.sort(perm[1000:])   # pool, temperature split, conformal pool


def load_features(root: str | Path = "features"):
    root = Path(root)
    f = {k: np.load(root / f"dinov2_{k}.npy").astype(np.float32) for k in ("train", "test")}
    y = {k: np.load(root / f"labels_{k}.npy") for k in ("train", "test")}
    if (root / "dinov2_mnist.npy").exists():
        f["mnist"] = np.load(root / "dinov2_mnist.npy").astype(np.float32)
    return f, y
