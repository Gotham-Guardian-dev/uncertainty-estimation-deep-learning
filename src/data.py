"""Datasets: synthetic shapes (secondary) and real Fashion-MNIST/MNIST.

Synthetic shape-image dataset (kept for quick offline checks).

Three classes (circle, square, triangle) rendered on 16x16 canvases with
random position, size, intensity and background noise. A synthetic task is
used deliberately: it is fully reproducible offline, and it lets us create
controlled corruptions (heavy noise, low contrast, unseen shapes) to study
how predictive uncertainty behaves under distribution shift.
"""
from __future__ import annotations

import numpy as np

CLASS_NAMES = ["circle", "square", "triangle"]
IMAGE_SIZE = 16


def _render(rng: np.random.Generator, label: int, size: int = IMAGE_SIZE) -> np.ndarray:
    img = rng.normal(0.05, 0.03, (size, size)).astype(np.float32)
    cy, cx = rng.uniform(5, size - 6, size=2)
    r = rng.uniform(2.5, 4.5)
    intensity = rng.uniform(0.7, 1.0)
    yy, xx = np.mgrid[0:size, 0:size]
    if label == 0:  # circle
        mask = (yy - cy) ** 2 + (xx - cx) ** 2 <= r**2
    elif label == 1:  # square
        mask = (np.abs(yy - cy) <= r) & (np.abs(xx - cx) <= r)
    else:  # triangle
        mask = (yy >= cy - r) & (yy <= cy + r) & (np.abs(xx - cx) <= (yy - (cy - r)) / 2)
    img[mask] = intensity + rng.normal(0, 0.03, mask.sum())
    return np.clip(img, 0, 1)


def make_dataset(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, 3, size=n)
    images = np.stack([_render(rng, int(y)) for y in labels])
    return images[:, None, :, :].astype(np.float32), labels.astype(np.int64)


def corrupt(images: np.ndarray, kind: str, seed: int = 0) -> np.ndarray:
    """Apply a controlled distribution shift to a copy of `images`."""
    rng = np.random.default_rng(seed)
    x = images.copy()
    if kind == "clean":
        return x
    if kind == "gaussian_noise":
        return np.clip(x + rng.normal(0, 0.35, x.shape), 0, 1).astype(np.float32)
    if kind == "low_contrast":
        return (0.5 + (x - 0.5) * 0.15).astype(np.float32)
    if kind == "occlusion":
        h, w = x.shape[2], x.shape[3]
        x[:, :, h // 4:3 * h // 4, w // 4:3 * w // 4] = 0.0  # hide the centre
        return x
    raise ValueError(f"unknown corruption: {kind}")


def make_ood(n: int, seed: int = 99) -> np.ndarray:
    """Out-of-distribution inputs: random noise with no shape at all."""
    rng = np.random.default_rng(seed)
    return rng.uniform(0, 1, (n, 1, IMAGE_SIZE, IMAGE_SIZE)).astype(np.float32)


# ---------------------------------------------------------------------------
# Real data: Fashion-MNIST (in-distribution) and MNIST (out-of-distribution)
#
# The original version of this project used synthetic 16x16 shapes. That
# task turned out too easy (100% clean accuracy), so the headline experiment
# now uses real data: Fashion-MNIST clothing images for training/testing,
# and MNIST handwritten digits as unfamiliar out-of-distribution inputs
# (same 28x28 grayscale format, completely different content). Files are
# the original IDX gzip files, downloaded with the standard library only
# (no torchvision dependency) into a gitignored data/ cache.
# ---------------------------------------------------------------------------
import gzip
import struct
import urllib.request
from pathlib import Path

FASHION_MNIST_URL = "https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion"
MNIST_URL = "https://storage.googleapis.com/cvdf-datasets/mnist"
FASHION_CLASS_NAMES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]
DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def parse_idx_images(raw: bytes) -> np.ndarray:
    """Parse uncompressed IDX image bytes to float32 array (n, 1, 28, 28) in [0, 1]."""
    magic, n, rows, cols = struct.unpack(">IIII", raw[:16])
    if magic != 2051:
        raise ValueError(f"bad IDX image magic number: {magic}")
    pixels = np.frombuffer(raw[16:], dtype=np.uint8).reshape(n, 1, rows, cols)
    return pixels.astype(np.float32) / 255.0


def parse_idx_labels(raw: bytes) -> np.ndarray:
    """Parse uncompressed IDX label bytes to int64 array (n,)."""
    magic, n = struct.unpack(">II", raw[:8])
    if magic != 2049:
        raise ValueError(f"bad IDX label magic number: {magic}")
    return np.frombuffer(raw[8:8 + n], dtype=np.uint8).astype(np.int64)


def _download(base_url: str, filename: str, cache_dir: Path) -> bytes:
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / filename
    if not path.exists():
        print(f"Downloading {base_url}/{filename} ...")
        urllib.request.urlretrieve(f"{base_url}/{filename}", path)
    return gzip.decompress(path.read_bytes())


def load_idx_dataset(base_url: str, cache_name: str, split: str,
                     data_dir: Path | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Load one split ('train' or 't10k') of an IDX dataset."""
    cache_dir = (data_dir or DEFAULT_DATA_DIR) / cache_name
    prefix = "train" if split == "train" else "t10k"
    images = parse_idx_images(
        _download(base_url, f"{prefix}-images-idx3-ubyte.gz", cache_dir))
    labels = parse_idx_labels(
        _download(base_url, f"{prefix}-labels-idx1-ubyte.gz", cache_dir))
    return images, labels


def load_fashion_mnist(
    train_size: int = 20000,
    val_size: int = 5000,
    test_size: int = 5000,
    seed: int = 0,
    data_dir: Path | None = None,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Fashion-MNIST splits. Train/val are disjoint subsets of the 60k
    training pool (shuffled with `seed`, so different seeds see different
    splits); test comes from the official 10k test set."""
    pool_x, pool_y = load_idx_dataset(FASHION_MNIST_URL, "fashion-mnist", "train", data_dir)
    test_x, test_y = load_idx_dataset(FASHION_MNIST_URL, "fashion-mnist", "t10k", data_dir)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(pool_x))
    train_idx = order[:train_size]
    val_idx = order[train_size:train_size + val_size]
    return {
        "train": (pool_x[train_idx], pool_y[train_idx]),
        "val": (pool_x[val_idx], pool_y[val_idx]),
        "test": (test_x[:test_size], test_y[:test_size]),
    }


def load_mnist_ood(n: int = 5000, data_dir: Path | None = None) -> np.ndarray:
    """MNIST test images as out-of-distribution inputs (labels unused:
    the model was never trained to recognise digits)."""
    images, _ = load_idx_dataset(MNIST_URL, "mnist", "t10k", data_dir)
    return images[:n]
