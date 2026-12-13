"""Synthetic shape-image dataset.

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
        x[:, :, 4:12, 4:12] = 0.05  # hide the centre of every shape
        return x
    raise ValueError(f"unknown corruption: {kind}")


def make_ood(n: int, seed: int = 99) -> np.ndarray:
    """Out-of-distribution inputs: random noise with no shape at all."""
    rng = np.random.default_rng(seed)
    return rng.uniform(0, 1, (n, 1, IMAGE_SIZE, IMAGE_SIZE)).astype(np.float32)
