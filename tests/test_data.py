import struct

import numpy as np
import pytest

from src.data import corrupt, parse_idx_images, parse_idx_labels


def _idx_images(n=2, rows=28, cols=28, value=255):
    header = struct.pack(">IIII", 2051, n, rows, cols)
    return header + bytes([value]) * (n * rows * cols)


def _idx_labels(labels):
    return struct.pack(">II", 2049, len(labels)) + bytes(labels)


def test_parse_idx_images_shape_and_range():
    images = parse_idx_images(_idx_images())
    assert images.shape == (2, 1, 28, 28)
    assert images.dtype == np.float32
    assert images.max() == pytest.approx(1.0)


def test_parse_idx_labels():
    assert parse_idx_labels(_idx_labels([0, 9, 3])).tolist() == [0, 9, 3]


def test_parse_idx_rejects_bad_magic():
    with pytest.raises(ValueError):
        parse_idx_images(struct.pack(">IIII", 1234, 1, 28, 28) + bytes(28 * 28))
    with pytest.raises(ValueError):
        parse_idx_labels(struct.pack(">II", 1234, 1) + bytes(1))


def test_corruptions_preserve_shape_and_range():
    x = np.random.default_rng(0).uniform(0, 1, (4, 1, 28, 28)).astype(np.float32)
    for kind in ["clean", "gaussian_noise", "low_contrast", "occlusion"]:
        y = corrupt(x, kind, seed=1)
        assert y.shape == x.shape
        assert y.min() >= 0 and y.max() <= 1
    occluded = corrupt(x, "occlusion")
    assert np.all(occluded[:, :, 7:21, 7:21] == 0)
