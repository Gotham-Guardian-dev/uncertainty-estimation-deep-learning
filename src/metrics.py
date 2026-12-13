"""Calibration and uncertainty metrics (pure NumPy, unit-tested)."""
from __future__ import annotations

import numpy as np


def _check(probs: np.ndarray, labels: np.ndarray) -> None:
    if probs.ndim != 2 or probs.shape[0] != labels.shape[0]:
        raise ValueError("probs must be (n, classes) and labels (n,)")
    if np.any(probs < 0) or not np.allclose(probs.sum(axis=1), 1, atol=1e-5):
        raise ValueError("each row of probs must be a probability distribution")


def accuracy(probs: np.ndarray, labels: np.ndarray) -> float:
    _check(probs, labels)
    return float((probs.argmax(axis=1) == labels).mean())


def negative_log_likelihood(probs: np.ndarray, labels: np.ndarray) -> float:
    _check(probs, labels)
    p = np.clip(probs[np.arange(len(labels)), labels], 1e-12, 1)
    return float(-np.log(p).mean())


def brier_score(probs: np.ndarray, labels: np.ndarray) -> float:
    _check(probs, labels)
    one_hot = np.eye(probs.shape[1])[labels]
    return float(((probs - one_hot) ** 2).sum(axis=1).mean())


def expected_calibration_error(
    probs: np.ndarray, labels: np.ndarray, n_bins: int = 10
) -> float:
    """ECE: average gap between confidence and accuracy, weighted by bin size.

    A perfectly calibrated model that says "80% confident" is right 80% of
    the time, so its ECE is 0.
    """
    _check(probs, labels)
    confidence = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == labels).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        in_bin = (confidence > lo) & (confidence <= hi)
        if in_bin.any():
            ece += in_bin.mean() * abs(correct[in_bin].mean() - confidence[in_bin].mean())
    return float(ece)


def predictive_entropy(probs: np.ndarray) -> np.ndarray:
    """Total uncertainty of each prediction, in nats."""
    p = np.clip(probs, 1e-12, 1)
    return -(p * np.log(p)).sum(axis=1)


def mutual_information(sample_probs: np.ndarray) -> np.ndarray:
    """Epistemic uncertainty from a stack of stochastic predictions.

    `sample_probs` has shape (n_samples, n, classes). Mutual information =
    entropy of the mean prediction minus mean entropy of individual samples.
    It is high when stochastic forward passes *disagree* — the signature of
    the model not knowing, rather than the data being inherently noisy.
    """
    mean_probs = sample_probs.mean(axis=0)
    return predictive_entropy(mean_probs) - np.stack(
        [predictive_entropy(p) for p in sample_probs]
    ).mean(axis=0)


def summarise(probs: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": round(accuracy(probs, labels), 4),
        "ece": round(expected_calibration_error(probs, labels), 4),
        "nll": round(negative_log_likelihood(probs, labels), 4),
        "brier": round(brier_score(probs, labels), 4),
        "mean_confidence": round(float(probs.max(axis=1).mean()), 4),
        "mean_entropy": round(float(predictive_entropy(probs).mean()), 4),
    }
