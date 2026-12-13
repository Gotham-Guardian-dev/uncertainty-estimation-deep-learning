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


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """Fit temperature T on validation data by minimizing NLL.

    Temperature scaling (Guo et al., 2017) divides logits by a single
    scalar T > 0 before softmax. T > 1 softens overconfident predictions.
    It never changes the predicted class, only the confidence, which makes
    it the standard cheap calibration baseline. Fitted on validation data
    only; the test set is never used to choose T.
    """
    from scipy.optimize import minimize_scalar

    def nll(log_t: float) -> float:
        return negative_log_likelihood(softmax(logits / np.exp(log_t)), labels)

    result = minimize_scalar(nll, bounds=(-2, 2), method="bounded")
    return float(np.exp(result.x))


def apply_temperature(logits: np.ndarray, temperature: float) -> np.ndarray:
    return softmax(logits / temperature)


def auroc(scores: np.ndarray, is_positive: np.ndarray) -> float:
    """Area under ROC curve via the rank (Mann-Whitney) statistic.

    Used for OOD detection: score = predictive entropy, positive = OOD.
    0.5 is chance, 1.0 is perfect separation.
    """
    scores = np.asarray(scores, dtype=float)
    is_positive = np.asarray(is_positive, dtype=bool)
    order = np.argsort(scores)
    ranks = np.empty(len(scores), dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1)
    # average ranks for ties
    sorted_scores = scores[order]
    i = 0
    while i < len(scores):
        j = i
        while j + 1 < len(scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = ranks[order[i:j + 1]].mean()
        i = j + 1
    n_pos = is_positive.sum()
    n_neg = len(scores) - n_pos
    return float((ranks[is_positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))
