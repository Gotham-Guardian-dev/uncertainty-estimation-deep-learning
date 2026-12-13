import numpy as np
import pytest

from src.metrics import (
    accuracy,
    brier_score,
    expected_calibration_error,
    mutual_information,
    negative_log_likelihood,
    predictive_entropy,
)


def test_perfect_predictions():
    probs = np.eye(3)[[0, 1, 2]]
    labels = np.array([0, 1, 2])
    assert accuracy(probs, labels) == 1.0
    assert expected_calibration_error(probs, labels) == pytest.approx(0.0)
    assert brier_score(probs, labels) == pytest.approx(0.0)
    assert negative_log_likelihood(probs, labels) == pytest.approx(0.0, abs=1e-9)


def test_overconfident_wrong_predictions_have_high_ece():
    probs = np.tile([0.99, 0.005, 0.005], (100, 1))
    labels = np.ones(100, dtype=int)  # always wrong, always 99% confident
    assert expected_calibration_error(probs, labels) == pytest.approx(0.99, abs=0.01)


def test_entropy_bounds():
    certain = np.array([[1.0, 0.0, 0.0]])
    uniform = np.array([[1 / 3, 1 / 3, 1 / 3]])
    assert predictive_entropy(certain)[0] == pytest.approx(0.0, abs=1e-9)
    assert predictive_entropy(uniform)[0] == pytest.approx(np.log(3))


def test_mutual_information_zero_when_passes_agree():
    samples = np.tile(np.array([[0.8, 0.1, 0.1]]), (20, 1, 1))
    assert mutual_information(samples)[0] == pytest.approx(0.0, abs=1e-9)


def test_mutual_information_positive_when_passes_disagree():
    samples = np.array([[[0.95, 0.05, 0.0]], [[0.05, 0.95, 0.0]]])
    assert mutual_information(samples)[0] > 0.3


def test_invalid_probabilities_rejected():
    with pytest.raises(ValueError):
        accuracy(np.array([[0.5, 0.6]]), np.array([0]))


from src.metrics import apply_temperature, auroc, fit_temperature, softmax


def test_temperature_scaling_softens_overconfident_logits():
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 3, 500)
    logits = np.eye(3)[labels] * 2 + rng.normal(0, 1.5, (500, 3))
    logits *= 4  # artificially overconfident
    temperature = fit_temperature(logits, labels)
    assert temperature > 1.5
    before = negative_log_likelihood(softmax(logits), labels)
    after = negative_log_likelihood(apply_temperature(logits, temperature), labels)
    assert after < before
    # temperature never changes the predicted class
    assert (apply_temperature(logits, temperature).argmax(1) == logits.argmax(1)).all()


def test_auroc_perfect_and_chance():
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    assert auroc(scores, np.array([False, False, True, True])) == pytest.approx(1.0)
    assert auroc(np.ones(4), np.array([True, False, True, False])) == pytest.approx(0.5)
