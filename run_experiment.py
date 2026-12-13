"""Train, compare uncertainty methods, and stress-test under shift.

Methods compared
----------------
1. Deterministic CNN      - one forward pass, dropout off (the baseline).
2. Monte Carlo Dropout    - 50 stochastic passes, averaged.
3. Deep ensemble          - 5 independently trained CNNs, averaged.

Conditions: clean test data, three corruptions (Gaussian noise, low
contrast, centre occlusion) and pure-noise out-of-distribution inputs.
Writes results/results.json, results/results.csv and reliability plots.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.data import corrupt, make_dataset, make_ood
from src.metrics import mutual_information, predictive_entropy, summarise
from src.model import predict_deterministic, predict_mc_dropout, train_model

RESULTS = Path(__file__).parent / "results"
CONDITIONS = ["clean", "gaussian_noise", "low_contrast", "occlusion"]


def reliability_plot(probs: np.ndarray, labels: np.ndarray, path: Path, title: str) -> None:
    confidence = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == labels).astype(float)
    bins = np.linspace(0, 1, 11)
    centres, accuracies = [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        in_bin = (confidence > lo) & (confidence <= hi)
        if in_bin.sum() >= 5:
            centres.append(confidence[in_bin].mean())
            accuracies.append(correct[in_bin].mean())
    plt.figure(figsize=(5, 5))
    plt.plot([0, 1], [0, 1], "--", color="grey", label="perfect calibration")
    plt.plot(centres, accuracies, "o-", label=title)
    plt.xlabel("mean predicted confidence")
    plt.ylabel("empirical accuracy")
    plt.title(f"Reliability diagram — {title}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.savefig(path.with_suffix(".svg"))
    plt.close()


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    train_x, train_y = make_dataset(4000, seed=1)
    test_x, test_y = make_dataset(1000, seed=2)
    ood_x = make_ood(500)

    print("Training 5 CNNs for the ensemble (first one is also the MC-dropout model)...")
    models = [train_model(train_x, train_y, seed=s) for s in range(5)]

    rows: list[dict] = []
    for condition in CONDITIONS:
        x = corrupt(test_x, condition, seed=3)
        deterministic = predict_deterministic(models[0], x)
        mc_samples = predict_mc_dropout(models[0], x, n_samples=50)
        ensemble = np.mean([predict_deterministic(m, x) for m in models], axis=0)
        for method, probs in [
            ("deterministic", deterministic),
            ("mc_dropout", mc_samples.mean(axis=0)),
            ("deep_ensemble", ensemble),
        ]:
            row = {"condition": condition, "method": method, **summarise(probs, test_y)}
            if method == "mc_dropout":
                row["mean_mutual_information"] = round(
                    float(mutual_information(mc_samples).mean()), 4
                )
            rows.append(row)
            print(row)
        if condition == "clean":
            reliability_plot(deterministic, test_y, RESULTS / "reliability_deterministic.png", "deterministic")
            reliability_plot(mc_samples.mean(axis=0), test_y, RESULTS / "reliability_mc_dropout.png", "MC dropout")

    # Out-of-distribution: there is no correct label, so the honest answer is
    # high uncertainty. Compare mean entropy / confidence on noise vs clean.
    ood = {
        "deterministic_mean_confidence": round(float(predict_deterministic(models[0], ood_x).max(axis=1).mean()), 4),
        "mc_dropout_mean_entropy": round(float(predictive_entropy(predict_mc_dropout(models[0], ood_x).mean(axis=0)).mean()), 4),
        "mc_dropout_mean_mutual_information": round(float(mutual_information(predict_mc_dropout(models[0], ood_x)).mean()), 4),
        "clean_mc_dropout_mean_entropy": round(float(predictive_entropy(predict_mc_dropout(models[0], test_x).mean(axis=0)).mean()), 4),
    }
    print("OOD:", ood)

    (RESULTS / "results.json").write_text(json.dumps({"rows": rows, "ood": ood}, indent=2))
    with open(RESULTS / "results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=sorted({k for r in rows for k in r}))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved results to {RESULTS}")


if __name__ == "__main__":
    main()
