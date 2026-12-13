"""Train on Fashion-MNIST, compare uncertainty methods, stress-test shift.

Data
----
In-distribution: Fashion-MNIST (real 28x28 clothing images). Per seed,
20,000 training and 5,000 validation images are drawn from the 60k pool
(different split per seed); evaluation uses 1,500 official test images.
Out-of-distribution: 1,500 MNIST handwritten-digit test images. The model
was never trained on digits, so there is no meaningful "correct" clothing
label for them: on OOD inputs we report only confidence, predictive
entropy, mutual information and entropy-based OOD-detection AUROC.
ECE/NLL/Brier are NOT reported for OOD (an earlier synthetic version of
this project incorrectly implied they were).

Methods compared (per seed; 3 seeds, results reported as mean +/- std)
----------------------------------------------------------------------
1. Deterministic CNN      - one forward pass, dropout off (the baseline).
2. Temperature scaling    - deterministic logits / T, T fitted on the
                            validation split by minimizing NLL.
3. Monte Carlo Dropout    - 50 stochastic passes of model 1, averaged.
4. Deep ensemble          - 5 independently trained CNNs, averaged.

Conditions: clean test data and three corruptions (Gaussian noise,
low contrast, centre occlusion), plus MNIST as OOD.
Writes results/results.json, results/results.csv and reliability plots.
Runtime on a modest CPU: roughly 25-35 minutes (15 CNN trainings).
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.data import corrupt, load_fashion_mnist, load_mnist_ood
from src.metrics import (
    apply_temperature,
    auroc,
    fit_temperature,
    mutual_information,
    predictive_entropy,
    summarise,
)
from src.model import (
    predict_deterministic,
    predict_logits,
    predict_mc_dropout,
    train_model,
)

RESULTS = Path(__file__).parent / "results"
CONDITIONS = ["clean", "gaussian_noise", "low_contrast", "occlusion"]
METHODS = ["deterministic", "temperature_scaling", "mc_dropout", "deep_ensemble"]
SEEDS = [0, 1, 2]
TRAIN_SIZE, VAL_SIZE, TEST_SIZE, OOD_SIZE = 20000, 5000, 1500, 1500
EPOCHS = 10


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
    plt.title(f"Reliability diagram - {title} (clean Fashion-MNIST, seed 0)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.savefig(path.with_suffix(".svg"))
    plt.close()


def run_seed(seed: int, ood_x: np.ndarray) -> dict:
    """One full repetition: fresh split, 5-model ensemble, all methods."""
    data = load_fashion_mnist(TRAIN_SIZE, VAL_SIZE, TEST_SIZE, seed=seed)
    train_x, train_y = data["train"]
    val_x, val_y = data["val"]
    test_x, test_y = data["test"]

    print(f"[seed {seed}] training 5 CNNs ...", flush=True)
    models = [
        train_model(train_x, train_y, seed=100 * seed + i,
                    epochs=EPOCHS, lr=2e-3, batch_size=128)
        for i in range(5)
    ]
    temperature = fit_temperature(predict_logits(models[0], val_x), val_y)
    print(f"[seed {seed}] fitted temperature T = {temperature:.3f}", flush=True)

    def method_probs(x: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray | None]]:
        """Mean probs per method, plus stochastic samples where available."""
        logits = predict_logits(models[0], x)
        mc_samples = predict_mc_dropout(models[0], x, n_samples=50)
        ensemble_samples = np.stack([predict_deterministic(m, x) for m in models])
        from src.metrics import softmax
        return {
            "deterministic": (softmax(logits), None),
            "temperature_scaling": (apply_temperature(logits, temperature), None),
            "mc_dropout": (mc_samples.mean(axis=0), mc_samples),
            "deep_ensemble": (ensemble_samples.mean(axis=0), ensemble_samples),
        }

    rows = []
    clean_entropy = {}
    for condition in CONDITIONS:
        x = corrupt(test_x, condition, seed=3)
        for method, (probs, samples) in method_probs(x).items():
            row = {"seed": seed, "condition": condition, "method": method,
                   **summarise(probs, test_y)}
            if samples is not None:
                row["mean_mutual_information"] = round(
                    float(mutual_information(samples).mean()), 4)
            rows.append(row)
            if condition == "clean":
                clean_entropy[method] = predictive_entropy(probs)
        print(f"[seed {seed}] {condition} done", flush=True)

    # OOD (MNIST digits): no clothing label exists, so no accuracy/ECE/NLL/
    # Brier. Report confidence/entropy/MI for every method, and AUROC of
    # entropy as an OOD detector (clean Fashion-MNIST vs MNIST).
    ood_rows = []
    for method, (probs, samples) in method_probs(ood_x).items():
        entropy = predictive_entropy(probs)
        row = {
            "seed": seed, "method": method,
            "ood_mean_confidence": round(float(probs.max(axis=1).mean()), 4),
            "ood_mean_entropy": round(float(entropy.mean()), 4),
            "clean_mean_entropy": round(float(clean_entropy[method].mean()), 4),
            "ood_auroc_entropy": round(float(auroc(
                np.concatenate([clean_entropy[method], entropy]),
                np.array([False] * len(clean_entropy[method])
                         + [True] * len(entropy)))), 4),
        }
        if samples is not None:
            row["ood_mean_mutual_information"] = round(
                float(mutual_information(samples).mean()), 4)
        ood_rows.append(row)
    print(f"[seed {seed}] OOD done", flush=True)

    if seed == 0:
        reliability_plot(predict_deterministic(models[0], test_x), test_y,
                         RESULTS / "reliability_deterministic.png", "deterministic")
        mc = predict_mc_dropout(models[0], test_x, n_samples=50).mean(axis=0)
        reliability_plot(mc, test_y, RESULTS / "reliability_mc_dropout.png", "MC dropout")

    return {"seed": seed, "temperature": round(temperature, 4),
            "rows": rows, "ood_rows": ood_rows}


def aggregate(per_seed: list[dict], key: str, group_fields: list[str]) -> list[dict]:
    """Mean +/- std across seeds for every numeric field."""
    groups: dict[tuple, list[dict]] = {}
    for entry in per_seed:
        for row in entry[key]:
            groups.setdefault(tuple(row[f] for f in group_fields), []).append(row)
    aggregated = []
    for group_key, rows in sorted(groups.items()):
        out = dict(zip(group_fields, group_key))
        out["n_seeds"] = len(rows)
        for field in rows[0]:
            if field in group_fields or field == "seed":
                continue
            values = [r[field] for r in rows if field in r]
            if values:
                out[f"{field}_mean"] = round(float(np.mean(values)), 4)
                out[f"{field}_std"] = round(float(np.std(values)), 4)
        aggregated.append(out)
    return aggregated


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    ood_x = load_mnist_ood(OOD_SIZE)
    per_seed = [run_seed(seed, ood_x) for seed in SEEDS]
    summary = aggregate(per_seed, "rows", ["condition", "method"])
    ood_summary = aggregate(per_seed, "ood_rows", ["method"])
    output = {
        "config": {
            "dataset": "Fashion-MNIST (in-distribution), MNIST test (OOD)",
            "train_size": TRAIN_SIZE, "val_size": VAL_SIZE,
            "test_size": TEST_SIZE, "ood_size": OOD_SIZE,
            "epochs": EPOCHS, "ensemble_members": 5, "mc_dropout_passes": 50,
            "seeds": SEEDS,
            "temperatures": {str(e["seed"]): e["temperature"] for e in per_seed},
        },
        "summary_mean_std_across_seeds": summary,
        "ood_summary_mean_std_across_seeds": ood_summary,
        "per_seed": per_seed,
    }
    (RESULTS / "results.json").write_text(json.dumps(output, indent=2))
    with open(RESULTS / "results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    for row in summary + ood_summary:
        print(row)
    print(f"\nSaved results to {RESULTS}")


if __name__ == "__main__":
    main()
