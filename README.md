# Uncertainty Estimation in Deep Learning

A deep learning model should not only make predictions — it should estimate
how confident it is in them. When classifying an image, the model should
identify the object *and* indicate whether that prediction is reliable or
uncertain.

This project trains a convolutional neural network in PyTorch on
**Fashion-MNIST** (real 28×28 clothing images) and compares four ways of
answering "how sure are you?":

1. **Deterministic CNN** — one forward pass, dropout off. The softmax score
   is taken at face value (the usual, often overconfident, baseline).
2. **Temperature scaling** (Guo et al., 2017) — deterministic logits divided
   by a single scalar T fitted on a validation split by minimizing NLL.
   It changes confidence, never the predicted class.
3. **Monte Carlo Dropout** (Gal & Ghahramani, 2016) — dropout stays on at
   test time; 50 stochastic forward passes are averaged. Their disagreement
   (mutual information) measures epistemic uncertainty.
4. **Deep ensemble** (Lakshminarayanan et al., 2017) — 5 independently
   trained CNNs, averaged.

> An earlier version used synthetic 16×16 shapes (circle/square/triangle).
> That task was too easy — 100% clean accuracy — so the headline experiment
> moved to real data. The synthetic generator remains in `src/data.py` for
> quick offline checks, but no headline claim rests on it.

## Data and protocol

- **In-distribution:** Fashion-MNIST. Per seed, 20,000 training and 5,000
  validation images are drawn from the 60k pool (a different split per
  seed); evaluation uses 1,500 official test images. Three seeds; results
  are reported as mean ± std across seeds.
- **Out-of-distribution:** 1,500 MNIST handwritten-digit test images. Same
  format, completely different content. Digits have no clothing label, so
  on OOD inputs we report only mean confidence, predictive entropy, mutual
  information and entropy-based OOD-detection AUROC — **not** accuracy,
  ECE, NLL or Brier score.
- Data files are the original IDX gzip files, downloaded with the Python
  standard library only (no torchvision) into a gitignored `data/` cache
  on first run.

## What is measured

- **Accuracy** — is the prediction right?
- **Expected Calibration Error (ECE)** — when the model says "80% confident",
  is it right 80% of the time?
- **Negative log-likelihood and Brier score** — proper scoring rules that
  punish confident mistakes.
- **Predictive entropy / mutual information** — total and epistemic
  uncertainty.
- **OOD AUROC** — can entropy separate Fashion-MNIST from MNIST digits?

## Distribution shift

Reliability matters most when the data changes. The same models are
evaluated on clean test images, three corruptions (Gaussian noise, low
contrast, centre occlusion), and MNIST digits as unfamiliar inputs — where
the honest answer is *high uncertainty*, not a confident clothing label.

## Run it

```bash
pip install -r requirements.txt
python run_experiment.py   # downloads data, writes results/ (about 25-35 min on CPU)
python -m pytest tests/    # unit tests for metrics, temperature scaling, data parsing
```

## Results

See [`results/results.csv`](results/results.csv) for the full table
(mean ± std across 3 seeds; per-seed values in
[`results/results.json`](results/results.json)) and
[`results/RESULTS.md`](results/RESULTS.md) for interpretation, including
where the uncertainty methods help only modestly and where they fail.

## References

- Gal, Y. & Ghahramani, Z. (2016). *Dropout as a Bayesian Approximation:
  Representing Model Uncertainty in Deep Learning.* ICML.
- Lakshminarayanan, B., Pritzel, A. & Blundell, C. (2017). *Simple and
  Scalable Predictive Uncertainty Estimation Using Deep Ensembles.* NeurIPS.
- Guo, C. et al. (2017). *On Calibration of Modern Neural Networks.* ICML.
- Xiao, H. et al. (2017). *Fashion-MNIST: a Novel Image Dataset for
  Benchmarking Machine Learning Algorithms.* arXiv:1708.07747.

## Companion project

[Bayesian Machine Learning: Regression and Uncertainty Prediction](https://github.com/Gotham-Guardian-dev/bayesian-machine-learning-regression) — the mathematical foundations of uncertainty, from priors and posteriors to predictive distributions.
