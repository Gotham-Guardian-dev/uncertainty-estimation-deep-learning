# Uncertainty Estimation in Deep Learning

A deep learning model should not only make predictions — it should estimate
how confident it is in them. When classifying an image, the model should
identify the object *and* indicate whether that prediction is reliable or
uncertain.

This project trains a convolutional neural network in PyTorch and compares
three ways of answering "how sure are you?":

1. **Deterministic CNN** — one forward pass, dropout off. The softmax score
   is taken at face value (the usual, often overconfident, baseline).
2. **Monte Carlo Dropout** (Gal & Ghahramani, 2016) — dropout stays on at
   test time; 50 stochastic forward passes are averaged. Their disagreement
   (mutual information) measures epistemic uncertainty.
3. **Deep ensemble** — 5 independently trained CNNs, averaged.

## What is measured

- **Accuracy** — is the prediction right?
- **Expected Calibration Error (ECE)** — when the model says "80% confident",
  is it right 80% of the time?
- **Negative log-likelihood and Brier score** — proper scoring rules that
  punish confident mistakes.
- **Predictive entropy / mutual information** — total and epistemic
  uncertainty.

## Distribution shift

Reliability matters most when the data changes. The same models are evaluated
on clean test images, three corruptions (Gaussian noise, low contrast,
centre occlusion), and pure-noise out-of-distribution inputs — where the
honest answer is *high uncertainty*, not a confident label.

The dataset is synthetic (circle / square / triangle shapes on 16×16
canvases) so the whole experiment is reproducible offline with fixed seeds
and controlled corruptions.

## Run it

```bash
pip install -r requirements.txt
python run_experiment.py   # writes results/results.json, .csv and plots
python -m pytest tests/    # unit tests for the metrics
```

## Results

See [`results/results.csv`](results/results.csv) for the full table and the
reliability diagrams generated in `results/` when you run the experiment. Headline findings from the committed run
are summarised in [`results/RESULTS.md`](results/RESULTS.md).

## References

- Gal, Y. & Ghahramani, Z. (2016). *Dropout as a Bayesian Approximation:
  Representing Model Uncertainty in Deep Learning.* ICML.
- Lakshminarayanan, B., Pritzel, A. & Blundell, C. (2017). *Simple and
  Scalable Predictive Uncertainty Estimation Using Deep Ensembles.* NeurIPS.
- Guo, C. et al. (2017). *On Calibration of Modern Neural Networks.* ICML.

## Companion project

[Bayesian Machine Learning: Regression and Uncertainty Prediction](https://github.com/Gotham-Guardian-dev/bayesian-machine-learning-regression) — the mathematical foundations of uncertainty, from priors and posteriors to predictive distributions.
