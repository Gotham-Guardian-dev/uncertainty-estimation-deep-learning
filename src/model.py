"""Small CNN with dropout, plus Monte Carlo Dropout inference.

Monte Carlo Dropout (Gal & Ghahramani, 2016): leaving dropout ON at test
time and averaging many stochastic forward passes approximates Bayesian
inference over the network weights. The spread of those passes is the
model's epistemic uncertainty.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn


class UncertaintyCNN(nn.Module):
    """Small CNN with dropout before the final layer.

    Adaptive pooling makes the same architecture work for 16x16 synthetic
    shapes and 28x28 Fashion-MNIST images.
    """

    def __init__(self, num_classes: int = 10, dropout: float = 0.3) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d(4),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 4 * 4, 64), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


# Backwards-compatible alias (the synthetic-shapes version used this name).
ShapeCNN = UncertaintyCNN


def train_model(
    images: np.ndarray,
    labels: np.ndarray,
    seed: int = 0,
    epochs: int = 12,
    lr: float = 1e-3,
    batch_size: int = 64,
) -> UncertaintyCNN:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    x = torch.from_numpy(images)
    y = torch.from_numpy(labels)
    model = UncertaintyCNN(num_classes=int(labels.max()) + 1)
    optimiser = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    for _ in range(epochs):
        model.train()
        order = rng.permutation(len(x))
        for start in range(0, len(x), batch_size):
            idx = torch.from_numpy(order[start:start + batch_size])
            optimiser.zero_grad()
            loss = loss_fn(model(x[idx]), y[idx])
            loss.backward()
            optimiser.step()
    return model


@torch.no_grad()
def predict_deterministic(model: UncertaintyCNN, images: np.ndarray) -> np.ndarray:
    """Standard inference: dropout off, one forward pass."""
    model.eval()
    batches = [model(torch.from_numpy(images[i:i + 512]))
               for i in range(0, len(images), 512)]
    return torch.softmax(torch.cat(batches), dim=1).numpy()


@torch.no_grad()
def predict_mc_dropout(
    model: UncertaintyCNN, images: np.ndarray, n_samples: int = 50
) -> np.ndarray:
    """Monte Carlo Dropout: dropout on, `n_samples` stochastic passes.

    Returns an array of shape (n_samples, n, classes).
    """
    model.eval()
    for module in model.modules():  # dropout on, batch-norm stays in eval mode
        if isinstance(module, nn.Dropout):
            module.train()
    passes = []
    for _ in range(n_samples):
        batches = [model(torch.from_numpy(images[i:i + 512]))
                   for i in range(0, len(images), 512)]
        passes.append(torch.softmax(torch.cat(batches), dim=1).numpy())
    model.eval()
    return np.stack(passes)


@torch.no_grad()
def predict_logits(model: UncertaintyCNN, images: np.ndarray) -> np.ndarray:
    """Raw logits (pre-softmax), needed for temperature scaling."""
    model.eval()
    batches = [model(torch.from_numpy(images[i:i + 512]))
               for i in range(0, len(images), 512)]
    return torch.cat(batches).numpy()
