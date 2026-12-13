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


class ShapeCNN(nn.Module):
    def __init__(self, num_classes: int = 3, dropout: float = 0.3) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 4 * 4, 64), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def train_model(
    images: np.ndarray,
    labels: np.ndarray,
    seed: int = 0,
    epochs: int = 12,
    lr: float = 1e-3,
    batch_size: int = 64,
) -> ShapeCNN:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    x = torch.from_numpy(images)
    y = torch.from_numpy(labels)
    model = ShapeCNN()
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
def predict_deterministic(model: ShapeCNN, images: np.ndarray) -> np.ndarray:
    """Standard inference: dropout off, one forward pass."""
    model.eval()
    logits = model(torch.from_numpy(images))
    return torch.softmax(logits, dim=1).numpy()


@torch.no_grad()
def predict_mc_dropout(
    model: ShapeCNN, images: np.ndarray, n_samples: int = 50
) -> np.ndarray:
    """Monte Carlo Dropout: dropout on, `n_samples` stochastic passes.

    Returns an array of shape (n_samples, n, classes).
    """
    model.train()  # keeps dropout active; there are no batch-norm layers
    x = torch.from_numpy(images)
    passes = [torch.softmax(model(x), dim=1).numpy() for _ in range(n_samples)]
    model.eval()
    return np.stack(passes)
