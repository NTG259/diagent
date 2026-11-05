"""PyTorch architectures used by the Prediction and Recommendation agents."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn


class MLPClassifier(nn.Module):
    """Tabular MLP: in -> 128 -> 64 -> 1 logit (ReLU, BatchNorm, Dropout)."""

    def __init__(self, n_in: int, hidden=(128, 64), dropout: float = 0.2):
        super().__init__()
        layers, prev = [], n_in
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


class CNN1DClassifier(nn.Module):
    """1D CNN treating the standardized feature vector as a 1-channel sequence."""

    def __init__(self, n_in: int, channels=(32, 64), dropout: float = 0.2):
        super().__init__()
        c1, c2 = channels
        self.features = nn.Sequential(
            nn.Conv1d(1, c1, kernel_size=3, padding=1), nn.BatchNorm1d(c1), nn.ReLU(),
            nn.Conv1d(c1, c2, kernel_size=3, padding=1), nn.BatchNorm1d(c2), nn.ReLU(),
            nn.AdaptiveMaxPool1d(4),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(c2 * 4, 32),
                                  nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):
        return self.head(self.features(x.unsqueeze(1))).squeeze(-1)


class SeqForecaster(nn.Module):
    """Recurrent forecaster (RNN / LSTM / GRU) predicting the next glucose value."""

    def __init__(self, cell: str = "lstm", n_in: int = 2, hidden: int = 64, layers: int = 1):
        super().__init__()
        rnn_cls = {"rnn": nn.RNN, "lstm": nn.LSTM, "gru": nn.GRU}[cell]
        self.rnn = rnn_cls(n_in, hidden, num_layers=layers, batch_first=True)
        self.out = nn.Linear(hidden, 1)

    def forward(self, x):
        h, _ = self.rnn(x)
        return self.out(h[:, -1]).squeeze(-1)


class QNetwork(nn.Module):
    """Q(s, .) approximator for DQN."""

    def __init__(self, n_state: int, n_action: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_state, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, n_action))

    def forward(self, x):
        return self.net(x)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def predict_proba(model: nn.Module, X, batch: int = 8192) -> np.ndarray:
    """Sigmoid scores for a numpy matrix, in eval mode, without gradients."""
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            xb = torch.tensor(X[i:i + batch], dtype=torch.float32)
            out.append(torch.sigmoid(model(xb)).numpy())
    return np.concatenate(out)
