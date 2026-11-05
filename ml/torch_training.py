"""Generic PyTorch training loops (binary classification + regression) with early stopping."""
from __future__ import annotations

import copy

import numpy as np
import torch
from torch import nn


def _batches(n: int, batch: int, rng: np.random.Generator):
    idx = rng.permutation(n)
    for i in range(0, n, batch):
        yield idx[i:i + batch]


def train_torch(model: nn.Module, Xtr, ytr, Xva, yva, *, task: str = "binary",
                epochs: int = 30, batch: int = 512, lr: float = 1e-3,
                patience: int = 5, pos_weight: float | None = None, seed: int = 42) -> dict:
    """Train with Adam, keep the weights with the best validation loss.

    task="binary" uses BCEWithLogitsLoss (optionally class-weighted);
    task="regression" uses MSELoss. Returns the loss history per epoch.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    if task == "binary":
        pw = torch.tensor([pos_weight]) if pos_weight else None
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=pw)
    else:
        loss_fn = nn.MSELoss()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    Xtr_t, ytr_t = torch.tensor(Xtr, dtype=torch.float32), torch.tensor(ytr, dtype=torch.float32)
    Xva_t, yva_t = torch.tensor(Xva, dtype=torch.float32), torch.tensor(yva, dtype=torch.float32)

    history = {"train_loss": [], "val_loss": []}
    best_state, best_val, wait = None, float("inf"), 0
    for _ in range(epochs):
        model.train()
        total = 0.0
        for idx in _batches(len(Xtr_t), batch, rng):
            opt.zero_grad()
            loss = loss_fn(model(Xtr_t[idx]), ytr_t[idx])
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        model.eval()
        with torch.no_grad():  # batched validation keeps memory bounded on large datasets
            val = sum(loss_fn(model(Xva_t[i:i + 8192]), yva_t[i:i + 8192]).item() * len(yva_t[i:i + 8192])
                      for i in range(0, len(Xva_t), 8192)) / len(Xva_t)
        history["train_loss"].append(round(total / len(Xtr_t), 5))
        history["val_loss"].append(round(val, 5))
        if val < best_val - 1e-5:
            best_val, best_state, wait = val, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    history["best_epoch"] = int(np.argmin(history["val_loss"]) + 1)
    history["epochs_run"] = len(history["val_loss"])
    return history
