"""Train next-reading blood-glucose forecasters (Prediction Agent - "Dự đoán" branch).

Data : UCI Diabetes (Kahn) - irregular self-monitored BG readings of 70 patients.
Input: window of the last L readings, each step = [glucose_z, hours_since_prev/24].
Split: by PATIENT (train/val/test) so no patient appears in two splits.
Models: persistence & window-mean baselines, RNN, LSTM, GRU (PyTorch).

Run: python -m ml.train_glucose_forecaster
"""
from __future__ import annotations

import matplotlib
import numpy as np
import torch

from ml.common import FIGURES_DIR, MODELS_DIR, REPORTS_DIR, save_json, set_seed
from ml.data_loader import load_kahn_glucose
from ml.torch_models import SeqForecaster, count_params
from ml.torch_training import train_torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

WINDOW = 8


def make_windows(series, mean, std):
    """Slide a window over each patient series -> (X[n, L, 2], y_raw[n], last_raw[n])."""
    X, y, last = [], [], []
    for df in series:
        g = df["glucose"].to_numpy()
        dt = df["time"].diff().dt.total_seconds().fillna(0).to_numpy() / 3600
        dt = np.clip(dt, 0, 24) / 24
        z = (g - mean) / std
        for i in range(WINDOW, len(g)):
            X.append(np.stack([z[i - WINDOW:i], dt[i - WINDOW + 1:i + 1]], axis=1))
            y.append(g[i])
            last.append(g[i - 1])
    return np.array(X, dtype=np.float32), np.array(y), np.array(last)


def metrics(y, pred):
    err = pred - y
    return {"mae": round(float(np.abs(err).mean()), 2), "rmse": round(float(np.sqrt((err ** 2).mean())), 2)}


def main():
    set_seed(42)
    data = load_kahn_glucose()
    ids = np.random.default_rng(42).permutation(sorted(data))
    n = len(ids)
    parts = {"train": ids[:int(0.7 * n)], "val": ids[int(0.7 * n):int(0.85 * n)], "test": ids[int(0.85 * n):]}
    train_vals = np.concatenate([data[i]["glucose"].to_numpy() for i in parts["train"]])
    mean, std = float(train_vals.mean()), float(train_vals.std())
    sets = {k: make_windows([data[i] for i in v], mean, std) for k, v in parts.items()}
    (Xtr, ytr, _), (Xva, yva, lva), (Xte, yte, lte) = sets["train"], sets["val"], sets["test"]

    results = {
        "persistence": {"val": metrics(yva, lva), "test": metrics(yte, lte)},
        "window_mean": {"val": metrics(yva, Xva[:, :, 0].mean(1) * std + mean),
                        "test": metrics(yte, Xte[:, :, 0].mean(1) * std + mean)},
    }
    histories, preds, models = {}, {}, {}
    for cell in ("rnn", "lstm", "gru"):
        model = SeqForecaster(cell)
        histories[cell] = train_torch(model, Xtr, (ytr - mean) / std, Xva, (yva - mean) / std,
                                      task="regression", epochs=60, batch=128, lr=1e-3, patience=8)
        model.eval()
        with torch.no_grad():
            pva = model(torch.tensor(Xva)).numpy() * std + mean
            pte = model(torch.tensor(Xte)).numpy() * std + mean
        results[cell] = {"val": metrics(yva, pva), "test": metrics(yte, pte), "params": count_params(model)}
        preds[cell], models[cell] = pte, model

    best = min(("rnn", "lstm", "gru"), key=lambda c: results[c]["val"]["mae"])
    torch.save({"cell": best, "state": models[best].state_dict(), "mean": mean, "std": std,
                "window": WINDOW}, MODELS_DIR / "glucose_forecaster.pt")
    report = {"patients": {k: len(v) for k, v in parts.items()},
              "windows": {k: int(len(v[1])) for k, v in sets.items()},
              "glucose_mean": round(mean, 2), "glucose_std": round(std, 2), "window": WINDOW,
              "selected": best, "models": results, "histories": histories}
    save_json(report, REPORTS_DIR / "glucose_forecaster.json")

    fig, ax = plt.subplots(1, 2, figsize=(14, 4.3))
    names = list(results)
    ax[0].bar(names, [results[m]["test"]["mae"] for m in names], color="#5b8c6e")
    ax[0].set(title="MAE trên tập test (mg/dL) - thấp hơn là tốt hơn", ylabel="MAE")
    for i, m in enumerate(names):
        ax[0].text(i, results[m]["test"]["mae"] + 0.5, f"{results[m]['test']['mae']:.1f}", ha="center")
    k = slice(0, 120)
    ax[1].plot(yte[k], "k.-", lw=0.8, label="Thực tế")
    ax[1].plot(preds[best][k], "-", color="#c0392b", label=f"Dự báo {best.upper()}")
    ax[1].plot(lte[k], ":", color="gray", label="Persistence")
    ax[1].set(title="120 lần đo đầu của bệnh nhân test", xlabel="Lần đo", ylabel="mg/dL")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "glucose_forecaster.png", dpi=150)
    plt.close(fig)
    print({m: r["test"] for m, r in results.items()}, "selected", best)


if __name__ == "__main__":
    main()
