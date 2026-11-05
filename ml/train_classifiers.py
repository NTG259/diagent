"""Train diabetes risk classifiers (Prediction Agent - "Phân loại" branch).

Datasets: CDC BRFSS 2015 (lifestyle survey) and Pima (clinical).
Models : Logistic Regression baseline, MLP and 1D-CNN (PyTorch).
Protocol: stratified train/val/test 70/15/15, preprocessing fit on train only,
model + threshold selected on validation, test reported once.

Run: python -m ml.train_classifiers
"""
from __future__ import annotations

import joblib
import matplotlib
import numpy as np
import torch
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ml.common import (FIGURES_DIR, MODELS_DIR, REPORTS_DIR, best_f1_threshold,
                       classification_metrics, save_json, set_seed)
from ml.data_loader import load_cdc, load_pima
from ml.torch_models import CNN1DClassifier, MLPClassifier, count_params, predict_proba
from ml.torch_training import train_torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

CONFIGS = {
    "cdc": {"loader": load_cdc, "epochs": 25, "batch": 1024, "lr": 1e-3},
    "pima": {"loader": load_pima, "epochs": 200, "batch": 32, "lr": 1e-3},
}


def split(X, y, seed=42):
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.30, stratify=y, random_state=seed)
    X_va, X_te, y_va, y_te = train_test_split(X_tmp, y_tmp, test_size=0.50, stratify=y_tmp,
                                              random_state=seed)
    return X_tr, X_va, X_te, y_tr, y_va, y_te


def run_dataset(name: str, cfg: dict) -> dict:
    set_seed(42)
    X, y = cfg["loader"]()
    X_tr, X_va, X_te, y_tr, y_va, y_te = split(X, y)
    prep = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    A_tr = prep.fit_transform(X_tr)  # fit on train only -> no leakage
    A_va, A_te = prep.transform(X_va), prep.transform(X_te)
    pos_weight = float((y_tr == 0).sum() / (y_tr == 1).sum())

    results, probs, histories, models = {}, {}, {}, {}
    # Baseline: class-balanced logistic regression
    lr = LogisticRegression(max_iter=2000, class_weight="balanced").fit(A_tr, y_tr)
    probs["logreg"] = (lr.predict_proba(A_va)[:, 1], lr.predict_proba(A_te)[:, 1])
    models["logreg"] = lr
    # Deep models
    for arch, cls in (("mlp", MLPClassifier), ("cnn1d", CNN1DClassifier)):
        model = cls(A_tr.shape[1])
        histories[arch] = train_torch(model, A_tr, y_tr.values, A_va, y_va.values,
                                      epochs=cfg["epochs"], batch=cfg["batch"], lr=cfg["lr"],
                                      patience=6 if name == "cdc" else 20, pos_weight=pos_weight)
        probs[arch] = (predict_proba(model, A_va), predict_proba(model, A_te))
        models[arch] = model
        results.setdefault(arch, {})["params"] = count_params(model)

    for arch, (p_va, p_te) in probs.items():
        thr = best_f1_threshold(y_va.values, p_va)  # chosen on validation
        results.setdefault(arch, {}).update({
            "val": classification_metrics(y_va, p_va, thr),
            "test": classification_metrics(y_te, p_te, thr),
            "test_at_0.5": classification_metrics(y_te, p_te, 0.5),
        })
    best = max(("mlp", "cnn1d"), key=lambda a: results[a]["val"]["roc_auc"])
    joblib.dump(prep, MODELS_DIR / f"{name}_preprocessor.joblib")
    joblib.dump(lr, MODELS_DIR / f"{name}_logreg.joblib")
    torch.save({"arch": best, "n_in": A_tr.shape[1], "state": models[best].state_dict(),
                "threshold": results[best]["val"]["threshold"],
                "features": list(X.columns)}, MODELS_DIR / f"{name}_deep.pt")

    report = {"dataset": name, "n_rows": int(len(y)), "positive_rate": round(float(y.mean()), 4),
              "split": {"train": len(y_tr), "val": len(y_va), "test": len(y_te)},
              "features": list(X.columns), "selected_deep_model": best,
              "models": results, "histories": histories}
    save_json(report, REPORTS_DIR / f"classifier_{name}.json")
    plot_reports(name, report, probs, y_te.values)
    return report


def plot_reports(name, report, probs, y_te):
    """ROC curves, confusion matrix of the selected model and loss curves."""
    labels = {"logreg": "Logistic Regression", "mlp": "MLP", "cnn1d": "CNN 1D"}
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
    for arch, (_, p_te) in probs.items():
        fpr, tpr, _ = roc_curve(y_te, p_te)
        ax[0].plot(fpr, tpr, label=f"{labels[arch]} (AUC={report['models'][arch]['test']['roc_auc']:.3f})")
    ax[0].plot([0, 1], [0, 1], "k--", lw=0.8)
    ax[0].set(title="ROC trên tập test", xlabel="FPR", ylabel="TPR")
    ax[0].legend(fontsize=8)
    best = report["selected_deep_model"]
    c = report["models"][best]["test"]["confusion"]
    cm = np.array([[c["tn"], c["fp"]], [c["fn"], c["tp"]]])
    ax[1].imshow(cm, cmap="Greens")
    for (i, j), v in np.ndenumerate(cm):
        ax[1].text(j, i, f"{v:,}", ha="center", va="center", fontsize=11)
    ax[1].set(title=f"Ma trận nhầm lẫn {labels[best]} (test)", xticks=[0, 1], yticks=[0, 1],
              xticklabels=["Dự đoán âm", "Dự đoán dương"], yticklabels=["Thực âm", "Thực dương"])
    for arch, h in report["histories"].items():
        ax[2].plot(h["train_loss"], label=f"{labels[arch]} train")
        ax[2].plot(h["val_loss"], "--", label=f"{labels[arch]} val")
    ax[2].set(title="Hàm mất mát theo epoch", xlabel="Epoch", ylabel="BCE (có trọng số)")
    ax[2].legend(fontsize=8)
    fig.suptitle(f"Bộ dữ liệu {name.upper()}")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"classifier_{name}.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    for ds, conf in CONFIGS.items():
        rep = run_dataset(ds, conf)
        for m, r in rep["models"].items():
            print(ds, m, "test", {k: r["test"][k] for k in ("accuracy", "recall", "f1", "roc_auc")})
