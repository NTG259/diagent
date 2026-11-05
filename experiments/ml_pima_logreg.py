"""Bài toán 1 (Chương 2): Logistic Regression trên Pima - NumPy vs sklearn vs PyTorch."""
import numpy as np
import torch, torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_curve, confusion_matrix
from exp_common import plt, save_fig
from ml.data_loader import load_pima
from ml.common import classification_metrics


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))


class LogisticRegressionNumpy:
    """Hồi quy logistic tự cài đặt: full-batch gradient descent + L2 (không phạt bias)."""
    def __init__(self, lr=0.1, epochs=2000, l2=0.01):
        self.lr, self.epochs, self.l2 = lr, epochs, l2

    @staticmethod
    def _bce(y, p, eps=1e-12):
        return -np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps))

    def fit(self, X, y, Xv=None, yv=None):
        n, d = X.shape
        self.w, self.b = np.zeros(d), 0.0
        self.history, self.val_history = [], []
        for _ in range(self.epochs):
            p = sigmoid(X @ self.w + self.b)
            self.history.append(self._bce(y, p) + 0.5 * self.l2 * self.w @ self.w)
            if Xv is not None:
                self.val_history.append(self._bce(yv, sigmoid(Xv @ self.w + self.b)))
            err = p - y                              # dL/dz = p - y
            self.w -= self.lr * (X.T @ err / n + self.l2 * self.w)
            self.b -= self.lr * err.mean()
        return self

    def predict_proba(self, X):
        return sigmoid(X @ self.w + self.b)


def train_torch_logreg(Xtr, ytr, epochs=2000, lr=0.1, l2=0.01):
    """PyTorch: nn.Linear + BCEWithLogitsLoss, SGD full-batch (weight_decay = L2)."""
    torch.manual_seed(42)
    model = nn.Linear(Xtr.shape[1], 1)
    opt = torch.optim.SGD(model.parameters(), lr=lr, weight_decay=l2)
    lossf = nn.BCEWithLogitsLoss()
    X, y = torch.tensor(Xtr, dtype=torch.float32), torch.tensor(ytr, dtype=torch.float32)
    for _ in range(epochs):
        opt.zero_grad()
        loss = lossf(model(X).squeeze(1), y)
        loss.backward()
        opt.step()
    return model


def run_pima():
    X, y = load_pima()
    stats = {"n": int(len(y)), "positive_rate": round(float(y.mean()), 4),
             "missing": {c: int(v) for c, v in X.isna().sum().items() if v > 0}}
    Xtr, Xtmp, ytr, ytmp = train_test_split(X, y, test_size=0.30, stratify=y, random_state=42)
    Xva, Xte, yva, yte = train_test_split(Xtmp, ytmp, test_size=0.50, stratify=ytmp, random_state=42)
    stats["split"] = {"train": len(ytr), "val": len(yva), "test": len(yte)}
    imp = SimpleImputer(strategy="median").fit(Xtr)      # fit CHỈ trên train -> tránh rò rỉ
    sc = StandardScaler().fit(imp.transform(Xtr))
    prep = lambda A: sc.transform(imp.transform(A))
    Xtr_, Xva_, Xte_ = prep(Xtr), prep(Xva), prep(Xte)
    ytr_, yva_, yte_ = ytr.values, yva.values, yte.values

    npm = LogisticRegressionNumpy().fit(Xtr_, ytr_, Xva_, yva_)
    sk = LogisticRegression(C=1.0 / (0.01 * len(ytr_)), max_iter=5000).fit(Xtr_, ytr_)  # C = 1/(n*lambda)
    tm = train_torch_logreg(Xtr_, ytr_)
    N = "NumPy (tự cài)"
    probs = {
        N: npm.predict_proba(Xte_),
        "scikit-learn": sk.predict_proba(Xte_)[:, 1],
        "PyTorch": torch.sigmoid(tm(torch.tensor(Xte_, dtype=torch.float32))).squeeze(1).detach().numpy(),
    }
    results = {k: classification_metrics(yte_, p, 0.5) for k, p in probs.items()}
    results["max_abs_diff_numpy_vs_torch_prob"] = float(np.max(np.abs(probs[N] - probs["PyTorch"])))
    results["max_abs_diff_numpy_vs_sklearn_prob"] = float(np.max(np.abs(probs[N] - probs["scikit-learn"])))
    results["weights_numpy"] = {k: float(v) for k, v in zip(X.columns, np.round(npm.w, 3))}
    results["final_train_loss"] = float(npm.history[-1])
    results["final_val_loss"] = float(npm.val_history[-1])

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(npm.history, label="Huấn luyện"); ax.plot(npm.val_history, label="Kiểm định")
    ax.set_xlabel("Số vòng lặp (epoch)"); ax.set_ylabel("Cross-entropy (+ L2 với đường huấn luyện)"); ax.legend()
    ax.set_title("Đường hội tụ của hồi quy logistic NumPy (Pima)")
    save_fig(fig, "c2_pima_logreg_loss.png")
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for k, p in probs.items():
        fpr, tpr, _ = roc_curve(yte_, p)
        ax.plot(fpr, tpr, label=f"{k} (AUC={results[k]['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8); ax.set_xlabel("Tỷ lệ dương tính giả (FPR)")
    ax.set_ylabel("Tỷ lệ dương tính thật (TPR)"); ax.set_title("Đường ROC trên tập kiểm tra Pima"); ax.legend()
    save_fig(fig, "c2_pima_logreg_roc.png")
    cm = confusion_matrix(yte_, (probs[N] >= 0.5).astype(int))
    fig, ax = plt.subplots(figsize=(4.5, 4)); ax.grid(False)
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=14,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["Không ĐTĐ", "ĐTĐ"]); ax.set_yticklabels(["Không ĐTĐ", "ĐTĐ"])
    ax.set_xlabel("Dự đoán"); ax.set_ylabel("Thực tế"); ax.set_title("Ma trận nhầm lẫn (NumPy, ngưỡng 0,5)")
    save_fig(fig, "c2_pima_logreg_confusion.png")
    return {"stats": stats, "results": results}
