"""Bài toán 3 (Chương 2): MLP trên CDC (mẫu 60k) - NumPy tự cài vs PyTorch vs sklearn;
và so sánh mô hình cây/tổ hợp/logistic với ngưỡng chọn trên validation."""
import numpy as np
import torch, torch.nn as nn
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import precision_recall_curve
from exp_common import plt, save_fig, Timer
from ml.data_loader import load_cdc
from ml.common import classification_metrics, best_f1_threshold

SEED = 42


def load_cdc_split(n=60000):
    """Mẫu phân tầng n dòng, chia 70/15/15 phân tầng, chuẩn hóa fit trên train."""
    X, y = load_cdc()
    X, _, y, _ = train_test_split(X.values, y.values, train_size=n, stratify=y.values, random_state=SEED)
    Xtr, Xt, ytr, yt = train_test_split(X, y, test_size=0.3, stratify=y, random_state=SEED)
    Xva, Xte, yva, yte = train_test_split(Xt, yt, test_size=0.5, stratify=yt, random_state=SEED)
    sc = StandardScaler().fit(Xtr)
    return sc.transform(Xtr), sc.transform(Xva), sc.transform(Xte), ytr, yva, yte


class MLPNumpy:
    """MLP 1 lớp ẩn (ReLU) + đầu ra sigmoid; backprop thủ công; mini-batch Adam; trọng số lớp dương."""
    def __init__(self, d, h=64, lr=1e-3, epochs=30, batch=256, pos_weight=1.0, l2=1e-5, seed=SEED):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, np.sqrt(2.0 / d), (d, h)); self.b1 = np.zeros(h)       # He init
        self.W2 = rng.normal(0, np.sqrt(1.0 / h), (h, 1)); self.b2 = np.zeros(1)
        self.lr, self.epochs, self.batch, self.pw, self.l2, self.rng = lr, epochs, batch, pos_weight, l2, rng
        self.p = [self.W1, self.b1, self.W2, self.b2]
        self.m = [np.zeros_like(a) for a in self.p]; self.v = [np.zeros_like(a) for a in self.p]; self.t = 0

    def forward(self, X):
        self.Z1 = X @ self.W1 + self.b1
        self.A1 = np.maximum(self.Z1, 0)
        z2 = (self.A1 @ self.W2 + self.b2).ravel()
        return 1.0 / (1.0 + np.exp(-np.clip(z2, -50, 50)))

    def loss(self, y, p, eps=1e-12):
        w = np.where(y == 1, self.pw, 1.0)
        return float(np.mean(-w * (y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps))))

    def backward(self, X, y, p):
        n = len(y)
        w = np.where(y == 1, self.pw, 1.0)
        dz2 = (w * (p - y) / n)[:, None]               # dL/dz2 (sigmoid + BCE có trọng số)
        gW2 = self.A1.T @ dz2 + self.l2 * self.W2; gb2 = dz2.sum(0)
        dA1 = dz2 @ self.W2.T
        dZ1 = dA1 * (self.Z1 > 0)                      # đạo hàm ReLU
        gW1 = X.T @ dZ1 + self.l2 * self.W1; gb1 = dZ1.sum(0)
        return [gW1, gb1, gW2, gb2]

    def adam(self, grads, b1=0.9, b2=0.999, eps=1e-8):
        self.t += 1
        for i, g in enumerate(grads):
            self.m[i] = b1 * self.m[i] + (1 - b1) * g
            self.v[i] = b2 * self.v[i] + (1 - b2) * g * g
            mh, vh = self.m[i] / (1 - b1 ** self.t), self.v[i] / (1 - b2 ** self.t)
            self.p[i] -= self.lr * mh / (np.sqrt(vh) + eps)     # cập nhật tại chỗ

    def fit(self, X, y, Xv, yv):
        self.hist, self.vhist = [], []
        for _ in range(self.epochs):
            idx = self.rng.permutation(len(y)); tot = 0.0
            for s in range(0, len(y), self.batch):
                b = idx[s:s + self.batch]
                p = self.forward(X[b]); tot += self.loss(y[b], p) * len(b)
                self.adam(self.backward(X[b], y[b], p))
            self.hist.append(tot / len(y)); self.vhist.append(self.loss(yv, self.forward(Xv)))
        return self


def train_torch_mlp(Xtr, ytr, Xva, yva, h=64, epochs=30, batch=256, pos_weight=1.0):
    torch.manual_seed(SEED)
    net = nn.Sequential(nn.Linear(Xtr.shape[1], h), nn.ReLU(), nn.Linear(h, 1))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-5)
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight))
    X, y = torch.tensor(Xtr, dtype=torch.float32), torch.tensor(ytr, dtype=torch.float32)
    Xv, yv_ = torch.tensor(Xva, dtype=torch.float32), torch.tensor(yva, dtype=torch.float32)
    hist, vhist = [], []
    for _ in range(epochs):
        perm = torch.randperm(len(y)); tot = 0.0
        for s in range(0, len(y), batch):
            b = perm[s:s + batch]
            opt.zero_grad(); l = lossf(net(X[b]).squeeze(1), y[b]); l.backward(); opt.step()
            tot += l.item() * len(b)
        hist.append(tot / len(y))
        with torch.no_grad():
            vhist.append(lossf(net(Xv).squeeze(1), yv_).item())
    predict = lambda A: torch.sigmoid(net(torch.tensor(A, dtype=torch.float32))).squeeze(1).detach().numpy()
    return predict, hist, vhist


def eval_model(name, pva, pte, yva, yte, out):
    thr = best_f1_threshold(yva, pva)                     # ngưỡng chọn trên validation
    out[name] = {"thr_0.5": classification_metrics(yte, pte, 0.5),
                 "thr_val": classification_metrics(yte, pte, thr)}


def run_cdc():
    t = Timer()
    Xtr, Xva, Xte, ytr, yva, yte = load_cdc_split()
    info = {"n_total": 60000, "split": [len(ytr), len(yva), len(yte)], "pos_rate_train": round(float(ytr.mean()), 4)}
    pw = float((1 - ytr.mean()) / ytr.mean())
    info["pos_weight"] = round(pw, 3)
    out, curves = {}, {}
    d = Xtr.shape[1]
    for name, w in [("MLP NumPy (không trọng số)", 1.0), ("MLP NumPy (pos_weight)", pw)]:
        m = MLPNumpy(d, pos_weight=w).fit(Xtr, ytr.astype(float), Xva, yva.astype(float))
        eval_model(name, m.forward(Xva), m.forward(Xte), yva, yte, out); curves[name] = (m.hist, m.vhist)
        print(name, out[name]["thr_val"]["roc_auc"], t.lap(), flush=True)
    pred, h, vh = train_torch_mlp(Xtr, ytr, Xva, yva, pos_weight=pw)
    eval_model("MLP PyTorch (pos_weight)", pred(Xva), pred(Xte), yva, yte, out); curves["MLP PyTorch (pos_weight)"] = (h, vh)
    sk = MLPClassifier((64,), max_iter=30, batch_size=256, random_state=SEED, alpha=1e-5).fit(Xtr, ytr)
    eval_model("MLP sklearn", sk.predict_proba(Xva)[:, 1], sk.predict_proba(Xte)[:, 1], yva, yte, out)
    print("mlp done", t.lap(), flush=True)

    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    for ax, (nm, (h, vh)) in zip(axs, [(k, v) for k, v in curves.items() if "pos_weight" in k][:2]):
        ax.plot(h, label="Huấn luyện"); ax.plot(vh, label="Kiểm định"); ax.set_title(nm)
        ax.set_xlabel("Epoch"); ax.set_ylabel("Hàm mất mát (BCE có trọng số)"); ax.legend()
    save_fig(fig, "c2_cdc_mlp_loss.png")

    # --- So sánh mô hình cây / tổ hợp / logistic ---
    models = {"Hồi quy logistic": LogisticRegression(max_iter=2000),
              "Cây quyết định (độ sâu 6)": DecisionTreeClassifier(max_depth=6, min_samples_leaf=20, random_state=SEED),
              "Random Forest (200 cây)": RandomForestClassifier(200, min_samples_leaf=5, n_jobs=2, random_state=SEED),
              "HistGradientBoosting": HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, random_state=SEED)}
    cmp_, pr_curves = {}, {}
    for nm, m in models.items():
        m.fit(Xtr, ytr)
        pva, pte = m.predict_proba(Xva)[:, 1], m.predict_proba(Xte)[:, 1]
        eval_model(nm, pva, pte, yva, yte, cmp_)
        pr_curves[nm] = (yte, pte)
        print(nm, cmp_[nm]["thr_val"]["roc_auc"], t.lap(), flush=True)
    for nm, v in out.items():
        cmp_[nm] = v
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    for nm in ["Hồi quy logistic", "HistGradientBoosting"]:
        yt_, pt_ = pr_curves[nm]
        ths = np.linspace(0.05, 0.95, 91)
        P = [classification_metrics(yt_, pt_, th)["precision"] for th in ths]
        R = [classification_metrics(yt_, pt_, th)["recall"] for th in ths]
        axs[0].plot(ths, P, label=f"Precision - {nm}"); axs[0].plot(ths, R, "--", label=f"Recall - {nm}")
        pr, rc, _ = precision_recall_curve(yt_, pt_); axs[1].plot(rc, pr, label=nm)
    axs[0].set_xlabel("Ngưỡng quyết định"); axs[0].set_ylabel("Giá trị"); axs[0].legend(fontsize=7)
    axs[0].set_title("Precision và recall theo ngưỡng (tập kiểm tra CDC)")
    axs[1].set_xlabel("Recall"); axs[1].set_ylabel("Precision"); axs[1].legend(); axs[1].set_title("Đường Precision-Recall")
    save_fig(fig, "c2_cdc_threshold_pr.png")
    return {"info": info, "results": cmp_, "seconds": t.lap()}
