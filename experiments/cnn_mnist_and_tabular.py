"""Chương 3 (b), (c): CNN PyTorch trên MNIST; CNN 1D vs MLP trên Pima/CDC dạng vector."""
import numpy as np
import torch, torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from sklearn.metrics import confusion_matrix
from exp_common import plt, save_fig, DATA_DIR, Timer
from ml.common import classification_metrics, best_f1_threshold

MNIST_DIR = DATA_DIR / "mnist"


class MnistCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, 3, padding=1)     # 28x28 -> 28x28
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)    # 14x14 -> 14x14
        self.pool = nn.MaxPool2d(2)
        self.fc1, self.fc2 = nn.Linear(32 * 7 * 7, 128), nn.Linear(128, 10)

    def forward(self, x, return_fmaps=False):
        f1 = torch.relu(self.conv1(x))
        h = self.pool(f1)
        h = self.pool(torch.relu(self.conv2(h)))
        out = self.fc2(torch.relu(self.fc1(h.flatten(1))))
        return (out, f1) if return_fmaps else out


def load_mnist():
    tf = transforms.ToTensor()
    tr = datasets.MNIST(MNIST_DIR, train=True, download=True, transform=tf)
    te = datasets.MNIST(MNIST_DIR, train=False, download=True, transform=tf)
    return tr, te


def run_mnist(epochs=3):
    torch.manual_seed(42)
    tr, te = load_mnist()
    # 5.000 ảnh cuối của tập train làm validation
    trs, vas = torch.utils.data.random_split(tr, [55000, 5000], generator=torch.Generator().manual_seed(42))
    tl, vl, tel = (DataLoader(trs, 128, shuffle=True), DataLoader(vas, 1000), DataLoader(te, 1000))
    net = MnistCNN(); opt = torch.optim.Adam(net.parameters(), 1e-3); lf = nn.CrossEntropyLoss()
    hist = {"train_loss": [], "val_loss": [], "val_acc": [], "train_acc": []}
    timer = Timer()

    def evaluate(loader):
        net.eval(); L = C = N = 0
        with torch.no_grad():
            for x, y in loader:
                o = net(x); L += lf(o, y).item() * len(y); C += (o.argmax(1) == y).sum().item(); N += len(y)
        return L / N, C / N
    for ep in range(epochs):
        net.train(); L = C = N = 0
        for x, y in tl:
            opt.zero_grad(); o = net(x); l = lf(o, y); l.backward(); opt.step()
            L += l.item() * len(y); C += (o.argmax(1) == y).sum().item(); N += len(y)
        vloss, vacc = evaluate(vl)
        hist["train_loss"].append(L / N); hist["train_acc"].append(C / N)
        hist["val_loss"].append(vloss); hist["val_acc"].append(vacc)
        print("mnist epoch", ep + 1, hist["train_loss"][-1], vacc, timer.lap(), flush=True)
    _, test_acc = evaluate(tel)
    # ma trận nhầm lẫn
    net.eval(); P, Y = [], []
    with torch.no_grad():
        for x, y in tel:
            P.append(net(x).argmax(1)); Y.append(y)
    P, Y = torch.cat(P).numpy(), torch.cat(Y).numpy()
    cm = confusion_matrix(Y, P)
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    ep_ = np.arange(1, epochs + 1)
    axs[0].plot(ep_, hist["train_loss"], "o-", label="Huấn luyện"); axs[0].plot(ep_, hist["val_loss"], "s-", label="Kiểm định")
    axs[0].set_xlabel("Epoch"); axs[0].set_ylabel("Cross-entropy"); axs[0].legend(); axs[0].set_title("Hàm mất mát")
    axs[1].plot(ep_, hist["train_acc"], "o-", label="Huấn luyện"); axs[1].plot(ep_, hist["val_acc"], "s-", label="Kiểm định")
    axs[1].set_xlabel("Epoch"); axs[1].set_ylabel("Độ chính xác"); axs[1].legend(); axs[1].set_title("Độ chính xác")
    save_fig(fig, "c3_mnist_loss_acc.png")
    fig, ax = plt.subplots(figsize=(6, 5.5)); ax.grid(False)
    ax.imshow(cm, cmap="Blues", norm=matplotlib_lognorm(cm))
    for i in range(10):
        for j in range(10):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7, color="black" if cm[i, j] < 400 else "white")
    ax.set_xticks(range(10)); ax.set_yticks(range(10)); ax.set_xlabel("Dự đoán"); ax.set_ylabel("Thực tế")
    ax.set_title(f"Ma trận nhầm lẫn MNIST (độ chính xác kiểm tra {test_acc:.4f})")
    save_fig(fig, "c3_mnist_confusion.png")
    # feature maps conv1 cho 1 ảnh
    x0, y0 = te[0]
    with torch.no_grad():
        _, f1 = net(x0[None], return_fmaps=True)
    fig, axs = plt.subplots(3, 6, figsize=(10, 5))
    for a in axs.ravel(): a.axis("off")
    axs[0, 0].imshow(x0[0], cmap="gray"); axs[0, 0].set_title(f"Ảnh gốc (nhãn {y0})", fontsize=8)
    for c in range(16):
        a = axs.ravel()[c + 1]; a.imshow(f1[0, c], cmap="viridis"); a.set_title(f"Kênh {c + 1}", fontsize=8)
    save_fig(fig, "c3_mnist_feature_maps.png")
    n_params = {n: sum(p.numel() for p in m.parameters()) for n, m in
                [("conv1", net.conv1), ("conv2", net.conv2), ("fc1", net.fc1), ("fc2", net.fc2)]}
    return {"test_accuracy": test_acc, "val_acc_last": hist["val_acc"][-1], "hist": hist, "epochs": epochs,
            "params": n_params, "params_total": sum(n_params.values()), "seconds": timer.lap(),
            "n_train": 55000, "n_val": 5000, "n_test": len(te),
            "misclassified": int((P != Y).sum())}


def matplotlib_lognorm(cm):
    from matplotlib.colors import SymLogNorm
    return SymLogNorm(linthresh=10, vmin=0, vmax=cm.max())


# ---------- CNN 1D và MLP trên dữ liệu bảng ----------
class Cnn1D(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.conv1, self.conv2 = nn.Conv1d(1, 16, 3, padding=1), nn.Conv1d(16, 32, 3, padding=1)
        self.fc = nn.Linear(32 * d, 1)
    def forward(self, x):
        h = torch.relu(self.conv2(torch.relu(self.conv1(x.unsqueeze(1)))))
        return self.fc(h.flatten(1)).squeeze(1)


class MlpTab(nn.Module):
    def __init__(self, d, h=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 1))
    def forward(self, x):
        return self.net(x).squeeze(1)


def fit_eval_tab(make, split, seed, epochs, batch, pw):
    Xtr, Xva, Xte, ytr, yva, yte = split
    torch.manual_seed(seed)
    m = make(Xtr.shape[1]); opt = torch.optim.Adam(m.parameters(), 1e-3, weight_decay=1e-5)
    lf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pw))
    X, y = torch.tensor(Xtr, dtype=torch.float32), torch.tensor(ytr, dtype=torch.float32)
    for _ in range(epochs):
        perm = torch.randperm(len(y)); m.train()
        for s in range(0, len(y), batch):
            b = perm[s:s + batch]; opt.zero_grad(); lf(m(X[b]), y[b]).backward(); opt.step()
    m.eval()
    P = lambda A: torch.sigmoid(m(torch.tensor(A, dtype=torch.float32))).detach().numpy()
    thr = best_f1_threshold(yva, P(Xva))
    r = classification_metrics(yte, P(Xte), thr)
    return {"roc_auc": r["roc_auc"], "f1": r["f1"], "recall": r["recall"], "precision": r["precision"],
            "params": sum(p.numel() for p in m.parameters())}
