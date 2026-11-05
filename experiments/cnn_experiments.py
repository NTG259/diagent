"""Chạy toàn bộ thực nghiệm Chương 3 (CNN). Dùng: python cnn_experiments.py [numpy|mnist|tab]"""
import sys
import numpy as np
import torch
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from exp_common import plt, save_fig, save_json, Timer, DATA_DIR
from cnn_numpy_ops import (conv2d_numpy, maxpool2d_numpy, conv1d_numpy, verify_against_torch, out_size)


def run_numpy_part():
    from cnn_mnist_and_tabular import load_mnist
    ver = verify_against_torch()
    _, te = load_mnist()
    img = te[0][0][0].numpy()
    sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], float)
    sobel_y = sobel_x.T
    gx, gy = conv2d_numpy(img, sobel_x, 1, 1), conv2d_numpy(img, sobel_y, 1, 1)
    mag = np.sqrt(gx ** 2 + gy ** 2)
    pooled = maxpool2d_numpy(mag)
    fig, axs = plt.subplots(1, 5, figsize=(13, 3))
    for a, im, t in zip(axs, [img, gx, gy, mag, pooled],
                        ["Ảnh gốc 28x28", "Sobel dọc (Gx)", "Sobel ngang (Gy)", "Độ lớn cạnh", "Max pooling 2x2 (14x14)"]):
        a.imshow(im, cmap="gray"); a.set_title(t, fontsize=9); a.axis("off")
    save_fig(fig, "c3_numpy_conv_edge.png")
    ver["edge_demo"] = {"gx_shape": list(gx.shape), "pooled_shape": list(pooled.shape)}
    # bảng kích thước đầu ra (công thức) - kiểm tra lại với torch
    rows = []
    for W, Fk, P, S in [(28, 3, 1, 1), (28, 5, 0, 1), (28, 3, 1, 2), (14, 3, 1, 1), (21, 3, 1, 1), (21, 3, 0, 1)]:
        t = torch.nn.Conv2d(1, 1, Fk, stride=S, padding=P)(torch.zeros(1, 1, W, W)).shape[-1]
        rows.append({"W": W, "F": Fk, "P": P, "S": S, "formula": out_size(W, Fk, P, S), "torch": int(t)})
    ver["size_table"] = rows
    return ver


def prep_tab(name):
    """Pima: 70/15/15 + median/scale; CDC: mẫu 60k như Chương 2."""
    if name == "cdc":
        from ml_cdc_mlp import load_cdc_split
        return load_cdc_split()
    from ml.data_loader import load_pima
    X, y = load_pima()
    Xtr, Xt, ytr, yt = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)
    Xva, Xte, yva, yte = train_test_split(Xt, yt, test_size=0.5, stratify=yt, random_state=42)
    imp = SimpleImputer(strategy="median").fit(Xtr); sc = StandardScaler().fit(imp.transform(Xtr))
    f = lambda A: sc.transform(imp.transform(A))
    return f(Xtr), f(Xva), f(Xte), ytr.values, yva.values, yte.values


def run_tab_part():
    from cnn_mnist_and_tabular import Cnn1D, MlpTab, fit_eval_tab
    from sklearn.linear_model import LogisticRegression
    out = {}
    # minh họa conv1d NumPy trên 1 bệnh nhân Pima đã chuẩn hóa
    sp = prep_tab("pima")
    rng = np.random.default_rng(0)
    k = rng.normal(size=(4, 1, 3))
    out["conv1d_numpy_demo_shape"] = list(conv1d_numpy(sp[0][:1], k, 1, 1).shape)
    for name, ep, bs in [("pima", 200, 32), ("cdc", 15, 256)]:
        split = prep_tab(name); ytr = split[3]
        pw = float((1 - ytr.mean()) / ytr.mean())
        out[name] = {}
        for mn, make in [("MLP", MlpTab), ("CNN 1D", Cnn1D)]:
            rs = [fit_eval_tab(make, split, s, ep, bs, pw) for s in (0, 1, 2)]
            out[name][mn] = {k_: {"mean": float(np.mean([r[k_] for r in rs])), "std": float(np.std([r[k_] for r in rs]))}
                             for k_ in ("roc_auc", "f1", "recall", "precision")}
            out[name][mn]["params"] = rs[0]["params"]
            print(name, mn, out[name][mn], flush=True)
        lr = LogisticRegression(max_iter=3000).fit(split[0], split[3])
        from ml.common import classification_metrics, best_f1_threshold
        thr = best_f1_threshold(split[4], lr.predict_proba(split[1])[:, 1])
        r = classification_metrics(split[5], lr.predict_proba(split[2])[:, 1], thr)
        out[name]["Logistic"] = {"roc_auc": r["roc_auc"], "f1": r["f1"]}
    return out


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    t = Timer()
    if which in ("all", "numpy"):
        r = run_numpy_part(); save_json(r, "c3_numpy.json"); print(r, t.lap())
    if which in ("all", "mnist"):
        from cnn_mnist_and_tabular import run_mnist
        r = run_mnist(); save_json(r, "c3_mnist.json"); print({k: v for k, v in r.items() if k != "hist"}, t.lap())
    if which in ("all", "tab"):
        r = run_tab_part(); save_json(r, "c3_tabular.json"); print(r, t.lap())
