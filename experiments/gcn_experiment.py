"""Chương 9: GCN 2 lớp (PyTorch thuần) - Zachary Karate Club (bán giám sát, 4 nhãn) và KG tiểu đường."""
import json
from collections import Counter
import numpy as np
import networkx as nx
import torch, torch.nn as nn, torch.nn.functional as F
from sklearn.decomposition import PCA
from exp_common import plt, save_fig, save_json, Timer, DIA_AGENT


def normalized_adj(G, nodes):
    """Â = D^-1/2 (A + I) D^-1/2 (công thức 9.2)."""
    A = torch.tensor(nx.to_numpy_array(G, nodelist=nodes), dtype=torch.float32) + torch.eye(len(nodes))
    d = A.sum(1).pow(-0.5)
    return d[:, None] * A * d[None, :]


class GCN(nn.Module):
    """Z = Â ReLU(Â X W0) W1  (logit); dropout giữa hai tầng."""
    def __init__(self, d_in, d_h, n_cls, p=0.5):
        super().__init__()
        self.W0, self.W1, self.p = nn.Linear(d_in, d_h, bias=False), nn.Linear(d_h, n_cls, bias=False), p

    def forward(self, A, X, emb=False):
        H = F.relu(A @ self.W0(X))
        out = A @ self.W1(F.dropout(H, self.p, self.training))
        return (out, H) if emb else out


class MLP(nn.Module):
    def __init__(self, d_in, d_h, n_cls, p=0.5):
        super().__init__()
        self.l0, self.l1, self.p = nn.Linear(d_in, d_h), nn.Linear(d_h, n_cls), p

    def forward(self, A, X, emb=False):
        H = F.relu(self.l0(X)); out = self.l1(F.dropout(H, self.p, self.training))
        return (out, H) if emb else out


def train_eval(model, A, X, y, tr, te, epochs=200, lr=0.01, wd=5e-4, seed=0):
    """Huấn luyện chỉ với cross-entropy trên nút có nhãn `tr` (transductive); trả về acc trên `te`."""
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    for _ in range(epochs):
        model.train(); opt.zero_grad()
        F.cross_entropy(model(A, X)[tr], y[tr]).backward(); opt.step()
    model.eval()
    with torch.no_grad():
        out, H = model(A, X, emb=True)
    pred = out.argmax(1)
    return float((pred[te] == y[te]).float().mean()), pred, H


def karate():
    G = nx.karate_club_graph(); nodes = list(G.nodes())
    y = torch.tensor([0 if G.nodes[n]["club"] == "Mr. Hi" else 1 for n in nodes])
    A = normalized_adj(G, nodes); X = torch.eye(len(nodes))
    deg = torch.tensor([G.degree(n) for n in nodes], dtype=torch.float32)
    Xdeg = (deg / deg.max())[:, None]
    # tập nhãn cố định: 2 nút bậc cao nhất của mỗi lớp (không chọn theo kết quả)
    lab = [n for c in (0, 1) for n in sorted([n for n in nodes if y[n] == c], key=lambda n: -G.degree(n))[:2]]
    te = torch.tensor([n for n in nodes if n not in lab]); tr = torch.tensor(lab)
    res = {"labeled_nodes": lab, "n_nodes": len(nodes), "n_edges": G.number_of_edges(),
           "class_counts": dict(Counter(y.tolist())), "n_test": len(te)}
    acc_g, pred_g, H = train_eval(GCN(34, 16, 2), A, X, y, tr, te)
    acc_m, pred_m, _ = train_eval(MLP(34, 16, 2), A, X, y, tr, te)
    acc_md, _, _ = train_eval(MLP(1, 16, 2), A, Xdeg, y, tr, te)
    res["fixed_labels"] = {"GCN": acc_g, "MLP one-hot (không đồ thị)": acc_m, "MLP đặc trưng bậc": acc_md}
    # lặp 30 lần với tập nhãn ngẫu nhiên (2 nút mỗi lớp) và seed khởi tạo khác nhau
    rng = np.random.default_rng(42); accs = {"GCN": [], "MLP one-hot": [], "MLP bậc": []}
    for s in range(30):
        lab_s = [int(n) for c in (0, 1) for n in rng.choice([n for n in nodes if y[n] == c], 2, replace=False)]
        trs = torch.tensor(lab_s); tes = torch.tensor([n for n in nodes if n not in lab_s])
        accs["GCN"].append(train_eval(GCN(34, 16, 2), A, X, y, trs, tes, seed=s)[0])
        accs["MLP one-hot"].append(train_eval(MLP(34, 16, 2), A, X, y, trs, tes, seed=s)[0])
        accs["MLP bậc"].append(train_eval(MLP(1, 16, 2), A, Xdeg, y, trs, tes, seed=s)[0])
    res["random_labels_30runs"] = {k: {"mean": float(np.mean(v)), "std": float(np.std(v)), "min": float(np.min(v))}
                                   for k, v in accs.items()}
    # hình: embedding 2D (PCA của lớp ẩn) và đồ thị tô màu theo dự đoán
    Z = PCA(2).fit_transform(H.numpy()); col = np.array(["tab:blue", "tab:red"])
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.8))
    axs[0].scatter(Z[:, 0], Z[:, 1], c=col[y.numpy()], s=60, edgecolor="k")
    axs[0].scatter(Z[lab, 0], Z[lab, 1], s=220, facecolors="none", edgecolors="gold", linewidths=2.5, label="Nút có nhãn")
    for n in nodes: axs[0].annotate(str(n), Z[n], fontsize=7, xytext=(3, 3), textcoords="offset points")
    axs[0].set_title("Embedding lớp ẩn GCN (PCA 2D); màu = nhóm thực"); axs[0].legend(); axs[0].set_xlabel("PC1"); axs[0].set_ylabel("PC2")
    pos = nx.spring_layout(G, seed=7); ok = (pred_g == y).numpy()
    nx.draw_networkx_edges(G, pos, ax=axs[1], alpha=0.4)
    nx.draw_networkx_nodes(G, pos, ax=axs[1], node_color=col[pred_g.numpy()], edgecolors=["k" if o else "lime" for o in ok], linewidths=[1 if o else 3 for o in ok], node_size=260)
    nx.draw_networkx_nodes(G, pos, nodelist=lab, ax=axs[1], node_color="none", edgecolors="gold", linewidths=3, node_size=420)
    nx.draw_networkx_labels(G, pos, ax=axs[1], font_size=7, font_color="white")
    axs[1].set_title(f"Dự đoán GCN (độ chính xác {acc_g:.3f}); viền xanh lá = dự đoán sai; viền vàng = nút có nhãn"); axs[1].set_axis_off()
    axs[1].title.set_fontsize(8); axs[1].grid(False)
    save_fig(fig, "c9_karate_gcn.png")
    return res


def kg_experiment():
    kg = json.loads((DIA_AGENT / "knowledge" / "kg_triples.json").read_text(encoding="utf-8"))
    names = [e["name"] for e in kg["entities"]]; types = {e["name"]: e["type"] for e in kg["entities"]}
    idx = {n: i for i, n in enumerate(names)}
    G = nx.Graph(); G.add_nodes_from(names); rels = sorted({r[1] for r in kg["relations"]}); dropped = 0
    Rin = np.zeros((len(names), len(rels))); Rout = np.zeros((len(names), len(rels)))
    for h, r, t, _ in kg["relations"]:
        if h in idx and t in idx:
            G.add_edge(h, t); Rout[idx[h], rels.index(r)] += 1; Rin[idx[t], rels.index(r)] += 1
        else:
            dropped += 1
    classes = sorted(set(types.values())); y = torch.tensor([classes.index(types[n]) for n in names])
    A = normalized_adj(G, names); n = len(names)
    feats = {"one-hot (định danh)": torch.eye(n), "ngẫu nhiên N(0,1), 16 chiều": torch.randn(n, 16, generator=torch.Generator().manual_seed(0)),
             "số cạnh theo loại quan hệ (vào/ra)": torch.tensor(np.hstack([Rin, Rout]), dtype=torch.float32)}
    res = {"n_nodes": n, "n_edges": G.number_of_edges(), "n_relations_total": len(kg["relations"]), "dropped": dropped,
           "n_isolated": int(sum(1 for x in G if G.degree(x) == 0)), "relation_types": len(rels),
           "type_counts": dict(Counter(types.values())), "n_classes": len(classes), "feature_sets": {}}
    for fname, X in feats.items():
        accs = {"GCN": [], "MLP": []}
        for s in range(30):
            rng = np.random.default_rng(s); perm = rng.permutation(n); k = n // 2        # 50% nút huấn luyện
            tr, te = torch.tensor(perm[:k]), torch.tensor(perm[k:])
            accs["GCN"].append(train_eval(GCN(X.shape[1], 16, len(classes)), A, X, y, tr, te, epochs=200, seed=s)[0])
            accs["MLP"].append(train_eval(MLP(X.shape[1], 16, len(classes)), A, X, y, tr, te, epochs=200, seed=s)[0])
        res["feature_sets"][fname] = {m: {"mean": float(np.mean(v)), "std": float(np.std(v))} for m, v in accs.items()}
    maj = []
    for s in range(30):
        perm = np.random.default_rng(s).permutation(n); k = n // 2
        c = Counter(y[perm[:k]].tolist()).most_common(1)[0][0]; maj.append(float((y[perm[k:]] == c).float().mean()))
    res["majority_baseline"] = {"mean": float(np.mean(maj)), "std": float(np.std(maj))}
    return res


if __name__ == "__main__":
    t = Timer()
    r = {"karate": karate()}; print(r["karate"], t.lap(), flush=True)
    r["kg"] = kg_experiment(); print(r["kg"], t.lap())
    r["seconds"] = t.lap(); save_json(r, "c9_gcn.json")
