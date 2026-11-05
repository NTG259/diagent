"""Chương 4: dự báo đường huyết (Kahn). Chia theo bệnh nhân 70/15/15, cửa sổ 8 -> lần đo kế tiếp."""
import numpy as np
import torch, torch.nn as nn
from exp_common import plt, save_fig, save_json, Timer
from ml.data_loader import load_kahn_glucose
from rnn_numpy_model import RNNNumpy

SEED, WIN = 42, 8


def make_windows(series, ids, mu, sd, with_time=False):
    """Cửa sổ trượt bước 1 trong từng bệnh nhân. Mục tiêu: glucose lần đo kế tiếp (đã chuẩn hóa)."""
    X, y, own = [], [], []
    for pid in ids:
        df = series[pid]; g = (df.glucose.values - mu) / sd
        t = df.time
        hr = (t.dt.hour + t.dt.minute / 60).values
        gap = np.log1p(np.r_[0, np.diff(t.values).astype("timedelta64[m]").astype(float)] / 60.0)
        feats = np.stack([g, np.sin(2 * np.pi * hr / 24), np.cos(2 * np.pi * hr / 24), gap], 1) if with_time else g[:, None]
        for i in range(len(g) - WIN):
            X.append(feats[i:i + WIN]); y.append(g[i + WIN]); own.append(pid)
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32), own


class TorchSeq(nn.Module):
    def __init__(self, kind, d_in=1, h=32):
        super().__init__()
        self.rnn = {"RNN": nn.RNN, "LSTM": nn.LSTM, "GRU": nn.GRU}[kind](d_in, h, batch_first=True)
        self.fc = nn.Linear(h, 1)
    def forward(self, x):
        o, _ = self.rnn(x)
        return self.fc(o[:, -1]).squeeze(1)


def train_torch(kind, Xtr, ytr, Xva, yva, seed, epochs=40, batch=64):
    torch.manual_seed(seed)
    m = TorchSeq(kind, Xtr.shape[2]); opt = torch.optim.Adam(m.parameters(), 3e-3); lf = nn.MSELoss()
    X, y, Xv, yv = map(torch.tensor, (Xtr, ytr, Xva, yva))
    hist, vhist, best, state = [], [], 1e9, None
    for _ in range(epochs):
        m.train(); perm = torch.randperm(len(y)); tot = 0.0
        for s in range(0, len(y), batch):
            b = perm[s:s + batch]; opt.zero_grad(); l = lf(m(X[b]), y[b]); l.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); tot += l.item() * len(b)
        m.eval()
        with torch.no_grad(): v = lf(m(Xv), yv).item()
        hist.append(tot / len(y)); vhist.append(v)
        if v < best: best, state = v, {k: t.clone() for k, t in m.state_dict().items()}
    m.load_state_dict(state); m.eval()
    return m, hist, vhist


def mae_rmse(y, p):
    return {"MAE": round(float(np.mean(np.abs(y - p))), 2), "RMSE": round(float(np.sqrt(np.mean((y - p) ** 2))), 2)}


def main():
    t = Timer()
    series = load_kahn_glucose()
    ids = sorted(series); rng = np.random.default_rng(SEED); rng.shuffle(ids)
    n = len(ids); ntr, nva = int(0.7 * n), int(0.15 * n)
    split = {"train": ids[:ntr], "val": ids[ntr:ntr + nva], "test": ids[ntr + nva:]}
    alls = np.concatenate([series[p].glucose.values for p in ids])
    mu, sd = np.concatenate([series[p].glucose.values for p in split["train"]]).mean(), None
    trg = np.concatenate([series[p].glucose.values for p in split["train"]]); mu, sd = trg.mean(), trg.std()
    info = {"n_patients": n, "split_patients": {k: len(v) for k, v in split.items()}, "n_readings": int(len(alls)),
            "glucose_mean": round(float(alls.mean()), 1), "glucose_std": round(float(alls.std()), 1),
            "glucose_median": float(np.median(alls)), "min": float(alls.min()), "max": float(alls.max()),
            "frac_below_70": round(float((alls < 70).mean()), 4), "frac_above_180": round(float((alls > 180).mean()), 4),
            "median_readings_per_patient": float(np.median([len(series[p]) for p in ids])),
            "train_mu": round(float(mu), 2), "train_sd": round(float(sd), 2)}
    D = {k: make_windows(series, v, mu, sd) for k, v in split.items()}
    DT = {k: make_windows(series, v, mu, sd, True) for k, v in split.items()}
    info["n_windows"] = {k: int(len(D[k][1])) for k in D}
    print(info, flush=True)
    (Xtr, ytr, _), (Xva, yva, _), (Xte, yte, own_te) = D["train"], D["val"], D["test"]
    yte_mg = yte * sd + mu
    res, curves = {}, {}
    # Baseline
    res["Persistence (lần đo cuối)"] = mae_rmse(yte_mg, Xte[:, -1, 0] * sd + mu)
    res["Trung bình cửa sổ"] = mae_rmse(yte_mg, Xte[:, :, 0].mean(1) * sd + mu)
    res["Trung bình toàn cục (train)"] = mae_rmse(yte_mg, np.full(len(yte), mu))
    # RNN NumPy
    rn = RNNNumpy(1, 16)
    h, vh = rn.fit(Xtr.astype(float), ytr.astype(float), Xva.astype(float), yva.astype(float))
    pred_np = rn.forward(Xte.astype(float)) * sd + mu
    res["RNN NumPy (BPTT, h=16)"] = mae_rmse(yte_mg, pred_np); curves["RNN NumPy"] = (h, vh)
    rn.forward(Xte[:512].astype(float)); _, gnorm = rn.backward(Xte[:512].astype(float), yte[:512].astype(float), rn.forward(Xte[:512].astype(float)))
    info["bptt_grad_norm_by_step"] = [float(x) for x in gnorm]          # bước 1 = xa nhất
    print("numpy rnn", res["RNN NumPy (BPTT, h=16)"], t.lap(), flush=True)
    # PyTorch, 3 seed
    models = {}
    for kind in ("RNN", "LSTM", "GRU"):
        rr, ms = [], []
        for s in (0, 1, 2):
            m, h, vh = train_torch(kind, Xtr, ytr, Xva, yva, s)
            with torch.no_grad(): p = m(torch.tensor(Xte)).numpy() * sd + mu
            rr.append(mae_rmse(yte_mg, p)); ms.append((m, p))
            if s == 0: curves[f"{kind} PyTorch"] = (h, vh)
        res[f"{kind} PyTorch (h=32)"] = {"MAE": round(float(np.mean([r["MAE"] for r in rr])), 2),
                                         "MAE_std": round(float(np.std([r["MAE"] for r in rr])), 2),
                                         "RMSE": round(float(np.mean([r["RMSE"] for r in rr])), 2),
                                         "n_params": sum(q.numel() for q in ms[0][0].parameters())}
        models[kind] = ms[0][1]; print(kind, res[f"{kind} PyTorch (h=32)"], t.lap(), flush=True)
    # LSTM + đặc trưng thời gian (giờ trong ngày, khoảng cách giữa các lần đo)
    (Xtr2, ytr2, _), (Xva2, yva2, _), (Xte2, _, _) = DT["train"], DT["val"], DT["test"]
    rr = []
    for s in (0, 1, 2):
        m, _, _ = train_torch("LSTM", Xtr2, ytr2, Xva2, yva2, s)
        with torch.no_grad(): p = m(torch.tensor(Xte2)).numpy() * sd + mu
        rr.append(mae_rmse(yte_mg, p))
    res["LSTM + đặc trưng thời gian"] = {"MAE": round(float(np.mean([r["MAE"] for r in rr])), 2),
                                         "MAE_std": round(float(np.std([r["MAE"] for r in rr])), 2),
                                         "RMSE": round(float(np.mean([r["RMSE"] for r in rr])), 2)}
    print("lstm+time", res["LSTM + đặc trưng thời gian"], t.lap(), flush=True)
    save_json({"info": info, "results": res, "seconds": t.lap()}, "c4_rnn.json")
    make_figures(series, alls, curves, res, yte_mg, models["LSTM"], pred_np, own_te, info)


def make_figures(series, alls, curves, res, yte_mg, p_lstm, p_np, own_te, info):
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.hist(alls, bins=60, color="steelblue"); ax.axvline(70, color="r", ls="--", label="70 mg/dL"); ax.axvline(180, color="orange", ls="--", label="180 mg/dL")
    ax.set_xlabel("Đường huyết (mg/dL)"); ax.set_ylabel("Số lần đo"); ax.legend(); ax.set_title("Phân phối đường huyết (UCI Kahn, 70 bệnh nhân)")
    save_fig(fig, "c4_glucose_distribution.png")
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    for k, (h, vh) in curves.items():
        axs[0].plot(h, label=k); axs[1].plot(vh, label=k)
    for a, tt in zip(axs, ["Mất mát huấn luyện (MSE, chuẩn hóa)", "Mất mát kiểm định (MSE, chuẩn hóa)"]):
        a.set_xlabel("Epoch"); a.set_title(tt); a.legend(fontsize=8)
    save_fig(fig, "c4_rnn_loss_curves.png")
    own = np.array(own_te); pid = max(set(own_te), key=lambda p: (own == p).sum()); idx = np.where(own == pid)[0][:80]
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(yte_mg[idx], "k-o", ms=3, label="Thực tế"); ax.plot(p_lstm[idx], "r-s", ms=3, label="LSTM")
    ax.plot(p_np[idx], "g-^", ms=3, alpha=0.7, label="RNN NumPy")
    ax.set_xlabel(f"Thứ tự lần đo của bệnh nhân {pid} (tập kiểm tra)"); ax.set_ylabel("Đường huyết (mg/dL)"); ax.legend()
    ax.set_title("Dự báo lần đo kế tiếp so với thực tế")
    save_fig(fig, "c4_prediction_vs_actual.png")
    names = list(res); mae = [res[n]["MAE"] for n in names]; rm = [res[n]["RMSE"] for n in names]
    fig, ax = plt.subplots(figsize=(10, 4.8)); x = np.arange(len(names))
    ax.bar(x - 0.2, mae, 0.4, label="MAE"); ax.bar(x + 0.2, rm, 0.4, label="RMSE")
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=30, ha="right", fontsize=8); ax.set_ylabel("mg/dL"); ax.legend()
    ax.set_title("So sánh sai số dự báo trên tập kiểm tra (theo bệnh nhân)")
    save_fig(fig, "c4_model_comparison_bar.png")


if __name__ == "__main__":
    main()
