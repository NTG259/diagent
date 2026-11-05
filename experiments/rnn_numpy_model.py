"""Chương 4 (a): RNN Elman cài từ đầu bằng NumPy với BPTT (cắt cụt theo độ dài cửa sổ)."""
import numpy as np


class RNNNumpy:
    """h_t = tanh(x_t Wxh + h_{t-1} Whh + bh); y = h_T Why + by. Mất mát MSE trên bước cuối."""
    def __init__(self, d_in=1, h=16, lr=3e-3, clip=1.0, seed=42):
        r = np.random.default_rng(seed)
        self.Wxh = r.normal(0, 1 / np.sqrt(d_in), (d_in, h)) * 0.5
        self.Whh = r.normal(0, 1 / np.sqrt(h), (h, h)) * 0.5
        self.bh = np.zeros(h)
        self.Why = r.normal(0, 1 / np.sqrt(h), (h, 1)); self.by = np.zeros(1)
        self.P = [self.Wxh, self.Whh, self.bh, self.Why, self.by]
        self.m = [np.zeros_like(p) for p in self.P]; self.v = [np.zeros_like(p) for p in self.P]
        self.t, self.lr, self.clip, self.h = 0, lr, clip, h

    def forward(self, X):
        """X: (B,T,d). Lưu các trạng thái ẩn để dùng cho BPTT."""
        B, T, _ = X.shape
        self.hs = np.zeros((T + 1, B, self.h))                  # hs[0] = h_0 = 0
        for t in range(T):
            self.hs[t + 1] = np.tanh(X[:, t] @ self.Wxh + self.hs[t] @ self.Whh + self.bh)
        return (self.hs[-1] @ self.Why + self.by).ravel()

    def backward(self, X, y, yhat):
        """BPTT: lan truyền ngược qua T bước. Trả về (gradient, chuẩn dL/dh_t theo bước)."""
        B, T, _ = X.shape
        g = [np.zeros_like(p) for p in self.P]
        dy = (2.0 * (yhat - y) / B)[:, None]                    # dL/dy cho MSE
        g[3] = self.hs[-1].T @ dy; g[4] = dy.sum(0)
        dh = dy @ self.Why.T                                    # dL/dh_T
        norms = np.zeros(T)
        for t in range(T, 0, -1):
            norms[t - 1] = np.linalg.norm(dh)
            dz = dh * (1.0 - self.hs[t] ** 2)                   # qua tanh
            g[0] += X[:, t - 1].T @ dz; g[1] += self.hs[t - 1].T @ dz; g[2] += dz.sum(0)
            dh = dz @ self.Whh.T                                # dL/dh_{t-1}
        return g, norms

    def step(self, grads, b1=0.9, b2=0.999, eps=1e-8):
        tot = np.sqrt(sum((g ** 2).sum() for g in grads))
        if tot > self.clip:                                     # cắt gradient chống bùng nổ
            grads = [g * self.clip / tot for g in grads]
        self.t += 1
        for i, g in enumerate(grads):
            self.m[i] = b1 * self.m[i] + (1 - b1) * g; self.v[i] = b2 * self.v[i] + (1 - b2) * g * g
            self.P[i] -= self.lr * (self.m[i] / (1 - b1 ** self.t)) / (np.sqrt(self.v[i] / (1 - b2 ** self.t)) + eps)
        return tot

    def fit(self, X, y, Xv, yv, epochs=40, batch=64, seed=42):
        rng = np.random.default_rng(seed)
        hist, vhist, best, best_P = [], [], 1e9, None
        for _ in range(epochs):
            idx = rng.permutation(len(y)); tot = 0.0
            for s in range(0, len(y), batch):
                b = idx[s:s + batch]
                yh = self.forward(X[b]); tot += float(((yh - y[b]) ** 2).sum())
                g, _ = self.backward(X[b], y[b], yh); self.step(g)
            hist.append(tot / len(y)); vhist.append(float(np.mean((self.forward(Xv) - yv) ** 2)))
            if vhist[-1] < best:
                best, best_P = vhist[-1], [p.copy() for p in self.P]
        for p, q in zip(self.P, best_P):                       # khôi phục epoch tốt nhất trên validation
            p[...] = q
        return hist, vhist
