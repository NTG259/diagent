"""Chương 3 (a): tích chập 2D, max pooling và conv1d cài bằng NumPy; kiểm tra khớp PyTorch."""
import numpy as np
import torch
import torch.nn.functional as F


def conv2d_numpy(x, k, stride=1, padding=0):
    """Tích chập 2D (cross-correlation như các framework DL). x: (H,W), k: (F,F)."""
    if padding:
        x = np.pad(x, padding)
    H, W = x.shape; f = k.shape[0]
    oh, ow = (H - f) // stride + 1, (W - f) // stride + 1       # công thức kích thước đầu ra
    out = np.zeros((oh, ow))
    for i in range(oh):
        for j in range(ow):
            patch = x[i * stride:i * stride + f, j * stride:j * stride + f]
            out[i, j] = np.sum(patch * k)
    return out


def maxpool2d_numpy(x, size=2, stride=2):
    H, W = x.shape
    oh, ow = (H - size) // stride + 1, (W - size) // stride + 1
    out = np.zeros((oh, ow))
    for i in range(oh):
        for j in range(ow):
            out[i, j] = x[i * stride:i * stride + size, j * stride:j * stride + size].max()
    return out


def conv1d_numpy(x, k, stride=1, padding=0):
    """Conv1d nhiều kênh. x: (Cin, L); k: (Cout, Cin, F). Trả về (Cout, Lout)."""
    if padding:
        x = np.pad(x, ((0, 0), (padding, padding)))
    cout, cin, f = k.shape
    lout = (x.shape[1] - f) // stride + 1
    out = np.zeros((cout, lout))
    for o in range(cout):
        for t in range(lout):
            out[o, t] = np.sum(x[:, t * stride:t * stride + f] * k[o])
    return out


def verify_against_torch(seed=0):
    """So sánh NumPy với torch trên dữ liệu ngẫu nhiên; trả về sai số tối đa."""
    rng = np.random.default_rng(seed)
    res = {}
    x, k = rng.normal(size=(28, 28)), rng.normal(size=(3, 3))
    for s, p in [(1, 0), (1, 1), (2, 1)]:
        a = conv2d_numpy(x, k, s, p)
        b = F.conv2d(torch.tensor(x)[None, None], torch.tensor(k)[None, None], stride=s, padding=p)[0, 0].numpy()
        res[f"conv2d_s{s}_p{p}"] = {"shape": list(a.shape), "max_abs_err": float(np.abs(a - b).max())}
    a = maxpool2d_numpy(x)
    b = F.max_pool2d(torch.tensor(x)[None, None], 2, 2)[0, 0].numpy()
    res["maxpool2x2"] = {"shape": list(a.shape), "max_abs_err": float(np.abs(a - b).max())}
    x1, k1 = rng.normal(size=(1, 21)), rng.normal(size=(4, 1, 3))
    a = conv1d_numpy(x1, k1, 1, 1)
    b = F.conv1d(torch.tensor(x1)[None], torch.tensor(k1), padding=1)[0].numpy()
    res["conv1d_p1"] = {"shape": list(a.shape), "max_abs_err": float(np.abs(a - b).max())}
    return res


def out_size(W, Fk, P, S):
    """floor((W - F + 2P)/S) + 1"""
    return (W - Fk + 2 * P) // S + 1
