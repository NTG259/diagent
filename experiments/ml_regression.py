"""Bài toán 2 (Chương 2): hồi quy tuyến tính đa biến trên sklearn diabetes (442 bệnh nhân)."""
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from exp_common import plt, save_fig


def metrics(y, p):
    return {"MAE": round(float(mean_absolute_error(y, p)), 3),
            "RMSE": round(float(np.sqrt(mean_squared_error(y, p))), 3), "R2": round(float(r2_score(y, p)), 4)}


def normal_equation(X, y, lam=0.0):
    """w = (X^T X + lam*I')^-1 X^T y; X đã có cột 1 (bias không bị phạt)."""
    R = lam * np.eye(X.shape[1]); R[0, 0] = 0
    return np.linalg.solve(X.T @ X + R, X.T @ y)


def gradient_descent(X, y, lr=0.05, epochs=3000):
    """Gradient descent full-batch cho hàm mất mát MSE/2."""
    w = np.zeros(X.shape[1]); hist = []
    for _ in range(epochs):
        r = X @ w - y
        hist.append(float(np.mean(r ** 2) / 2))
        w -= lr * X.T @ r / len(y)
    return w, hist


def run_regression():
    data = load_diabetes()
    X, y, names = data.data, data.target, data.feature_names
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
    sc = StandardScaler().fit(Xtr)
    Xtr_, Xte_ = sc.transform(Xtr), sc.transform(Xte)
    A = lambda M: np.hstack([np.ones((len(M), 1)), M])
    w_ne = normal_equation(A(Xtr_), ytr)
    w_gd, hist = gradient_descent(A(Xtr_), ytr)
    lr_sk = LinearRegression().fit(Xtr_, ytr)
    ridge = Ridge(alpha=1.0).fit(Xtr_, ytr)
    w_ridge_ne = normal_equation(A(Xtr_), ytr, lam=1.0)
    preds = {"NumPy normal equation": A(Xte_) @ w_ne, "NumPy gradient descent": A(Xte_) @ w_gd,
             "sklearn LinearRegression": lr_sk.predict(Xte_), "sklearn Ridge (α=1)": ridge.predict(Xte_),
             "NumPy Ridge normal equation (λ=1)": A(Xte_) @ w_ridge_ne,
             "Baseline: trung bình y_train": np.full(len(yte), ytr.mean())}
    res = {k: metrics(yte, p) for k, p in preds.items()}
    res["split"] = {"train": len(ytr), "test": len(yte)}
    res["max_abs_coef_diff_NE_vs_sklearn"] = float(np.max(np.abs(w_ne[1:] - lr_sk.coef_)))
    res["max_abs_coef_diff_GD_vs_NE"] = float(np.max(np.abs(w_gd - w_ne)))
    res["max_abs_coef_diff_ridgeNE_vs_sklearn"] = float(np.max(np.abs(w_ridge_ne[1:] - ridge.coef_)))
    res["coef"] = {"features": list(names), "normal_eq": np.round(w_ne[1:], 2).tolist(),
                   "ridge": np.round(ridge.coef_, 2).tolist(), "intercept": round(float(w_ne[0]), 2)}
    res["target_stats"] = {"mean": round(float(y.mean()), 2), "std": round(float(y.std()), 2),
                           "min": float(y.min()), "max": float(y.max())}
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    axs[0].scatter(yte, preds["NumPy normal equation"], alpha=0.7)
    lim = [yte.min(), yte.max()]; axs[0].plot(lim, lim, "r--", label="Dự đoán lý tưởng")
    axs[0].set_xlabel("Giá trị thực"); axs[0].set_ylabel("Giá trị dự đoán"); axs[0].legend()
    axs[0].set_title(f"Dự đoán và thực tế (R²={res['NumPy normal equation']['R2']:.3f})")
    idx = np.arange(len(names)); wd = 0.38
    axs[1].bar(idx - wd / 2, w_ne[1:], wd, label="OLS"); axs[1].bar(idx + wd / 2, ridge.coef_, wd, label="Ridge α=1")
    axs[1].set_xticks(idx); axs[1].set_xticklabels(names); axs[1].set_ylabel("Hệ số (đặc trưng chuẩn hóa)")
    axs[1].set_title("Hệ số hồi quy"); axs[1].legend()
    save_fig(fig, "c2_regression_pred_coef.png")
    fig, ax = plt.subplots(figsize=(5.5, 4)); ax.plot(hist, label="Gradient descent")
    ax.axhline(np.mean((A(Xtr_) @ w_ne - ytr) ** 2) / 2, color="r", ls="--", label="Nghiệm đóng")
    ax.set_yscale("log"); ax.set_xlabel("Vòng lặp"); ax.set_ylabel("MSE/2 (huấn luyện)"); ax.legend()
    ax.set_title("Hội tụ của gradient descent (hồi quy)")
    save_fig(fig, "c2_regression_gd_loss.png")
    return res
