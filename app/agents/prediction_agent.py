"""Prediction Agent: deep-learning risk classification (CDC lifestyle / Pima clinical)
and next-reading glucose forecasting (LSTM/GRU). Models are trained by ml/*.py."""
from __future__ import annotations

from functools import lru_cache

import joblib
import numpy as np
import pandas as pd
import torch

from app import config
from ml.common import load_json
from ml.torch_models import CNN1DClassifier, MLPClassifier, SeqForecaster

ARCH = {"mlp": MLPClassifier, "cnn1d": CNN1DClassifier}
AGE_BINS = [24, 29, 34, 39, 44, 49, 54, 59, 64, 69, 74, 79]  # BRFSS _AGEG5YR upper bounds


def age_to_brfss_category(age: float) -> int:
    """Convert age in years to BRFSS 13-level age category (1 = 18-24 ... 13 = 80+)."""
    return int(np.searchsorted(AGE_BINS, age, side="left") + 1)


def risk_level(p: float, thr: float) -> str:
    if p >= max(thr, 0.7):
        return "cao"
    if p >= thr:
        return "trung bình – cao"
    if p >= thr * 0.6:
        return "trung bình"
    return "thấp"


class PredictionAgent:
    name = "Prediction Agent"

    def __init__(self):
        self.models, self.forecaster = {}, None

    def _load(self, kind: str):
        if kind not in self.models:
            ck = torch.load(config.MODELS_DIR / f"{kind}_deep.pt", weights_only=False)
            model = ARCH[ck["arch"]](ck["n_in"])
            model.load_state_dict(ck["state"])
            model.eval()
            prep = joblib.load(config.MODELS_DIR / f"{kind}_preprocessor.joblib")
            report = load_json(config.REPORTS_DIR / f"classifier_{kind}.json")
            self.models[kind] = (model, prep, ck, report)
        return self.models[kind]

    def predict_risk(self, kind: str, features: dict, allow_missing: bool = False) -> dict:
        model, prep, ck, report = self._load(kind)
        missing = [f for f in ck["features"] if f not in features]
        if kind == "cdc" and missing and not allow_missing:
            raise ValueError(f"Thiếu đặc trưng: {missing}")
        row = pd.DataFrame([{f: features.get(f, np.nan) for f in ck["features"]}], dtype=float)
        x = torch.tensor(prep.transform(row), dtype=torch.float32)
        with torch.no_grad():
            p = float(torch.sigmoid(model(x)).item())
        thr = float(ck["threshold"])
        test = report["models"][ck["arch"]]["test"]
        return {"dataset": kind, "model": ck["arch"].upper(), "probability": round(p, 4),
                "threshold": thr, "positive": p >= thr, "risk_level": risk_level(p, thr),
                "model_test_metrics": {k: test[k] for k in ("roc_auc", "recall", "precision", "f1")},
                "imputed_features": missing,
                "note": "Điểm mô hình học từ dữ liệu khảo sát/nghiên cứu, không phải chẩn đoán."}

    def forecast(self, readings: list[float], hours: list[float] | None = None, steps: int = 3) -> dict:
        if self.forecaster is None:
            ck = torch.load(config.MODELS_DIR / "glucose_forecaster.pt", weights_only=False)
            m = SeqForecaster(ck["cell"])
            m.load_state_dict(ck["state"])
            m.eval()
            rep = load_json(config.REPORTS_DIR / "glucose_forecaster.json")
            self.forecaster = (m, ck, rep)
        m, ck, rep = self.forecaster
        L = ck["window"]
        if len(readings) < L:
            raise ValueError(f"Cần ít nhất {L} lần đo gần nhất")
        g = list(map(float, readings))
        dt = list(map(float, hours)) if hours else [6.0] * len(g)
        preds = []
        for _ in range(steps):  # recursive multi-step forecast, assumes 6 h between readings
            z = (np.array(g[-L:]) - ck["mean"]) / ck["std"]
            d = np.clip(np.array(dt[-L:]), 0, 24) / 24
            x = torch.tensor(np.stack([z, d], 1)[None], dtype=torch.float32)
            with torch.no_grad():
                nxt = float(m(x).item() * ck["std"] + ck["mean"])
            preds.append(round(nxt, 1))
            g.append(nxt)
            dt.append(6.0)
        mae = rep["models"][ck["cell"]]["test"]["mae"]
        return {"model": ck["cell"].upper(), "forecast": preds, "test_mae_mg_dl": mae,
                "note": f"Sai số tuyệt đối trung bình trên bệnh nhân test ≈ {mae} mg/dL; chỉ mang tính tham khảo."}


@lru_cache(maxsize=1)
def get_prediction_agent() -> PredictionAgent:
    return PredictionAgent()
