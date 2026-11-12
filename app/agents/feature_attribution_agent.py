"""Feature Attribution Agent: per-person feature contributions (occlusion) + what-if scenarios.

Occlusion: replace one feature by its TRAIN median (stored in the fitted imputer) and
measure the change of the model score. Positive contribution = the person's value
raises the risk compared with a "typical" value. This explains the model, not biology.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from app.agents.prediction_agent import get_prediction_agent

FEATURE_VI = {
    "HighBP": "Tăng huyết áp", "HighChol": "Mỡ máu cao", "CholCheck": "Kiểm tra mỡ máu", "BMI": "BMI",
    "Smoker": "Hút thuốc", "Stroke": "Tiền sử đột quỵ", "HeartDiseaseorAttack": "Bệnh tim", "PhysActivity": "Vận động",
    "Fruits": "Ăn trái cây", "Veggies": "Ăn rau", "HvyAlcoholConsump": "Uống nhiều rượu", "AnyHealthcare": "Bảo hiểm y tế",
    "NoDocbcCost": "Bỏ khám vì chi phí", "GenHlth": "Sức khỏe tự đánh giá", "MentHlth": "Ngày tinh thần kém",
    "PhysHlth": "Ngày thể chất kém", "DiffWalk": "Khó đi lại", "Sex": "Giới tính", "Age": "Nhóm tuổi",
    "Education": "Học vấn", "Income": "Thu nhập", "Pregnancies": "Số lần mang thai", "Glucose": "Glucose",
    "BloodPressure": "Huyết áp tâm trương", "SkinThickness": "Nếp gấp da", "Insulin": "Insulin", "Age_": "Tuổi",
    "DiabetesPedigreeFunction": "Tiền sử gia đình",
}
# Modifiable lifestyle changes used for the automatic what-if scenario
SCENARIOS = {
    "cdc": lambda f: {**f, "BMI": max(22.0, f.get("BMI", 27) * 0.93), "PhysActivity": 1, "Fruits": 1, "Veggies": 1,
                      "HvyAlcoholConsump": 0},
    "pima": lambda f: {**f, "BMI": max(22.0, f.get("BMI", 30) * 0.93), "Glucose": f.get("Glucose", 120) * 0.92},
}
SCENARIO_TEXT = {"cdc": "giảm 7% cân nặng (BMI), vận động thường xuyên, ăn rau và trái cây mỗi ngày, hạn chế rượu bia",
                 "pima": "giảm 7% cân nặng (BMI) và cải thiện glucose khoảng 8% nhờ chế độ ăn, vận động"}


class FeatureAttributionAgent:
    name = "Feature Attribution Agent"

    def _scores(self, kind: str, rows: list[dict]) -> np.ndarray:
        model, prep, ck, _ = get_prediction_agent()._load(kind)
        df = pd.DataFrame([{f: r.get(f, np.nan) for f in ck["features"]} for r in rows], dtype=float)
        with torch.no_grad():
            return torch.sigmoid(model(torch.tensor(prep.transform(df), dtype=torch.float32))).numpy()

    def contributions(self, kind: str, features: dict, top: int = 5) -> list[dict]:
        _, prep, ck, _ = get_prediction_agent()._load(kind)
        medians = dict(zip(ck["features"], prep.named_steps["impute"].statistics_))
        names = [f for f in ck["features"] if f in features and features[f] != medians[f]]
        rows = [features] + [{**features, f: medians[f]} for f in names]
        s = self._scores(kind, rows)
        contrib = [{"feature": f, "label": FEATURE_VI.get(f, f), "value": features[f],
                    "typical": round(float(medians[f]), 2), "delta": round(float(s[0] - s[i + 1]), 4)}
                   for i, f in enumerate(names)]
        return sorted(contrib, key=lambda c: -abs(c["delta"]))[:top]

    def what_if(self, kind: str, features: dict, changes: dict | None = None) -> dict:
        new = {**features, **changes} if changes else SCENARIOS[kind](features)
        before, after = self._scores(kind, [features, new])
        return {"scenario": SCENARIO_TEXT[kind] if not changes else "tùy chỉnh", "changes":
                {k: round(v, 2) for k, v in new.items() if features.get(k) != v},
                "before": round(float(before), 4), "after": round(float(after), 4)}

    def explain(self, kind: str, features: dict) -> dict:
        return {"contributions": self.contributions(kind, features), "what_if": self.what_if(kind, features),
                "method": "occlusion với trung vị tập train"}
