"""Glucose Monitoring Agent: analyses a self-monitoring glucose diary, forecasts the next
readings with the Prediction Agent and checks both against fixed glucose thresholds."""
from __future__ import annotations

import numpy as np

from app.agents.prediction_agent import get_prediction_agent


class GlucoseMonitoringAgent:
    name = "Glucose Monitoring Agent"

    def statistics(self, readings: list[float]) -> dict:
        g = np.array(readings, dtype=float)
        stats = {"n": int(len(g)), "mean": round(float(g.mean()), 1),
                 "cv_pct": round(float(g.std() / g.mean() * 100), 1),
                 "tir_pct": round(float(((g >= 70) & (g <= 180)).mean() * 100), 1),  # time in range 70-180
                 "below_70_pct": round(float((g < 70).mean() * 100), 1),
                 "above_180_pct": round(float((g > 180).mean() * 100), 1)}
        last = g[-8:]
        slope = float(np.polyfit(np.arange(len(last)), last, 1)[0])  # mg/dL per reading
        stats["trend"] = "tăng" if slope > 3 else "giảm" if slope < -3 else "ổn định"
        return stats

    def alerts(self, stats: dict, fc: dict) -> list[str]:
        alerts = []
        if stats["below_70_pct"] > 4:
            alerts.append("Tỉ lệ đo dưới 70 mg/dL > 4%: nguy cơ hạ đường huyết, cần trao đổi với bác sĩ.")
        if stats["tir_pct"] < 70:
            alerts.append(f"Thời gian trong khoảng mục tiêu 70–180 mg/dL là {stats['tir_pct']}% (< 70% khuyến nghị).")
        if stats["cv_pct"] > 36:
            alerts.append(f"Hệ số biến thiên {stats['cv_pct']}% > 36%: đường huyết dao động nhiều.")
        if min(fc["forecast"]) < 70:
            alerts.append("Dự báo có thể xuống dưới 70 mg/dL: chuẩn bị đồ ăn có đường, theo dõi sát.")
        if max(fc["forecast"]) > 250:
            alerts.append("Dự báo vượt 250 mg/dL: kiểm tra lại, uống đủ nước, liên hệ nhân viên y tế nếu kéo dài.")
        return alerts

    def compose(self, stats: dict, fc: dict, alerts: list[str]) -> dict:
        summary = (f"Trung bình **{stats['mean']} mg/dL**, thời gian trong khoảng 70–180: **{stats['tir_pct']}%**, "
                   f"xu hướng gần đây **{stats['trend']}**. Dự báo {fc['model']} 3 lần đo tiếp theo: "
                   f"**{', '.join(map(str, fc['forecast']))} mg/dL** (MAE test ≈ {fc['test_mae_mg_dl']} mg/dL).")
        if alerts:
            summary += "\n\n" + "\n".join(f"- {a}" for a in alerts)
        return {**fc, "stats": stats, "alerts": alerts, "summary": summary}

    def analyse(self, readings: list[float], hours: list[float] | None = None, steps: int = 3) -> dict:
        """All steps at once; the API goes through the Coordinator, which also records a trace."""
        stats, fc = self.statistics(readings), get_prediction_agent().forecast(readings, hours, steps)
        return self.compose(stats, fc, self.alerts(stats, fc))
