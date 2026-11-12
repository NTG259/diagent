"""Clinical conflict rules: cross-check the model prediction against rule-based evidence.

Each flag is auditable (rule id + the numbers that triggered it) and marks the case for
review by a qualified clinician. A flag is never a diagnosis; it says "model and labs
disagree" or "the model is not sure".
"""
from __future__ import annotations

NEAR_THRESHOLD_MARGIN = 0.05
MANY_IMPUTED = 5
SOURCE = "Quy tắc đối chiếu mô hình – xét nghiệm (DiaAgent)"


def _flag(rule: str, message: str) -> dict:
    return {"rule": rule, "level": "review", "needs_human_review": True, "message": message, "source": SOURCE}


def _lab_diabetic(m: dict) -> list[str]:
    """Which provided labs reach the diagnostic range."""
    hits = []
    if m.get("glucose_fasting", 0) >= 126:
        hits.append(f"glucose lúc đói {m['glucose_fasting']:g} mg/dL ≥ 126")
    if m.get("hba1c", 0) >= 6.5:
        hits.append(f"HbA1c {m['hba1c']:g}% ≥ 6,5")
    if m.get("glucose_ogtt", 0) >= 200:
        hits.append(f"glucose 2 giờ OGTT {m['glucose_ogtt']:g} mg/dL ≥ 200")
    return hits


def _labs_all_normal(m: dict) -> bool:
    """True only if at least one lab is available and every available lab is normal."""
    checks = []
    if "glucose_fasting" in m:
        checks.append(70 <= m["glucose_fasting"] < 100)
    if "hba1c" in m:
        checks.append(m["hba1c"] < 5.7)
    if "glucose_ogtt" in m:
        checks.append(m["glucose_ogtt"] < 140)
    return bool(checks) and all(checks)


def conflict_flags(measurements: dict, prediction: dict) -> list[dict]:
    """Return conflict / uncertainty flags for the measurements + prediction pair."""
    flags: list[dict] = []
    p, thr = prediction["probability"], prediction["threshold"]
    positive = p >= thr
    diabetic_labs = _lab_diabetic(measurements)
    if not positive and diabetic_labs:
        flags.append(_flag("low_risk_but_diabetic_labs",
                           f"Mô hình cho nguy cơ thấp (p = {p:.2f} < ngưỡng {thr:.2f}) nhưng xét nghiệm đạt ngưỡng chẩn đoán "
                           f"({'; '.join(diabetic_labs)}). Kết quả mâu thuẫn, cần chuyên gia y tế xem xét."))
    if positive and _labs_all_normal(measurements):
        flags.append(_flag("high_risk_but_normal_labs",
                           f"Mô hình cho nguy cơ cao (p = {p:.2f} ≥ ngưỡng {thr:.2f}) nhưng các xét nghiệm được cung cấp đều bình "
                           "thường. Có thể do yếu tố lối sống/tiền sử; cần chuyên gia y tế xem xét, không kết luận từ một nguồn."))
    if abs(p - thr) <= NEAR_THRESHOLD_MARGIN:
        flags.append(_flag("near_threshold_uncertain",
                           f"Điểm mô hình {p:.2f} nằm sát ngưỡng quyết định {thr:.2f} (±{NEAR_THRESHOLD_MARGIN}): kết quả không chắc chắn."))
    n_imp = len(prediction.get("imputed_features") or [])
    if n_imp >= MANY_IMPUTED:
        flags.append(_flag("many_imputed_features",
                           f"{n_imp} chỉ số bị thiếu và được điền bằng trung vị huấn luyện: độ tin cậy của dự đoán thấp."))
    return flags
