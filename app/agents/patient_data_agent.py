"""Patient Data Agent: validates and normalises the inputs of an assessment request.

Checks per dataset (cdc | pima): required fields, types, plausible ranges, binary flags,
categorical levels, BMI from height/weight, mmol/L -> mg/dL, Pima zero -> missing, and
cross-field consistency. Returns {status: ok|invalid, features, measurements, warnings, errors};
the Coordinator stops the pipeline on "invalid" and returns the errors to the caller.
"""
from __future__ import annotations

import math

from app.agents.prediction_agent import age_to_brfss_category

MMOL_TO_MGDL = 18.0  # glucose: 1 mmol/L = 18.016 mg/dL, rounded as in clinical practice

CDC_BINARY = ["HighBP", "HighChol", "CholCheck", "Smoker", "Stroke", "HeartDiseaseorAttack", "PhysActivity",
              "Fruits", "Veggies", "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost", "DiffWalk", "Sex"]
CDC_RANGES = {"BMI": (10, 80), "GenHlth": (1, 5), "MentHlth": (0, 30), "PhysHlth": (0, 30), "Age": (1, 13),
              "Education": (1, 6), "Income": (1, 8)}
CDC_INTEGER = {"GenHlth", "MentHlth", "PhysHlth", "Age", "Education", "Income"}
CDC_REQUIRED = CDC_BINARY + list(CDC_RANGES)
PIMA_RANGES = {"Pregnancies": (0, 20), "Glucose": (40, 300), "BloodPressure": (30, 140), "SkinThickness": (5, 100),
               "Insulin": (10, 900), "BMI": (10, 80), "DiabetesPedigreeFunction": (0.05, 2.5), "Age": (15, 120)}
PIMA_ZERO_MISSING = {"Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"}  # 0 = not measured in Pima
PIMA_REQUIRED = ["Glucose", "BMI", "Age"]
# measurements (mg/dL unless stated); glucose-type keys are subject to unit conversion
MEASURE_RANGES = {"glucose_fasting": (20, 600), "glucose_random": (20, 800), "glucose_ogtt": (20, 800),
                  "hba1c": (3, 20), "bmi": (10, 80), "systolic": (60, 260), "diastolic": (30, 160), "age": (0, 120)}
GLUCOSE_KEYS = ("glucose_fasting", "glucose_random", "glucose_ogtt")
HEIGHT_RANGE, WEIGHT_RANGE, AGE_YEARS_RANGE = (100, 230), (25, 300), (18, 120)


def _finite(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


class PatientDataAgent:
    name = "Patient Data Agent"

    def process(self, kind: str, features: dict, measurements: dict | None = None,
                glucose_unit: str = "mg/dL", allow_missing: bool = False) -> dict:
        errors: list[str] = []
        warnings: list[str] = []
        if kind not in ("cdc", "pima"):
            return self._out({}, {}, warnings, [f"Loại dữ liệu '{kind}' không được hỗ trợ (cdc | pima)"])
        feats = {k: v for k, v in (features or {}).items()}
        meas = dict(measurements or {})
        for k, v in list(feats.items()) + list(meas.items()):
            if not _finite(v):
                errors.append(f"{k}: giá trị phải là số hợp lệ")
        if errors:
            return self._out({}, {}, warnings, errors)
        factor = MMOL_TO_MGDL if glucose_unit == "mmol/L" else 1.0
        if glucose_unit not in ("mg/dL", "mmol/L"):
            errors.append(f"Đơn vị glucose '{glucose_unit}' không hợp lệ (mg/dL | mmol/L)")
        self._height_weight(feats, meas, warnings, errors)
        if kind == "cdc":
            self._cdc(feats, meas, warnings, errors, allow_missing)
        else:
            self._pima(feats, warnings, errors, factor)
        self._measurements(feats, meas, kind, factor, warnings, errors)
        return self._out(feats, meas, warnings, errors)

    @staticmethod
    def _out(feats, meas, warnings, errors):
        return {"status": "invalid" if errors else "ok", "features": feats, "measurements": meas,
                "warnings": warnings, "errors": errors}

    @staticmethod
    def _height_weight(feats, meas, warnings, errors):
        """BMI = kg / m^2 when height (cm) and weight (kg) are given instead of BMI."""
        h, w = feats.pop("height_cm", meas.pop("height_cm", None)), feats.pop("weight_kg", meas.pop("weight_kg", None))
        if h is None and w is None:
            return
        if h is None or w is None:
            errors.append("Cần cả height_cm và weight_kg để tính BMI")
        elif not HEIGHT_RANGE[0] <= h <= HEIGHT_RANGE[1] or not WEIGHT_RANGE[0] <= w <= WEIGHT_RANGE[1]:
            errors.append(f"Chiều cao {h:g} cm / cân nặng {w:g} kg nằm ngoài khoảng hợp lý")
        else:
            bmi = round(w / (h / 100) ** 2, 1)
            if "BMI" in feats and abs(feats["BMI"] - bmi) > 2:
                warnings.append(f"BMI nhập {feats['BMI']:g} lệch với BMI tính từ chiều cao/cân nặng ({bmi}); dùng giá trị tính được")
            feats["BMI"] = bmi
            warnings.append(f"BMI được tính từ chiều cao/cân nặng: {bmi}")

    def _cdc(self, feats, meas, warnings, errors, allow_missing):
        if "AgeYears" in feats:  # UI sends age in years -> BRFSS 13-level category
            yrs = feats.pop("AgeYears")
            if not AGE_YEARS_RANGE[0] <= yrs <= AGE_YEARS_RANGE[1]:
                errors.append(f"AgeYears: {yrs:g} ngoài khoảng {AGE_YEARS_RANGE[0]}–{AGE_YEARS_RANGE[1]} (mô hình CDC dành cho người lớn)")
            else:
                cat = age_to_brfss_category(yrs)
                if "Age" in feats and feats["Age"] != cat:
                    warnings.append(f"Age (nhóm {feats['Age']:g}) không khớp AgeYears={yrs:g} (nhóm {cat}); dùng AgeYears")
                feats["Age"] = cat
                meas.setdefault("age", yrs)
        known = set(CDC_REQUIRED)
        for k in [k for k in feats if k not in known]:
            warnings.append(f"Bỏ qua trường không thuộc mô hình CDC: {k}")
            del feats[k]
        missing = [k for k in CDC_REQUIRED if k not in feats]
        if missing and not allow_missing:
            errors.append(f"Thiếu trường bắt buộc: {', '.join(missing)}")
        for k in CDC_BINARY:
            if k in feats and feats[k] not in (0, 1):
                errors.append(f"{k}: phải là 0 hoặc 1 (nhận {feats[k]:g})")
        for k, (lo, hi) in CDC_RANGES.items():
            if k not in feats:
                continue
            v = feats[k]
            if not lo <= v <= hi:
                errors.append(f"{k}: {v:g} ngoài khoảng {lo}–{hi}")
            elif k in CDC_INTEGER and v != int(v):
                errors.append(f"{k}: phải là số nguyên (nhận {v:g})")
        if feats.get("BMI", 25) < 14 or feats.get("BMI", 25) > 60:
            warnings.append(f"BMI {feats['BMI']:g} rất hiếm gặp, hãy kiểm tra lại số liệu")

    @staticmethod
    def _pima(feats, warnings, errors, factor):
        known = set(PIMA_RANGES)
        for k in [k for k in feats if k not in known]:
            warnings.append(f"Bỏ qua trường không thuộc mô hình Pima: {k}")
            del feats[k]
        if "Glucose" in feats:
            feats["Glucose"] = round(feats["Glucose"] * factor, 1)
        for k in PIMA_ZERO_MISSING:  # zero is a placeholder for "missing" in the Pima dataset
            if feats.get(k) == 0:
                del feats[k]
                warnings.append(f"{k} = 0 được coi là thiếu dữ liệu (quy ước của bộ Pima), sẽ điền bằng trung vị")
        for k, (lo, hi) in PIMA_RANGES.items():
            if k in feats and not lo <= feats[k] <= hi:
                errors.append(f"{k}: {feats[k]:g} ngoài khoảng {lo}–{hi}")
        for k in PIMA_REQUIRED:
            if k not in feats:
                errors.append(f"Thiếu trường bắt buộc: {k}")
        if "Pregnancies" in feats and feats["Pregnancies"] != int(feats["Pregnancies"]):
            errors.append("Pregnancies: phải là số nguyên")

    @staticmethod
    def _measurements(feats, meas, kind, factor, warnings, errors):
        if "BMI" in feats:
            meas.setdefault("bmi", feats["BMI"])
        if kind == "pima" and "Glucose" in feats:
            meas.setdefault("glucose_ogtt", feats["Glucose"])  # Pima Glucose is the 2-h OGTT value (already mg/dL)
        elif kind == "pima" and "Glucose" not in feats:
            meas.pop("glucose_ogtt", None)
        for k in GLUCOSE_KEYS:
            if k in meas and not (kind == "pima" and k == "glucose_ogtt" and meas[k] == feats.get("Glucose")):
                meas[k] = round(meas[k] * factor, 1)
                if factor != 1:
                    warnings.append(f"{k} đã đổi từ mmol/L sang mg/dL: {meas[k]:g}")
        for k, v in meas.items():
            lo, hi = MEASURE_RANGES.get(k, (-math.inf, math.inf))
            if not lo <= v <= hi:
                errors.append(f"{k}: {v:g} ngoài khoảng hợp lý {lo:g}–{hi:g}")
        if factor == 1:
            for k in GLUCOSE_KEYS:
                if k in meas and meas[k] < 35:
                    warnings.append(f"{k} = {meas[k]:g} rất thấp nếu tính bằng mg/dL; có thể bạn nhập mmol/L (chọn đơn vị mmol/L)")
