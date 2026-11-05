"""Loaders for the public diabetes datasets stored in DATA_DIR (final/data/raw)."""
from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd

from ml.common import DATA_DIR

# CDC BRFSS 2015 Diabetes Health Indicators (UCI id 891) — lifestyle survey features
CDC_FEATURES = [
    "HighBP", "HighChol", "CholCheck", "BMI", "Smoker", "Stroke", "HeartDiseaseorAttack",
    "PhysActivity", "Fruits", "Veggies", "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost",
    "GenHlth", "MentHlth", "PhysHlth", "DiffWalk", "Sex", "Age", "Education", "Income",
]
# Pima Indians Diabetes — clinical measurements
PIMA_FEATURES = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness", "Insulin",
                 "BMI", "DiabetesPedigreeFunction", "Age"]
# Zero is physiologically impossible for these Pima columns -> treat as missing
PIMA_ZERO_AS_NAN = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
# Blood-glucose measurement codes in the UCI (Kahn) diabetes dataset
KAHN_BG_CODES = {48, 57, 58, 59, 60, 61, 62, 63, 64}


def load_cdc() -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(DATA_DIR / "cdc_diabetes_health_indicators.csv")
    return df[CDC_FEATURES].astype(float), df["Diabetes_binary"].astype(int)


def load_pima() -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(DATA_DIR / "pima.csv", header=None, names=PIMA_FEATURES + ["Outcome"])
    X = df[PIMA_FEATURES].astype(float)
    X[PIMA_ZERO_AS_NAN] = X[PIMA_ZERO_AS_NAN].replace(0, np.nan)
    return X, df["Outcome"].astype(int)


def load_early_stage() -> tuple[pd.DataFrame, pd.Series]:
    """UCI Early Stage Diabetes Risk (symptom questionnaire, Sylhet hospital)."""
    df = pd.read_csv(DATA_DIR / "diabetes_data_upload.csv")
    y = (df.pop("class").str.strip() == "Positive").astype(int)
    X = df.copy()
    X["Gender"] = (X["Gender"] == "Male").astype(int)
    for c in X.columns.drop(["Age", "Gender"]):
        X[c] = (X[c].astype(str).str.strip() == "Yes").astype(int)
    return X.astype(float), y


def load_kahn_glucose() -> dict[str, pd.DataFrame]:
    """Return {patient_id: DataFrame[time, glucose]} with BG readings sorted by time."""
    root = DATA_DIR / "kahn" / "Diabetes-Data"
    series = {}
    for f in sorted(root.glob("data-*")):
        rows = []
        for line in f.read_text(errors="ignore").splitlines():
            parts = line.split("\t")
            if len(parts) != 4:
                continue
            date, tm, code, val = parts
            try:
                code, val = int(code), float(val)
                ts = datetime.strptime(f"{date} {tm}", "%m-%d-%Y %H:%M")
            except ValueError:
                continue
            if code in KAHN_BG_CODES and 20 <= val <= 600:
                rows.append((ts, val))
        if len(rows) > 50:
            s = pd.DataFrame(rows, columns=["time", "glucose"]).sort_values("time")
            series[f.name] = s.drop_duplicates("time").reset_index(drop=True)
    return series
