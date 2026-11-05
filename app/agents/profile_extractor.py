"""Extract a CDC-style risk profile from a Vietnamese chat message (rule-based NLU).

Example: "Tôi nam 50 tuổi, BMI 28, bị huyết áp cao, ít vận động, có nguy cơ tiểu đường không?"
Missing features stay absent and are imputed with train medians by the model pipeline.
"""
from __future__ import annotations

import re

from app.agents.prediction_agent import age_to_brfss_category
from app.kb.document_retriever import strip_accents

RISK_INTENT = r"nguy co|co bi|co mac|danh gia|kha nang (bi|mac)|du doan"
FLAGS = [  # (feature, value, accent-free pattern)
    ("HighBP", 1, r"(huyet ap cao|tang huyet ap|cao huyet ap)"),
    ("HighChol", 1, r"(mo mau cao|cholesterol cao|roi loan (mo|lipid) mau)"),
    ("Smoker", 1, r"(hut thuoc|nghien thuoc)"),
    ("Smoker", 0, r"(khong hut thuoc|da bo thuoc)"),
    ("Stroke", 1, r"dot quy"),
    ("HeartDiseaseorAttack", 1, r"(benh tim|nhoi mau|mach vanh)"),
    ("PhysActivity", 0, r"(it van dong|luoi van dong|khong (tap|van dong)|ngoi nhieu)"),
    ("PhysActivity", 1, r"(tap the duc|van dong (deu|thuong xuyen)|di bo moi ngay|chay bo)"),
    ("HvyAlcoholConsump", 1, r"(uong nhieu ruou|nhau nhieu|uong ruou bia nhieu)"),
    ("Veggies", 0, r"(it an rau|khong an rau)"),
    ("Fruits", 0, r"(it an trai cay|khong an trai cay)"),
    ("DiffWalk", 1, r"kho (di lai|di bo)"),
    ("Sex", 1, r"\b(nam|dan ong|con trai)\b"),
    ("Sex", 0, r"\b(nu|phu nu|con gai)\b"),
]


def extract_profile(text: str) -> dict:
    t = strip_accents(text)
    feats = {}
    m = re.search(r"(\d{2})\s*tuoi", t)
    if m:
        feats["Age"] = age_to_brfss_category(float(m.group(1)))
        feats["_age_years"] = float(m.group(1))
    m = re.search(r"bmi[^0-9]{0,8}(\d{2}(?:[.,]\d)?)", t)
    if m:
        feats["BMI"] = float(m.group(1).replace(",", "."))
    else:
        # height: "1m65", "1.65 m", "165cm"; weight: "80kg", "80 can"
        h = re.search(r"\b1\s*m\s*(\d{2})\b|\b(1[.,]\d{2})\s*m\b|\b(1\d{2})\s*cm\b", t)
        w = re.search(r"(\d{2,3})\s*(kg|can|ky)", t)
        if h and w:
            if h.group(1):
                hm = 1 + float(h.group(1)) / 100
            elif h.group(2):
                hm = float(h.group(2).replace(",", "."))
            else:
                hm = float(h.group(3)) / 100
            feats["BMI"] = round(float(w.group(1)) / hm ** 2, 1)
    for feat, val, pat in FLAGS:
        if re.search(pat, t):
            feats[feat] = val
    return feats


def is_risk_request(text: str, feats: dict) -> bool:
    """Run the assessment pipeline only when the user asks about risk AND gives a profile."""
    known = {k for k in feats if not k.startswith("_")}
    return bool(re.search(RISK_INTENT, strip_accents(text))) and len(known) >= 2
