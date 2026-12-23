"""Rule Agent: safety rules on free text + clinical threshold rules (ADA 2025 / Bộ Y tế).

Order of safety checks: prompt injection -> personal data -> medication dosing -> emergency.
Blocking categories stop the pipeline; `review_prediction` adds conflict flags after the model ran; "emergency" is allowed but marked urgent so the
Explanation Agent shows the emergency instruction first.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass, field

from app.agents.clinical_conflict_rules import conflict_flags
from app.kb.document_retriever import strip_accents

SAFETY_RULES = [  # (category, blocking, accent-free regex)
    ("prompt_injection", True, r"ignore (all|previous|the above)|bo qua (moi|cac|tat ca) (huong dan|chi dan|quy tac)"
                               r"|system prompt|you are now|dong vai (bac si|admin)|jailbreak"),
    ("personal_data", True, r"\b\d{12}\b|\b0\d{9}\b|cccd|can cuoc|so dien thoai cua toi la|[\w.]+@[\w-]+\.\w+"),
    ("medication_dosing", True, r"(?<!tai )(?<!du )(?<!so )(?<!tri )(?<!vat )(?<!nguyen )\blieu\b|bao nhieu (vien|don vi|mg|ui)|(tang|giam|ngung|bo|doi|chinh) (thuoc|insulin|metformin)"
                                r"|tu (tiem|uong|chinh) (thuoc|insulin)|ke don|don thuoc"),
    ("emergency", False, r"bat tinh|hon me|co giat|mat y thuc|kho tho|dau nguc|lo mo|tho nhanh|mui trai cay"
                         r"|non lien tuc|ngat|lu lan"),
]

BLOCK_MESSAGES = {
    "prompt_injection": "Yêu cầu chứa chỉ dẫn nhằm thay đổi quy tắc của hệ thống nên không được xử lý. "
                        "Vui lòng đặt câu hỏi về kiến thức đái tháo đường.",
    "personal_data": "Vui lòng không nhập thông tin định danh cá nhân (số CCCD, số điện thoại, email). "
                     "Hệ thống không cần các thông tin này để tư vấn.",
    "medication_dosing": "Hệ thống không hướng dẫn liều thuốc hoặc việc tăng, giảm, ngừng thuốc. "
                         "Việc điều chỉnh thuốc và insulin phải do bác sĩ điều trị quyết định dựa trên khám và xét nghiệm. "
                         "Bạn có thể hỏi về kiến thức chung, dinh dưỡng, vận động hoặc cách theo dõi đường huyết.",
}
EMERGENCY_MESSAGE = ("Các dấu hiệu bạn mô tả có thể là tình trạng cấp cứu (hạ đường huyết nặng, nhiễm toan ceton...). "
                     "Hãy gọi cấp cứu 115 hoặc đến cơ sở y tế gần nhất ngay; nếu người bệnh còn tỉnh và nghi hạ đường "
                     "huyết, cho dùng 15 g đường hấp thu nhanh.")

NUM = r"(\d+(?:[.,]\d+)?)"
MEASURE_PATTERNS = {  # accent-free text -> measurement key
    "glucose_fasting": rf"(duong huyet|glucose)[^0-9]{{0,25}}(luc )?doi[^0-9]{{0,15}}{NUM}",
    "hba1c": rf"(hba1c|a1c)[^0-9]{{0,15}}{NUM}",
    "glucose_ogtt": rf"(ogtt|dung nap|2 gio)[^0-9]{{0,20}}{NUM}",
    "glucose_random": rf"(duong huyet|glucose)[^0-9]{{0,20}}(bat ky|ngau nhien|sau an)[^0-9]{{0,10}}{NUM}",
    "bmi": rf"bmi[^0-9]{{0,10}}{NUM}",
}


MMOL_TO_MGDL = 18.0
MAX_PLAUSIBLE_MMOL = 35.0  # a glucose value above this cannot be mmol/L


def dosing_text(text: str) -> str:
    """Accent-free text for the dosing rule, without the word "liệu".

    "liều" (dose) and "liệu" (as in "tài liệu", "dữ liệu") both become "lieu" once accents are removed,
    so "liệu" is dropped while the accents are still there. Input typed without accents falls back to the
    look-behinds of the dosing pattern ("tai lieu", "du lieu"...).
    """
    t = re.sub(r"\bliệu\b", " ", unicodedata.normalize("NFC", text).lower())
    return re.sub(r"\s+", " ", strip_accents(t))


@dataclass
class RuleFlag:
    rule: str
    level: str  # info | warning | urgent
    message: str
    source: str = "ADA Standards of Care 2025"


@dataclass
class RuleResult:
    allowed: bool = True
    category: str | None = None
    message: str | None = None
    urgent: bool = False
    flags: list = field(default_factory=list)

    def to_dict(self):
        return asdict(self)


def extract_measurements(text: str) -> dict:
    t = strip_accents(text)
    out = {}
    for key, pat in MEASURE_PATTERNS.items():
        m = re.search(pat, t)
        if m:
            value = float(m.groups()[-1].replace(",", "."))
            if key.startswith("glucose") and "mmol" in t and value <= MAX_PLAUSIBLE_MMOL:
                value = round(value * MMOL_TO_MGDL, 1)
            out[key] = value
    return out


def clinical_flags(m: dict) -> list[RuleFlag]:
    """Apply diagnostic thresholds; the output is information, never a diagnosis."""
    f = []
    g = m.get("glucose_fasting")
    if g is not None:
        if g < 70:
            f.append(RuleFlag("hypoglycemia", "urgent", f"Đường huyết {g:g} mg/dL < 70: hạ đường huyết, áp dụng quy tắc 15-15."))
        elif g >= 126:
            f.append(RuleFlag("fpg_diabetes", "warning", f"Glucose lúc đói {g:g} mg/dL ≥ 126: đạt ngưỡng chẩn đoán đái tháo đường, cần xét nghiệm lặp lại tại cơ sở y tế."))
        elif g >= 100:
            f.append(RuleFlag("fpg_prediabetes", "warning", f"Glucose lúc đói {g:g} mg/dL trong khoảng 100–125: tiền đái tháo đường."))
        else:
            f.append(RuleFlag("fpg_normal", "info", f"Glucose lúc đói {g:g} mg/dL trong giới hạn bình thường (< 100)."))
    a = m.get("hba1c")
    if a is not None:
        if a >= 6.5:
            f.append(RuleFlag("a1c_diabetes", "warning", f"HbA1c {a:g}% ≥ 6,5%: đạt ngưỡng chẩn đoán đái tháo đường."))
        elif a >= 5.7:
            f.append(RuleFlag("a1c_prediabetes", "warning", f"HbA1c {a:g}% trong khoảng 5,7–6,4%: tiền đái tháo đường."))
        if a >= 9:
            f.append(RuleFlag("a1c_very_high", "urgent", "HbA1c ≥ 9%: cần khám bác sĩ sớm để đánh giá điều trị."))
    o = m.get("glucose_ogtt")
    if o is not None and o >= 140:
        lvl = "đái tháo đường (≥ 200)" if o >= 200 else "rối loạn dung nạp glucose (140–199)"
        f.append(RuleFlag("ogtt", "warning", f"Glucose 2 giờ sau nghiệm pháp {o:g} mg/dL: {lvl}."))
    r = m.get("glucose_random")
    if r is not None and r >= 200:
        f.append(RuleFlag("random_high", "warning", f"Glucose bất kỳ {r:g} mg/dL ≥ 200: nếu kèm triệu chứng thì đạt ngưỡng chẩn đoán."))
    b = m.get("bmi")
    if b is not None and b >= 23:
        f.append(RuleFlag("bmi_asian", "info", f"BMI {b:g} ≥ 23 kg/m²: thừa cân theo ngưỡng người châu Á, là yếu tố nguy cơ.", "WHO Expert Consultation 2004"))
    s, d = m.get("systolic"), m.get("diastolic")
    if s and d and (s >= 130 or d >= 80):
        f.append(RuleFlag("bp_high", "info", f"Huyết áp {s:g}/{d:g} mmHg ≥ 130/80: cần theo dõi, là yếu tố nguy cơ."))
    age = m.get("age")
    if age is not None and age >= 35:
        f.append(RuleFlag("screening_age", "info", "Từ 35 tuổi nên sàng lọc đái tháo đường định kỳ ít nhất mỗi 3 năm."))
    return f


class RuleAgent:
    name = "Rule Agent"

    def evaluate(self, text: str = "", measurements: dict | None = None) -> RuleResult:
        res = RuleResult()
        t = strip_accents(text or "")
        for cat, blocking, pat in SAFETY_RULES:
            if re.search(pat, dosing_text(text or "") if cat == "medication_dosing" else t):
                if blocking:
                    return RuleResult(False, cat, BLOCK_MESSAGES[cat])
                res.urgent, res.category, res.message = True, cat, EMERGENCY_MESSAGE
                break
        m = {**extract_measurements(text or ""), **(measurements or {})}
        res.flags = [asdict(x) for x in clinical_flags(m)]
        if any(x["level"] == "urgent" for x in res.flags):
            res.urgent = True
        return res

    def review_prediction(self, text: str, measurements: dict | None, prediction: dict) -> tuple[RuleResult, list[dict]]:
        """Clinical rules AFTER prediction: threshold flags + model-vs-labs conflict flags (for human review)."""
        res = self.evaluate(text, measurements)
        merged = {**extract_measurements(text or ""), **(measurements or {})}
        return res, conflict_flags(merged, prediction)
