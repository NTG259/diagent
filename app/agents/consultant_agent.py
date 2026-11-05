"""Consultant (Response) Agent: turns the outputs of the other agents into one Vietnamese
answer with numbered citations. Extractive by default; optional LLM rewriting."""
from __future__ import annotations

from app import llm_client

REL_VI = {"HAS_TYPE": "có thể", "HAS_SYMPTOM": "có triệu chứng", "INCREASES_RISK": "làm tăng nguy cơ",
          "DIAGNOSES": "dùng để chẩn đoán", "HAS_COMPLICATION": "có biến chứng", "REDUCES_RISK": "giảm nguy cơ",
          "PREVENTS": "phòng ngừa", "DETECTS": "phát hiện", "MONITORS": "theo dõi", "TREATS": "điều trị",
          "MAY_CAUSE": "có thể gây", "MANAGES": "xử trí", "WORSENS": "làm nặng thêm", "LEADS_TO": "dẫn tới",
          "PROGRESSES_TO": "có thể tiến triển thành"}
DISCLAIMER = ("Thông tin chỉ nhằm mục đích giáo dục sức khỏe, không thay thế chẩn đoán hay chỉ định của bác sĩ.")
GREETING = ("Xin chào! Tôi là trợ lý tư vấn đái tháo đường. Bạn có thể hỏi về triệu chứng, chẩn đoán, dinh dưỡng, "
            "vận động, theo dõi đường huyết, hoặc dùng tab Đánh giá nguy cơ để nhận phân tích từ các agent.")


def fact_to_text(f: dict) -> str:
    extra = ", ".join(str(v) for v in f.get("props", {}).values())
    return f"{f['head']} — {REL_VI.get(f['rel'], f['rel'])} — {f['tail']}" + (f" ({extra})" if extra else "")


def _sources(docs):
    return [{"n": i + 1, "id": d["id"], "title": d["title"], "source": d["source"], "url": d["url"],
             "score": d.get("score")} for i, d in enumerate(docs)]


def compose_chat(question: str, safety: dict, knowledge: dict) -> dict:
    if not safety["allowed"]:
        return {"answer": safety["message"], "sources": [], "facts": []}
    docs = knowledge.get("documents", []) if knowledge else []
    parts = []
    if safety.get("category") == "emergency":
        parts.append("**Cảnh báo:** " + safety["message"])
    for fl in safety.get("flags", []):
        parts.append(f"- {fl['message']}")
    if not docs:
        parts.append("Tôi chưa tìm thấy tài liệu phù hợp trong cơ sở tri thức cho câu hỏi này, nên không đưa ra câu trả lời "
                     "để tránh thông tin thiếu căn cứ. Bạn có thể hỏi cụ thể hơn về đái tháo đường.")
        return {"answer": "\n\n".join(parts), "sources": [], "facts": []}
    idx = {d["id"]: i + 1 for i, d in enumerate(docs)}
    body = " ".join(f"{s['sentence']} [{idx[s['doc_id']]}]" for s in knowledge["sentences"])
    facts = [fact_to_text(f) for f in knowledge.get("facts", [])[:6]]
    llm = llm_client.rewrite(question, body, facts)
    parts.append(llm or body)
    if facts:
        parts.append("**Quan hệ liên quan trong đồ thị tri thức:**\n" + "\n".join(f"- {x}" for x in facts))
    parts.append(f"_{DISCLAIMER}_")
    return {"answer": "\n\n".join(parts), "sources": _sources(docs), "facts": facts,
            "generator": "llm" if llm else "extractive"}


def compose_assessment(safety: dict, prediction: dict, knowledge: dict, plan: dict,
                       expl: dict | None = None) -> dict:
    p = prediction
    lines = [f"**Kết quả mô hình {p['model']} ({p['dataset'].upper()}):** xác suất {p['probability'] * 100:.1f}% — "
             f"nguy cơ **{p['risk_level']}** (ngưỡng chọn trên tập validation: {p['threshold']:.2f})."]
    if prediction.get("imputed_features"):
        lines.append(f"_Có {len(prediction['imputed_features'])} chỉ số chưa được cung cấp nên được điền bằng trung vị "
                     "dữ liệu huấn luyện; dùng tab Đánh giá nguy cơ để nhập đầy đủ._")
    if expl:
        up = [c for c in expl["contributions"] if c["delta"] > 0]
        if up:
            lines.append("**Yếu tố làm tăng điểm nguy cơ nhiều nhất (Explanation Agent):**\n" + "\n".join(
                f"- {c['label']} = {c['value']:g} (điển hình {c['typical']:g}): +{c['delta'] * 100:.1f} điểm %"
                for c in up[:4]))
        w = expl["what_if"]
        lines.append(f"**Mô phỏng what-if:** nếu {w['scenario']}, điểm nguy cơ của mô hình thay đổi từ "
                     f"{w['before'] * 100:.1f}% xuống **{w['after'] * 100:.1f}%**.")
    if safety.get("flags"):
        lines.append("**Đối chiếu luật lâm sàng (Rule Agent):**\n" + "\n".join(f"- {f['message']}" for f in safety["flags"]))
    if plan:
        lines.append("**Kế hoạch can thiệp gợi ý (Recommendation Agent – DQN, mô phỏng):**\n" + "\n".join(
            f"- Tháng {s['month']}: {s['action']}" + (" *(bắt buộc theo luật an toàn)*" if s["masked_by_rule"] else "")
            for s in plan["steps"]))
    docs = knowledge.get("documents", [])
    if knowledge.get("sentences"):
        idx = {d["id"]: i + 1 for i, d in enumerate(docs)}
        lines.append("**Kiến thức liên quan (Knowledge Agent):** " +
                     " ".join(f"{s['sentence']} [{idx[s['doc_id']]}]" for s in knowledge["sentences"][:3]))
    lines.append("Khuyến nghị: nếu nguy cơ từ trung bình trở lên hoặc có chỉ số vượt ngưỡng, hãy xét nghiệm glucose "
                 "lúc đói hoặc HbA1c tại cơ sở y tế.")
    lines.append(f"_{DISCLAIMER}_")
    return {"answer": "\n\n".join(lines), "sources": _sources(docs),
            "facts": [fact_to_text(f) for f in knowledge.get("facts", [])[:6]]}
