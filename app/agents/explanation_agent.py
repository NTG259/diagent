"""Explanation Agent: evidence-grounded decision-support report.

Combines prediction + rule results (+ conflict flags) + retrieved evidence + plan + limitations into
(1) a structured `report` (sections prediction / rule_results / evidence / plan / limitations /
human_review) and (2) the Vietnamese markdown `answer` shown in the UI, with numbered citations.
Extractive by default; an optional LLM only rewrites the chat answer. Unreviewed web/PDF sources
are always labelled and shown with their URL.
"""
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
LIMITATIONS = [
    "Điểm nguy cơ do mô hình học từ dữ liệu khảo sát/nghiên cứu (CDC BRFSS, Pima), không phải chẩn đoán.",
    "Kế hoạch can thiệp do DQN huấn luyện trên môi trường mô phỏng, chỉ mang tính minh họa.",
    "Giải thích đặc trưng (occlusion) mô tả hành vi của mô hình, không khẳng định quan hệ nhân quả.",
    DISCLAIMER,
]
SOURCE_LABEL = {"manual": "tài liệu tổng hợp đã kiểm duyệt", "web": "nguồn web chưa kiểm duyệt",
                "pdf": "tài liệu PDF chưa kiểm duyệt"}


def fact_to_text(f: dict) -> str:
    extra = ", ".join(str(v) for v in f.get("props", {}).values())
    return f"{f['head']} — {REL_VI.get(f['rel'], f['rel'])} — {f['tail']}" + (f" ({extra})" if extra else "")


def source_label(d: dict) -> str:
    kind = d.get("source_type", "manual")
    if d.get("reviewed", kind == "manual"):
        return SOURCE_LABEL["manual"] if kind == "manual" else f"{kind} đã kiểm duyệt"
    return SOURCE_LABEL.get(kind, "nguồn chưa kiểm duyệt")


def _sources(docs):
    return [{"n": i + 1, "id": d["id"], "title": d["title"], "source": d["source"], "url": d["url"],
             "score": d.get("score"), "source_type": d.get("source_type", "manual"),
             "reviewed": d.get("reviewed", d.get("source_type", "manual") == "manual"), "label": source_label(d)}
            for i, d in enumerate(docs)]


def _source_lines(sources: list[dict]) -> list[str]:
    """Markdown block listing sources with label + URL; warns when any source is unreviewed."""
    if not sources:
        return []
    out = ["**Nguồn tham khảo:**\n" + "\n".join(
        f"- [{s['n']}] {s['title']} — {s['source']} ({s['label']}) {s['url']}" for s in sources)]
    unrev = [str(s["n"]) for s in sources if not s["reviewed"]]
    if unrev:
        out.append(f"_Lưu ý: nguồn [{', '.join(unrev)}] lấy từ web/PDF chưa được chuyên gia kiểm duyệt; "
                   "hãy đối chiếu với bác sĩ hoặc tài liệu chính thức._")
    return out


class ExplanationAgent:
    name = "Explanation Agent"

    def compose_chat(self, question: str, safety: dict, knowledge: dict) -> dict:
        if not safety["allowed"]:
            return {"answer": safety["message"], "sources": [], "facts": []}
        docs = knowledge.get("documents", []) if knowledge else []
        parts = []
        if safety.get("category") == "emergency":
            parts.append("**Cảnh báo:** " + safety["message"])
        for fl in safety.get("flags", []):
            parts.append(f"- {fl['message']}")
        missing = knowledge.get("missing_aspect") if knowledge else None
        if missing:
            parts.append(f"Cơ sở tri thức có tài liệu về chủ đề này nhưng chưa có thông tin về **{missing}**, nên tôi không "
                         "trả lời để tránh thông tin thiếu căn cứ. Bạn nên hỏi bác sĩ hoặc dược sĩ.")
            return {"answer": "\n\n".join(parts), "sources": [], "facts": []}
        if not docs:
            parts.append("Tôi chưa tìm thấy tài liệu phù hợp trong cơ sở tri thức cho câu hỏi này, nên không đưa ra câu "
                         "trả lời để tránh thông tin thiếu căn cứ. Bạn có thể hỏi cụ thể hơn về đái tháo đường.")
            return {"answer": "\n\n".join(parts), "sources": [], "facts": []}
        idx = {d["id"]: i + 1 for i, d in enumerate(docs)}
        body = " ".join(f"{s['sentence']} [{idx[s['doc_id']]}]" for s in knowledge["sentences"])
        facts = [fact_to_text(f) for f in knowledge.get("facts", [])[:6]]
        llm = llm_client.rewrite(question, body, facts)
        parts.append(llm or body)
        if facts:
            parts.append("**Quan hệ liên quan trong đồ thị tri thức:**\n" + "\n".join(f"- {x}" for x in facts))
        sources = _sources(docs)
        parts += _source_lines(sources)
        parts.append(f"_{DISCLAIMER}_")
        return {"answer": "\n\n".join(parts), "sources": sources, "facts": facts,
                "generator": "llm" if llm else "extractive"}

    def compose_assessment(self, safety: dict, prediction: dict, knowledge: dict, plan: dict,
                           attribution: dict | None = None, conflicts: list | None = None,
                           warnings: list | None = None) -> dict:
        p, conflicts, warnings = prediction, conflicts or [], warnings or []
        docs = knowledge.get("documents", [])
        sources = _sources(docs)
        idx = {d["id"]: i + 1 for i, d in enumerate(docs)}
        evidence = [{"claim": s["sentence"], "source_n": idx[s["doc_id"]], "doc_id": s["doc_id"]}
                    for s in knowledge.get("sentences", [])[:3]]
        facts = [fact_to_text(f) for f in knowledge.get("facts", [])[:6]]
        review = {"required": bool(conflicts), "reasons": [c["message"] for c in conflicts]}
        report = {
            "prediction": {k: p[k] for k in ("dataset", "model", "probability", "threshold", "positive", "risk_level",
                                             "model_test_metrics", "imputed_features")},
            "rule_results": safety.get("flags", []), "conflicts": conflicts,
            "feature_attribution": attribution, "evidence": {"passages": evidence, "kg_facts": facts, "sources": sources},
            "plan": plan["steps"] if plan else [], "limitations": LIMITATIONS, "human_review": review,
            "input_warnings": warnings,
        }
        return {"answer": self._assessment_markdown(report, safety, p, plan, attribution, conflicts, warnings, sources),
                "sources": sources, "facts": facts, "report": report}

    @staticmethod
    def _assessment_markdown(report, safety, p, plan, attribution, conflicts, warnings, sources) -> str:
        lines = []
        if conflicts:
            lines.append("**Cần chuyên gia y tế xem xét:**\n" + "\n".join(f"- {c['message']}" for c in conflicts))
        lines.append(f"**Kết quả mô hình {p['model']} ({p['dataset'].upper()}):** xác suất {p['probability'] * 100:.1f}% — "
                     f"nguy cơ **{p['risk_level']}** (ngưỡng chọn trên tập validation: {p['threshold']:.2f}).")
        if p.get("imputed_features"):
            lines.append(f"_Có {len(p['imputed_features'])} chỉ số chưa được cung cấp nên được điền bằng trung vị "
                         "dữ liệu huấn luyện; dùng tab Đánh giá nguy cơ để nhập đầy đủ._")
        if warnings:
            lines.append("**Lưu ý về dữ liệu đầu vào (Patient Data Agent):**\n" + "\n".join(f"- {w}" for w in warnings))
        if attribution:
            up = [c for c in attribution["contributions"] if c["delta"] > 0]
            if up:
                lines.append("**Yếu tố làm tăng điểm nguy cơ nhiều nhất (Feature Attribution Agent):**\n" + "\n".join(
                    f"- {c['label']} = {c['value']:g} (điển hình {c['typical']:g}): +{c['delta'] * 100:.1f} điểm %"
                    for c in up[:4]))
            w = attribution["what_if"]
            lines.append(f"**Mô phỏng what-if:** nếu {w['scenario']}, điểm nguy cơ của mô hình thay đổi từ "
                         f"{w['before'] * 100:.1f}% xuống **{w['after'] * 100:.1f}%**.")
        if safety.get("flags"):
            lines.append("**Đối chiếu luật lâm sàng (Rule Agent):**\n" + "\n".join(f"- {f['message']}" for f in safety["flags"]))
        if plan:
            lines.append("**Kế hoạch can thiệp gợi ý (Recommendation Agent – DQN, mô phỏng):**\n" + "\n".join(
                f"- Tháng {s['month']}: {s['action']}" + (" *(bắt buộc theo luật an toàn)*" if s["masked_by_rule"] else "")
                for s in plan["steps"]))
        ev = report["evidence"]["passages"]
        if ev:
            lines.append("**Bằng chứng liên quan (Knowledge Agent):** " + " ".join(f"{e['claim']} [{e['source_n']}]" for e in ev))
        lines += _source_lines(sources)
        lines.append("Khuyến nghị: nếu nguy cơ từ trung bình trở lên hoặc có chỉ số vượt ngưỡng, hãy xét nghiệm glucose "
                     "lúc đói hoặc HbA1c tại cơ sở y tế.")
        lines.append("**Giới hạn:**\n" + "\n".join(f"- {x}" for x in report["limitations"][:3]))
        lines.append(f"_{DISCLAIMER}_")
        return "\n\n".join(lines)
