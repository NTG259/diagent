"""Coordinator Agent: LangGraph state machine orchestrating the specialised agents.

chat   : intake -> rules -> (blocked | greeting | knowledge) -> consultant
assess : intake -> rules -> prediction -> explanation -> knowledge -> recommendation -> consultant
(chat messages that contain a risk profile are routed to the assess branch)
"""
from __future__ import annotations

import operator
import re
import time
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph

from app.agents import explanation_agent as consultant
from app.agents.feature_attribution_agent import FeatureAttributionAgent
from app.agents.knowledge_agent import KnowledgeAgent
from app.agents.profile_extractor import extract_profile, is_risk_request
from app.agents.prediction_agent import get_prediction_agent
from app.agents.recommendation_agent import get_recommendation_agent, profile_to_state
from app.agents.rule_agent import RuleAgent
from app.kb.document_retriever import strip_accents

GREETING_RE = r"^(xin chao|chao|hello|hi|cam on|thanks?)\b[\s!.?]*$"


class CoordinatorState(TypedDict, total=False):
    task: str                      # "chat" | "assess"
    question: str
    history: list[dict]
    kind: str                      # dataset for assessment: cdc | pima
    features: dict
    measurements: dict
    intent: str
    safety: dict
    prediction: dict
    knowledge: dict
    plan: dict
    explanation: dict
    chat_assess: bool
    result: dict
    trace: Annotated[list[dict], operator.add]


def _t(agent: str, action: str, t0: float) -> list[dict]:
    return [{"agent": agent, "action": action, "ms": round((time.perf_counter() - t0) * 1000, 1)}]


def intake(state: CoordinatorState):
    t0 = time.perf_counter()
    q = state.get("question", "")
    extra = {}
    prof = extract_profile(q) if state["task"] == "chat" else {}
    if state["task"] == "assess":
        intent = "assess"
    elif is_risk_request(q, prof):
        intent = "assess"
        extra = {"task": "assess", "kind": "cdc", "chat_assess": True,
                 "features": {k: v for k, v in prof.items() if not k.startswith("_")},
                 "measurements": {"age": prof["_age_years"]} if "_age_years" in prof else {}}
    elif re.match(GREETING_RE, strip_accents(q.strip())):
        intent = "greeting"
    else:
        intent = "knowledge"
    # follow-up questions: prepend last user turn so retrieval keeps the topic
    hist = [h["content"] for h in state.get("history", []) if h.get("role") == "user"][-1:]
    if intent == "knowledge" and hist and len(q.split()) <= 6:
        state_q = f"{hist[0]} {q}"
    else:
        state_q = q
    note = (" (hồ sơ trích từ câu chat: " + ", ".join(extra["features"]) + ")") if extra else ""
    return {**extra, "intent": intent, "question": state_q,
            "trace": _t("Coordinator", f"nhận yêu cầu, ý định = {intent}{note}", t0)}


def rules(state: CoordinatorState):
    t0 = time.perf_counter()
    res = RuleAgent().evaluate(state.get("question", ""), state.get("measurements"))
    d = res.to_dict()
    msg = "cho phép" if d["allowed"] else f"chặn ({d['category']})"
    return {"safety": d, "trace": _t("Rule Agent", f"{msg}; {len(d['flags'])} cờ lâm sàng"
                                     + ("; KHẨN CẤP" if d["urgent"] else ""), t0)}


def blocked(state: CoordinatorState):
    t0 = time.perf_counter()
    return {"result": consultant.compose_chat("", state["safety"], {}),
            "trace": _t("Explanation Agent", "trả thông báo an toàn cố định, không truy xuất", t0)}


def greeting(state: CoordinatorState):
    t0 = time.perf_counter()
    return {"result": {"answer": consultant.GREETING, "sources": [], "facts": []},
            "trace": _t("Explanation Agent", "trả lời chào hỏi", t0)}


def prediction(state: CoordinatorState):
    t0 = time.perf_counter()
    p = get_prediction_agent().predict_risk(state["kind"], state["features"],
                                            allow_missing=state.get("chat_assess", False))
    return {"prediction": p, "trace": _t("Prediction Agent", f"{p['model']} → p = {p['probability']:.3f}", t0)}


def explanation(state: CoordinatorState):
    t0 = time.perf_counter()
    e = FeatureAttributionAgent().explain(state["kind"], state["features"])
    top = e["contributions"][0]["label"] if e["contributions"] else "-"
    w = e["what_if"]
    return {"explanation": e, "trace": _t("Feature Attribution Agent", f"yếu tố lớn nhất: {top}; what-if "
                                          f"{w['before']:.2f} → {w['after']:.2f}", t0)}


def knowledge(state: CoordinatorState):
    t0 = time.perf_counter()
    extra = ""
    if state["task"] == "assess":  # build a retrieval query from risk factors
        f = state.get("features", {})
        terms = ["nguy cơ đái tháo đường típ 2", "phòng ngừa thay đổi lối sống"]
        if f.get("BMI", 0) >= 23:
            terms.append("thừa cân béo phì giảm cân")
        if f.get("HighBP"):
            terms.append("tăng huyết áp")
        if f.get("PhysActivity") == 0:
            terms.append("ít vận động")
        if f.get("Glucose") or (state.get("measurements") or {}).get("glucose_fasting"):
            terms.append("glucose lúc đói tiền đái tháo đường")
        extra = " ".join(terms)
    k = KnowledgeAgent().retrieve(state.get("question", ""), extra)
    return {"knowledge": k, "trace": _t("Knowledge Agent", f"{len(k['entities'])} thực thể KG, {len(k['facts'])} quan hệ, "
                                        f"{len(k['documents'])} tài liệu ({k['graph_backend']})", t0)}


def recommendation(state: CoordinatorState):
    t0 = time.perf_counter()
    profile = {**state.get("features", {}), **(state.get("measurements") or {})}
    st = profile_to_state(profile, state["prediction"]["probability"])
    plan = get_recommendation_agent().plan(st)
    return {"plan": plan, "trace": _t("Recommendation Agent", f"DQN lập kế hoạch {len(plan['steps'])} tháng", t0)}


def respond(state: CoordinatorState):
    t0 = time.perf_counter()
    if state["task"] == "assess":
        r = consultant.compose_assessment(state["safety"], state["prediction"], state["knowledge"], state["plan"],
                                          state.get("explanation"))
        r.update(prediction=state["prediction"], plan=state["plan"], flags=state["safety"]["flags"],
                 explanation=state.get("explanation"))
    else:
        r = consultant.compose_chat(state["question"], state["safety"], state["knowledge"])
    return {"result": r, "trace": _t("Explanation Agent", "tổng hợp câu trả lời có trích dẫn", t0)}


def route_after_rules(state: CoordinatorState) -> str:
    if not state["safety"]["allowed"]:
        return "blocked"
    return {"assess": "prediction", "greeting": "greeting"}.get(state["intent"], "knowledge")


def route_after_knowledge(state: CoordinatorState) -> str:
    return "recommendation" if state["task"] == "assess" else "consultant"


def build_graph():
    g = StateGraph(CoordinatorState)
    for name, fn in [("intake", intake), ("rules", rules), ("blocked", blocked), ("greeting", greeting),
                     ("prediction", prediction), ("explanation", explanation), ("knowledge", knowledge),
                     ("recommendation", recommendation), ("consultant", respond)]:
        g.add_node(name, fn)
    g.add_edge(START, "intake")
    g.add_edge("intake", "rules")
    g.add_conditional_edges("rules", route_after_rules, ["blocked", "greeting", "prediction", "knowledge"])
    g.add_edge("prediction", "explanation")
    g.add_edge("explanation", "knowledge")
    g.add_conditional_edges("knowledge", route_after_knowledge, ["recommendation", "consultant"])
    g.add_edge("recommendation", "consultant")
    for end in ("blocked", "greeting", "consultant"):
        g.add_edge(end, END)
    return g.compile()


COORDINATOR = build_graph()


def run(state: dict[str, Any]) -> dict:
    out = COORDINATOR.invoke({**state, "trace": []})
    return {**out["result"], "trace": out["trace"]}
