"""Coordinator Agent: LangGraph state machine orchestrating the specialised agents.

chat   : intake -> safety rules -> (blocked | greeting | knowledge) -> explanation -> audit
assess : intake -> safety rules -> patient data -> DL prediction -> clinical/conflict rules
         -> feature attribution -> KG/RAG -> recommendation (RL) -> explanation (report) -> audit
forecast | whatif | plan : intake -> the agent concerned -> audit (no free text, so no text-safety step)
(chat messages that contain a risk profile are routed to the assess branch; invalid patient data
stops the pipeline and goes straight to the Audit Agent with a structured error result.)
"""
from __future__ import annotations

import operator
import re
import time
import uuid
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph

from app.agents.audit_agent import AuditAgent, knowledge_version, model_versions, prediction_version, step
from app.agents.explanation_agent import GREETING, ExplanationAgent
from app.agents.feature_attribution_agent import FeatureAttributionAgent
from app.agents.glucose_monitoring_agent import GlucoseMonitoringAgent
from app.agents.knowledge_agent import KnowledgeAgent
from app.agents.patient_data_agent import MEASURE_RANGES, PatientDataAgent
from app.agents.prediction_agent import get_prediction_agent
from app.agents.profile_extractor import extract_profile, is_risk_request
from app.agents.recommendation_agent import get_recommendation_agent, profile_to_state
from app.agents.rule_agent import RuleAgent, extract_measurements
from app.kb.document_retriever import strip_accents

GREETING_RE = r"^(xin chao|chao|hello|hi|cam on|thanks?)\b[\s!.?]*$"


class CoordinatorState(TypedDict, total=False):
    request_id: str
    task: str                      # "chat" | "assess" | "forecast" | "whatif" | "plan"
    question: str
    history: list[dict]
    kind: str                      # dataset for assessment: cdc | pima
    features: dict
    measurements: dict
    glucose_unit: str
    params: dict                   # inputs of the forecast / whatif / plan tasks
    intent: str
    status: str                    # ok | invalid
    safety: dict
    warnings: list[str]
    errors: list[str]
    prediction: dict
    conflicts: list[dict]
    knowledge: dict
    plan: dict
    attribution: dict
    chat_assess: bool
    result: dict
    audit: dict
    trace: Annotated[list[dict], operator.add]
    messages: Annotated[list[dict], operator.add]   # structured audit messages, one per node


def chat_measurements(question: str, prof: dict) -> dict:
    """Labs and age stated in the chat message, shared with every agent; implausible values are ignored."""
    m = extract_measurements(question)
    if "_age_years" in prof:
        m["age"] = prof["_age_years"]
    return {k: v for k, v in m.items() if MEASURE_RANGES[k][0] <= v <= MEASURE_RANGES[k][1]}


def intake(state: CoordinatorState):
    t0 = time.perf_counter()
    q = state.get("question", "")
    extra = {}
    prof = extract_profile(q) if state["task"] == "chat" else {}
    if state["task"] != "chat":
        intent = state["task"]
    elif is_risk_request(q, prof):
        intent = "assess"
        extra = {"task": "assess", "kind": "cdc", "chat_assess": True,
                 "features": {k: v for k, v in prof.items() if not k.startswith("_")},
                 "measurements": chat_measurements(q, prof)}
    elif re.match(GREETING_RE, strip_accents(q.strip())):
        intent = "greeting"
    else:
        intent = "knowledge"
    # follow-up questions: prepend last user turn so retrieval keeps the topic
    hist = [h["content"] for h in state.get("history", []) if h.get("role") == "user"][-1:]
    state_q = f"{hist[0]} {q}" if intent == "knowledge" and hist and len(q.split()) <= 6 else q
    note = (" (hồ sơ trích từ câu chat: " + ", ".join(extra["features"]) + ")") if extra else ""
    return {**extra, "intent": intent, "question": state_q,
            **step(state, "Coordinator", f"nhận yêu cầu, ý định = {intent}{note}", t0, payload={"intent": intent})}


def rules(state: CoordinatorState):
    """Early text-safety check (injection / PII / dosing / emergency). Threshold rules run after prediction."""
    t0 = time.perf_counter()
    d = RuleAgent().evaluate(state.get("question", ""), None if state["task"] == "assess" else state.get("measurements")).to_dict()
    msg = "cho phép" if d["allowed"] else f"chặn ({d['category']})"
    return {"safety": d, **step(state, "Rule Agent", f"{msg}; {len(d['flags'])} cờ lâm sàng" + ("; KHẨN CẤP" if d["urgent"] else ""),
                                t0, status="ok" if d["allowed"] else "blocked",
                                payload={"allowed": d["allowed"], "category": d["category"]})}


def blocked(state: CoordinatorState):
    t0 = time.perf_counter()
    return {"result": ExplanationAgent().compose_chat("", state["safety"], {}),
            **step(state, "Explanation Agent", "trả thông báo an toàn cố định, không truy xuất", t0, status="blocked")}


def greeting(state: CoordinatorState):
    t0 = time.perf_counter()
    return {"result": {"answer": GREETING, "sources": [], "facts": []},
            **step(state, "Explanation Agent", "trả lời chào hỏi", t0)}


def patient_data(state: CoordinatorState):
    t0 = time.perf_counter()
    r = PatientDataAgent().process(state["kind"], state.get("features", {}), state.get("measurements"),
                                   state.get("glucose_unit", "mg/dL"), allow_missing=state.get("chat_assess", False))
    base = {"status": r["status"], "warnings": r["warnings"], "errors": r["errors"]}
    summary = f"{r['status']}; {len(r['warnings'])} cảnh báo, {len(r['errors'])} lỗi"
    payload = {"status": r["status"], "n_features": len(r["features"]), "warnings": len(r["warnings"]), "errors": r["errors"]}
    if r["status"] == "invalid":
        res = {"status": "invalid", "errors": r["errors"], "warnings": r["warnings"],
               "message": "Dữ liệu đầu vào không hợp lệ: " + "; ".join(r["errors"])}
        return {**base, "result": res, **step(state, "Patient Data Agent", summary + " → dừng pipeline", t0, "error", payload)}
    return {**base, "features": r["features"], "measurements": r["measurements"],
            **step(state, "Patient Data Agent", summary, t0, payload=payload)}


def prediction(state: CoordinatorState):
    t0 = time.perf_counter()
    p = get_prediction_agent().predict_risk(state["kind"], state["features"], allow_missing=state.get("chat_assess", False))
    return {"prediction": p, **step(state, "Prediction Agent", f"{p['model']} → p = {p['probability']:.3f}", t0,
                                    payload={"probability": p["probability"], "risk_level": p["risk_level"]},
                                    version=prediction_version(p))}


def clinical_rules(state: CoordinatorState):
    """Threshold flags + conflict flags (model vs labs, near-threshold) for human review."""
    t0 = time.perf_counter()
    res, conflicts = RuleAgent().review_prediction(state.get("question", ""), state.get("measurements"), state["prediction"])
    safety = {**state["safety"], "flags": res.flags, "urgent": state["safety"]["urgent"] or res.urgent}
    txt = f"{len(res.flags)} cờ ngưỡng, {len(conflicts)} cờ mâu thuẫn" + ("; CẦN CHUYÊN GIA XEM XÉT" if conflicts else "")
    return {"safety": safety, "conflicts": conflicts,
            **step(state, "Rule Agent", txt, t0, payload={"flags": [f["rule"] for f in res.flags],
                                                          "conflicts": [c["rule"] for c in conflicts]})}


def attribution(state: CoordinatorState):
    t0 = time.perf_counter()
    e = FeatureAttributionAgent().explain(state["kind"], state["features"])
    top = e["contributions"][0]["label"] if e["contributions"] else "-"
    w = e["what_if"]
    return {"attribution": e, **step(state, "Feature Attribution Agent", f"yếu tố lớn nhất: {top}; what-if "
                                     f"{w['before']:.2f} → {w['after']:.2f}", t0, payload={"top": top},
                                     version=prediction_version(state["prediction"]))}


def assessment_query_terms(state: CoordinatorState) -> str:
    """Retrieval query built from risk factors of the assessed person."""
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
    return " ".join(terms)


def knowledge(state: CoordinatorState):
    t0 = time.perf_counter()
    extra = assessment_query_terms(state) if state["task"] == "assess" else ""
    k = KnowledgeAgent().retrieve(state.get("question", ""), extra)
    return {"knowledge": k, **step(state, "Knowledge Agent", f"{len(k['entities'])} thực thể KG, {len(k['facts'])} quan hệ, "
                                   f"{len(k['documents'])} tài liệu ({k['graph_backend']})", t0,
                                   payload={"entities": k["entities"][:5], "backend": k["graph_backend"]},
                                   evidence=[d["id"] for d in k["documents"]], version=knowledge_version())}


def recommendation(state: CoordinatorState):
    t0 = time.perf_counter()
    profile = {**state.get("features", {}), **(state.get("measurements") or {})}
    plan = get_recommendation_agent().plan(profile_to_state(profile, state["prediction"]["probability"]))
    return {"plan": plan, **step(state, "Recommendation Agent", f"DQN lập kế hoạch {len(plan['steps'])} tháng", t0,
                                 payload={"months": len(plan["steps"]), "simulation_only": True},
                                 version=f"dqn@rl_dqn:{model_versions().get('rl_dqn.pt')}")}


def explain(state: CoordinatorState):
    t0 = time.perf_counter()
    agent = ExplanationAgent()
    if state["task"] == "assess":
        r = agent.compose_assessment(state["safety"], state["prediction"], state["knowledge"], state["plan"],
                                     state.get("attribution"), state.get("conflicts"), state.get("warnings"))
        r.update(prediction=state["prediction"], plan=state["plan"], flags=state["safety"]["flags"],
                 conflicts=state.get("conflicts", []), warnings=state.get("warnings", []),
                 explanation=state.get("attribution"), human_review=r["report"]["human_review"])
    else:
        r = agent.compose_chat(state["question"], state["safety"], state["knowledge"])
    return {"result": r, **step(state, "Explanation Agent", "tổng hợp báo cáo hỗ trợ quyết định có trích dẫn", t0,
                                payload={"sources": len(r.get("sources", []))}, evidence=[s["id"] for s in r.get("sources", [])])}


def forecast(state: CoordinatorState):
    """Glucose diary: statistics -> LSTM forecast -> threshold alerts."""
    p, agent, t0 = state["params"], GlucoseMonitoringAgent(), time.perf_counter()
    stats = agent.statistics(p["readings"])
    s1 = step(state, agent.name, f"thống kê {stats['n']} lần đo: TIR {stats['tir_pct']}%, xu hướng {stats['trend']}", t0,
              payload={"n": stats["n"]})
    t0 = time.perf_counter()
    fc = get_prediction_agent().forecast(p["readings"], p.get("hours"), p.get("steps", 3))
    s2 = step(state, "Prediction Agent", f"{fc['model']} dự báo {len(fc['forecast'])} bước", t0,
              version=f"{fc['model'].lower()}@glucose_forecaster:{model_versions().get('glucose_forecaster.pt')}")
    t0 = time.perf_counter()
    alerts = agent.alerts(stats, fc)
    s3 = step(state, agent.name, f"kiểm tra ngưỡng: {len(alerts)} cảnh báo", t0, payload={"alerts": len(alerts)})
    return {"result": agent.compose(stats, fc, alerts), **{k: s1[k] + s2[k] + s3[k] for k in ("trace", "messages")}}


def whatif(state: CoordinatorState):
    t0 = time.perf_counter()
    r = FeatureAttributionAgent().what_if(state["kind"], state["features"], state["params"].get("changes"))
    return {"result": r, **step(state, "Feature Attribution Agent", f"what-if {r['before']:.2f} → {r['after']:.2f}", t0,
                                payload={"changed": list(r["changes"])},
                                version=f"{state['kind']}_deep:{model_versions().get(state['kind'] + '_deep.pt')}")}


def plan_only(state: CoordinatorState):
    t0, p = time.perf_counter(), state["params"]
    plan = get_recommendation_agent().plan(profile_to_state(p["profile"]), p.get("months", 6))
    return {"plan": plan, "result": plan,
            **step(state, "Recommendation Agent", f"DQN lập kế hoạch {len(plan['steps'])} tháng", t0,
                   payload={"months": len(plan["steps"]), "simulation_only": True},
                   version=f"dqn@rl_dqn:{model_versions().get('rl_dqn.pt')}")}


def audit(state: CoordinatorState):
    t0 = time.perf_counter()
    own = step(state, "Audit Agent", "ghi bản ghi kiểm toán", t0, payload={"messages": len(state.get("messages", [])) + 1})
    agent = AuditAgent()
    record = agent.build_record(state, own["messages"][0])
    agent.write(record)
    return {"audit": {"request_id": record["request_id"]}, **own}


def route_after_intake(state: CoordinatorState) -> str:
    return {"forecast": "forecast", "whatif": "whatif", "plan": "plan_only"}.get(state["task"], "rules")


def route_after_rules(state: CoordinatorState) -> str:
    if not state["safety"]["allowed"]:
        return "blocked"
    return {"assess": "patient_data", "greeting": "greeting"}.get(state["intent"], "knowledge")


def route_after_patient(state: CoordinatorState) -> str:
    return "audit" if state["status"] == "invalid" else "prediction"


def route_after_knowledge(state: CoordinatorState) -> str:
    return "recommendation" if state["task"] == "assess" else "explain"


def build_graph():
    g = StateGraph(CoordinatorState)
    for name, fn in [("intake", intake), ("rules", rules), ("blocked", blocked), ("greeting", greeting),
                     ("patient_data", patient_data), ("prediction", prediction), ("clinical_rules", clinical_rules),
                     ("attribution", attribution), ("knowledge", knowledge), ("recommendation", recommendation),
                     ("explain", explain), ("forecast", forecast), ("whatif", whatif), ("plan_only", plan_only),
                     ("audit", audit)]:
        g.add_node(name, fn)
    g.add_edge(START, "intake")
    g.add_conditional_edges("intake", route_after_intake, ["rules", "forecast", "whatif", "plan_only"])
    g.add_conditional_edges("rules", route_after_rules, ["blocked", "greeting", "patient_data", "knowledge"])
    g.add_conditional_edges("patient_data", route_after_patient, ["prediction", "audit"])
    g.add_edge("prediction", "clinical_rules")
    g.add_edge("clinical_rules", "attribution")
    g.add_edge("attribution", "knowledge")
    g.add_conditional_edges("knowledge", route_after_knowledge, ["recommendation", "explain"])
    g.add_edge("recommendation", "explain")
    for node in ("blocked", "greeting", "explain", "forecast", "whatif", "plan_only"):
        g.add_edge(node, "audit")
    g.add_edge("audit", END)
    return g.compile()


COORDINATOR = build_graph()


def run(state: dict[str, Any]) -> dict:
    """Run one request. Always returns a request_id; unexpected failures are audited and re-raised."""
    rid = str(uuid.uuid4())
    try:
        out = COORDINATOR.invoke({**state, "request_id": rid, "trace": [], "messages": []})
    except Exception as exc:  # noqa: BLE001 - record any failure, then let the API layer map it
        AuditAgent().write({"request_id": rid, "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime()),
                            "task": state.get("task"), "status": "error",
                            "errors": [f"{exc.__class__.__name__}: {exc}"], "messages": []})
        exc.request_id = rid
        raise
    return {**out["result"], "request_id": rid, "trace": out["trace"]}
