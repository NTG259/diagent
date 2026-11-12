"""FastAPI entry point: REST API for the multi-agent system + static web UI.

Run: uvicorn app.main:app --port 8000   (then open http://localhost:8000)
"""
from __future__ import annotations

import logging

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app import config
from app.agents import coordinator_graph
from app.agents.audit_agent import find_record
from app.agents.feature_attribution_agent import FeatureAttributionAgent
from app.agents.glucose_monitoring_agent import GlucoseMonitoringAgent
from app.agents.prediction_agent import age_to_brfss_category
from app.agents.recommendation_agent import get_recommendation_agent, profile_to_state
from app.kb.graph_store import get_graph_store
from app.schemas import AssessRequest, ChatRequest, ForecastRequest, PlanRequest
from ml.common import load_json

logging.basicConfig(level=logging.INFO)
app = FastAPI(title="DiaAgent – Hệ đa agent tư vấn đái tháo đường", version="1.0")
WEB_DIR = config.PROJECT_ROOT / "web"


@app.get("/api/health")
def health():
    models = {p.name: p.exists() for p in [config.MODELS_DIR / n for n in
              ("cdc_deep.pt", "pima_deep.pt", "glucose_forecaster.pt", "rl_dqn.pt")]}
    return {"status": "ok", "graph_backend": get_graph_store().backend, "llm": config.LLM_PROVIDER, "models": models}


@app.post("/api/chat")
def chat(req: ChatRequest):
    return coordinator_graph.run({"task": "chat", "question": req.question,
                                  "history": [m.model_dump() for m in req.history]})


@app.post("/api/assess")
def assess(req: AssessRequest):
    """Raw inputs go to the Patient Data Agent (validation, BMI, unit conversion); invalid -> HTTP 422."""
    try:
        out = coordinator_graph.run({"task": "assess", "kind": req.kind, "features": dict(req.features),
                                     "measurements": dict(req.measurements), "glucose_unit": req.glucose_unit,
                                     "question": ""})
    except FileNotFoundError as exc:
        raise HTTPException(503, "Chưa có mô hình – hãy chạy các script huấn luyện trong ml/") from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    if out.get("status") == "invalid":
        raise HTTPException(422, {"message": out["message"], "errors": out["errors"], "warnings": out["warnings"],
                                  "request_id": out["request_id"], "trace": out["trace"]})
    return out


@app.get("/api/audit/{request_id}")
def audit_record(request_id: str):
    """Audit record (messages, trace, model versions, flags) of one request."""
    rec = find_record(request_id)
    if rec is None:
        raise HTTPException(404, "Không tìm thấy bản ghi kiểm toán cho request_id này")
    return rec


@app.post("/api/forecast")
def forecast(req: ForecastRequest):
    try:
        return GlucoseMonitoringAgent().analyse(req.readings, req.hours, req.steps)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.post("/api/whatif")
def whatif(req: AssessRequest):
    """Custom what-if: `measurements` carries the feature changes to simulate."""
    feats = dict(req.features)
    if req.kind == "cdc" and "AgeYears" in feats:
        feats["Age"] = age_to_brfss_category(feats.pop("AgeYears"))
    return FeatureAttributionAgent().what_if(req.kind, feats, req.measurements or None)


@app.post("/api/plan")
def plan(req: PlanRequest):
    return get_recommendation_agent().plan(profile_to_state(req.profile), req.months)


@app.get("/api/graph")
def graph(entity: str | None = None):
    kg = get_graph_store()
    if entity and entity not in kg.entities:
        linked = kg.link_entities(entity)
        entity = linked[0] if linked else None
    return {"center": entity, **kg.subgraph(entity), "entities": sorted(kg.entities)}


@app.get("/api/metrics")
def metrics():
    """Model evaluation summaries shown on the UI 'Mô hình' panel."""
    out = {}
    for name in ("classifier_cdc", "classifier_pima", "glucose_forecaster", "rl_dqn"):
        try:
            rep = load_json(config.REPORTS_DIR / f"{name}.json")
            rep.pop("histories", None)
            out[name] = rep
        except FileNotFoundError:
            out[name] = None
    return out


app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")


@app.get("/")
def index():
    return FileResponse(WEB_DIR / "index.html")
