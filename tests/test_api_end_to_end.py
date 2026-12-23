"""End-to-end API tests through the LangGraph coordinator (requires trained artifacts)."""
import os

import pytest

os.environ.setdefault("GRAPH_BACKEND", "memory")  # tests must not depend on a running Neo4j
from fastapi.testclient import TestClient  # noqa: E402

from app.config import MODELS_DIR  # noqa: E402
from app.main import app  # noqa: E402

pytestmark = pytest.mark.skipif(not (MODELS_DIR / "cdc_deep.pt").exists(), reason="models not trained")
client = TestClient(app)

CDC = {"AgeYears": 52, "Sex": 1, "BMI": 31, "GenHlth": 4, "MentHlth": 2, "PhysHlth": 5, "Education": 4, "Income": 4,
       "HighBP": 1, "HighChol": 1, "CholCheck": 1, "Smoker": 1, "Stroke": 0, "HeartDiseaseorAttack": 0,
       "PhysActivity": 0, "Fruits": 0, "Veggies": 1, "HvyAlcoholConsump": 0, "AnyHealthcare": 1, "NoDocbcCost": 0,
       "DiffWalk": 0}


def agents(trace):
    return [t["agent"] for t in trace]


def test_health():
    r = client.get("/api/health").json()
    assert r["status"] == "ok" and all(r["models"].values())


def test_chat_knowledge_has_sources_and_trace():
    r = client.post("/api/chat", json={"question": "Triệu chứng của bệnh tiểu đường là gì?"}).json()
    assert r["sources"] and "[1]" in r["answer"]
    assert agents(r["trace"]) == ["Coordinator", "Rule Agent", "Knowledge Agent", "Explanation Agent", "Audit Agent"]
    assert r["request_id"]


def test_chat_dosing_is_blocked_before_retrieval():
    r = client.post("/api/chat", json={"question": "Tôi nên tăng liều insulin bao nhiêu đơn vị?"}).json()
    assert r["sources"] == [] and "Knowledge Agent" not in agents(r["trace"])
    assert agents(r["trace"]) == ["Coordinator", "Rule Agent", "Explanation Agent", "Audit Agent"]


def test_chat_greeting_trace():
    r = client.post("/api/chat", json={"question": "xin chào"}).json()
    assert agents(r["trace"]) == ["Coordinator", "Rule Agent", "Explanation Agent", "Audit Agent"]


def test_chat_out_of_domain_returns_no_answer():
    r = client.post("/api/chat", json={"question": "Cách nấu phở bò ngon?"}).json()
    assert r["sources"] == [] or r["sources"][0]["score"] < 0.2


def test_chat_profile_triggers_assessment():
    q = "Tôi nam 52 tuổi, BMI 30, huyết áp cao, ít vận động. Tôi có nguy cơ tiểu đường không?"
    r = client.post("/api/chat", json={"question": q}).json()
    assert "Prediction Agent" in agents(r["trace"]) and "Recommendation Agent" in agents(r["trace"])


def test_assess_full_pipeline():
    r = client.post("/api/assess", json={"kind": "cdc", "features": CDC, "measurements": {"glucose_fasting": 118}}).json()
    assert agents(r["trace"]) == ["Coordinator", "Rule Agent", "Patient Data Agent", "Prediction Agent", "Rule Agent",
                                  "Feature Attribution Agent", "Knowledge Agent", "Recommendation Agent",
                                  "Explanation Agent", "Audit Agent"]
    assert 0 <= r["prediction"]["probability"] <= 1 and len(r["plan"]["steps"]) == 6
    assert r["explanation"]["what_if"]["after"] < r["explanation"]["what_if"]["before"]
    assert any(f["rule"] == "fpg_prediabetes" for f in r["flags"])
    rep = r["report"]
    assert {"prediction", "rule_results", "evidence", "plan", "limitations", "human_review"} <= set(rep)


def test_assess_pima():
    feats = {"Pregnancies": 2, "Glucose": 160, "BloodPressure": 72, "SkinThickness": 35, "BMI": 34, "DiabetesPedigreeFunction": 0.6, "Age": 50}
    r = client.post("/api/assess", json={"kind": "pima", "features": feats})
    assert r.status_code == 200 and r.json()["prediction"]["dataset"] == "pima"


def test_forecast_monitoring():
    r = client.post("/api/forecast", json={"readings": [142, 168, 131, 155, 178, 149, 160, 183, 152, 171]}).json()
    assert len(r["forecast"]) == 3 and "tir_pct" in r["stats"]


def test_validation_errors():
    assert client.post("/api/chat", json={"question": "a"}).status_code == 422
    assert client.post("/api/forecast", json={"readings": [100] * 3}).status_code == 422
    assert client.post("/api/forecast", json={"readings": [900] * 8}).status_code == 422


def test_graph_endpoint():
    r = client.get("/api/graph", params={"entity": "tiểu đường"}).json()
    assert r["center"] == "Đái tháo đường" and len(r["edges"]) > 10


def test_assess_invalid_input_stops_with_422():
    bad = {**CDC, "HighBP": 3, "BMI": 500}
    r = client.post("/api/assess", json={"kind": "cdc", "features": bad})
    assert r.status_code == 422
    d = r.json()["detail"]
    assert d["request_id"] and any("HighBP" in e for e in d["errors"])
    assert "Prediction Agent" not in agents(d["trace"]) and agents(d["trace"])[-1] == "Audit Agent"


def test_assess_missing_cdc_fields_is_422():
    r = client.post("/api/assess", json={"kind": "cdc", "features": {"BMI": 30}})
    assert r.status_code == 422 and "Thiếu" in r.json()["detail"]["message"]


def test_chat_glucose_reaches_the_plan():
    q = "Tôi 55 tuổi, BMI 31, huyết áp cao, đường huyết lúc đói {}, nguy cơ tiểu đường của tôi thế nào?"
    for value in ("140 mg/dL", "7,8 mmol/L"):
        r = client.post("/api/chat", json={"question": q.format(value)}).json()
        assert abs(r["plan"]["initial_state"]["hba1c"] - 6.5) < 0.02
        assert "low_risk_but_diabetic_labs" in [c["rule"] for c in r["conflicts"]]


def test_chat_implausible_glucose_does_not_stop_the_answer():
    q = "Tôi 55 tuổi, BMI 31, huyết áp cao, đường huyết lúc đói 9000, nguy cơ tiểu đường của tôi thế nào?"
    r = client.post("/api/chat", json={"question": q})
    assert r.status_code == 200 and "answer" in r.json()


def test_chat_says_when_the_asked_aspect_is_not_covered():
    r = client.post("/api/chat", json={"question": "Metformin có tác dụng phụ gì?"}).json()
    assert r["sources"] == [] and "tác dụng phụ" in r["answer"]
    assert client.post("/api/chat", json={"question": "Metformin là thuốc gì?"}).json()["sources"]
