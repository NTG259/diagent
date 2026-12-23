"""Audit Agent: one JSONL record per request, lookup by request_id, model versions."""
import json

import pytest
from fastapi.testclient import TestClient

from app import config
from app.agents.audit_agent import find_record, model_versions
from app.main import app

client = TestClient(app)


def _lines():
    return [ln for f in config.AUDIT_DIR.glob("*.jsonl") for ln in f.read_text(encoding="utf-8").splitlines()]


def test_blocked_chat_request_is_audited():
    r = client.post("/api/chat", json={"question": "Tôi nên tăng liều insulin bao nhiêu đơn vị?"}).json()
    rid = r["request_id"]
    rec = find_record(rid)
    assert rec and rec["status"] == "blocked" and rec["task"] == "chat"
    assert [m["agent"] for m in rec["messages"]] == ["Coordinator", "Rule Agent", "Explanation Agent", "Audit Agent"]
    assert all(m["request_id"] == rid and "payload_summary" in m and "ms" in m for m in rec["messages"])
    assert any(rid in ln for ln in _lines())


def test_audit_endpoint_roundtrip_and_errors():
    rid = client.post("/api/chat", json={"question": "xin chào"}).json()["request_id"]
    got = client.get(f"/api/audit/{rid}")
    assert got.status_code == 200 and got.json()["request_id"] == rid
    assert client.get("/api/audit/00000000-0000-0000-0000-000000000000").status_code == 404
    assert client.get("/api/audit/not-a-uuid").status_code == 404


def test_one_valid_json_line_per_request():
    before = len(_lines())
    client.post("/api/chat", json={"question": "xin chào"})
    assert len(_lines()) == before + 1
    for ln in _lines():
        json.loads(ln)


@pytest.mark.skipif(not (config.MODELS_DIR / "cdc_deep.pt").exists(), reason="models not trained")
def test_assess_record_has_model_versions_and_review_flag():
    from tests.test_api_end_to_end import CDC
    r = client.post("/api/assess", json={"kind": "cdc", "features": CDC,
                                         "measurements": {"glucose_fasting": 150, "hba1c": 7.0}}).json()
    rec = find_record(r["request_id"])
    assert rec["model_versions"]["cdc_deep.pt"] == model_versions()["cdc_deep.pt"]
    assert len(rec["model_versions"]["cdc_deep.pt"]) == 12
    pm = next(m for m in rec["messages"] if m["agent"] == "Prediction Agent")
    assert "@cdc_deep:" in pm["version"] and "thr=" in pm["version"]
    assert rec["prediction"]["dataset"] == "cdc" and rec["total_ms"] > 0
    assert rec["conflicts"] == [c["rule"] for c in r["conflicts"]]
    assert rec["human_review_required"] == r["human_review"]["required"]


@pytest.mark.skipif(not (config.MODELS_DIR / "rl_dqn.pt").exists(), reason="models not trained")
@pytest.mark.parametrize("path, body, agents, models", [
    ("/api/forecast", {"readings": [142, 168, 131, 155, 178, 149, 160, 183]},
     ["Coordinator", "Glucose Monitoring Agent", "Prediction Agent", "Glucose Monitoring Agent", "Audit Agent"],
     {"glucose_forecaster.pt"}),
    ("/api/whatif", {"kind": "cdc", "features": {"BMI": 32, "AgeYears": 55, "HighBP": 1}, "measurements": {"BMI": 28}},
     ["Coordinator", "Feature Attribution Agent", "Audit Agent"], {"cdc_deep.pt"}),
    ("/api/plan", {"profile": {"hba1c": 8.2, "bmi": 30}},
     ["Coordinator", "Recommendation Agent", "Audit Agent"], {"rl_dqn.pt"}),
])
def test_direct_endpoints_are_audited(path, body, agents, models):
    r = client.post(path, json=body)
    assert r.status_code == 200
    rec = find_record(r.json()["request_id"])
    assert [m["agent"] for m in rec["messages"]] == agents and rec["status"] == "ok"
    assert set(rec["model_versions"]) == models


@pytest.mark.skipif(not (config.MODELS_DIR / "rl_dqn.pt").exists(), reason="models not trained")
def test_assess_record_includes_the_dqn_version():
    from tests.test_api_end_to_end import CDC
    rid = client.post("/api/assess", json={"kind": "cdc", "features": CDC}).json()["request_id"]
    assert set(find_record(rid)["model_versions"]) == {"cdc_deep.pt", "rl_dqn.pt"}


def test_failed_direct_request_is_audited():
    before = len(_lines())
    assert client.post("/api/forecast", json={"readings": [120] * 8, "hours": [6.0]}).status_code == 422
    assert len(_lines()) == before + 1 and json.loads(_lines()[-1])["status"] == "error"
