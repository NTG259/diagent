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
