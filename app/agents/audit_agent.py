"""Audit Agent (Monitoring/Audit layer): execution trace, errors, model versions, per-request record.

Every node emits a structured message m = {request_id, agent, status, payload_summary, evidence,
version, ms} (see `step`). The Audit Agent runs last and appends ONE JSON line per request to
artifacts/audit/<YYYY-MM-DD>.jsonl, so a result can be reconstructed from its request_id.
Records hold summaries and ids only (no free text beyond the question length), never raw PII.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from datetime import datetime, timezone
from functools import lru_cache

from app import config

log = logging.getLogger(__name__)
UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
MODEL_FILES = ("cdc_deep.pt", "cdc_preprocessor.joblib", "pima_deep.pt", "pima_preprocessor.joblib",
               "glucose_forecaster.pt", "rl_dqn.pt")


def _sha(path, n: int = 12) -> str | None:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()[:n]


@lru_cache(maxsize=1)
def model_versions() -> dict:
    """Short sha256 of every deployed model artifact (computed once per process)."""
    return {name: _sha(config.MODELS_DIR / name) for name in MODEL_FILES}


def knowledge_version() -> str:
    """Version of the knowledge sources actually loaded by the retriever."""
    from app.kb.document_retriever import get_retriever
    r = get_retriever()
    return f"{_sha(config.KNOWLEDGE_DIR / 'documents.json', 8)}+{r.n_chunks}chunks"


def prediction_version(prediction: dict) -> str:
    """e.g. mlp@cdc_deep:ab12cd34ef56|thr=0.65 - architecture + artifact hash + decision threshold."""
    ds = prediction["dataset"]
    return f"{prediction['model'].lower()}@{ds}_deep:{model_versions().get(f'{ds}_deep.pt')}|thr={prediction['threshold']}"


def step(state: dict, agent: str, action: str, t0: float, status: str = "ok", payload: dict | None = None,
         evidence: list | None = None, version: str | None = None) -> dict:
    """Node helper: returns the legacy `trace` entry plus the structured audit message."""
    ms = round((time.perf_counter() - t0) * 1000, 1)
    msg = {"request_id": state.get("request_id"), "agent": agent, "status": status, "action": action,
           "payload_summary": payload or {}, "evidence": evidence or [], "version": version, "ms": ms}
    return {"trace": [{"agent": agent, "action": action, "ms": ms}], "messages": [msg]}


def _models_used(state: dict) -> set[str]:
    """Model files that produced the result of this request."""
    used = set()
    if state.get("prediction"):
        used.add(f"{state['prediction']['dataset']}_deep.pt")
    if state.get("task") == "whatif":
        used.add(f"{state['kind']}_deep.pt")
    if state.get("task") == "forecast":
        used.add("glucose_forecaster.pt")
    if state.get("plan"):
        used.add("rl_dqn.pt")
    return used


class AuditAgent:
    name = "Audit Agent"

    def build_record(self, state: dict, own_message: dict) -> dict:
        messages = list(state.get("messages", [])) + [own_message]
        result = state.get("result") or {}
        pred = state.get("prediction")
        used = _models_used(state)
        safety = state.get("safety")
        status = state.get("status") or ("blocked" if safety and not safety["allowed"] else "ok")
        return {
            "request_id": state["request_id"],
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "task": state.get("task"), "intent": state.get("intent"), "status": status,
            "question_chars": len(state.get("question") or ""),
            "model_versions": {k: v for k, v in model_versions().items() if k in used},
            "knowledge_version": next((m["version"] for m in messages if m["agent"] == "Knowledge Agent"), None),
            "prediction": ({k: pred[k] for k in ("dataset", "model", "probability", "threshold", "risk_level")}
                           if pred else None),
            "flags": [f["rule"] for f in state.get("safety", {}).get("flags", [])],
            "conflicts": [f["rule"] for f in state.get("conflicts", [])],
            "human_review_required": bool(state.get("conflicts")),
            "errors": state.get("errors", []), "warnings": state.get("warnings", []),
            "sources": [s["id"] for s in result.get("sources", [])],
            "total_ms": round(sum(m["ms"] for m in messages), 1),
            "messages": messages,
        }

    def write(self, record: dict) -> bool:
        """Append one JSONL line; auditing must never break the answer, so failures are only logged."""
        try:
            config.AUDIT_DIR.mkdir(parents=True, exist_ok=True)
            path = config.AUDIT_DIR / f"{record['timestamp'][:10]}.jsonl"
            with path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            return True
        except OSError as exc:
            log.error("audit write failed: %s", exc)
            return False


def find_record(request_id: str) -> dict | None:
    """Look a request up in the audit logs (newest file first)."""
    if not UUID_RE.match(request_id) or not config.AUDIT_DIR.exists():
        return None
    for path in sorted(config.AUDIT_DIR.glob("*.jsonl"), reverse=True):
        for line in path.read_text(encoding="utf-8").splitlines():
            if request_id in line:
                rec = json.loads(line)
                if rec.get("request_id") == request_id:
                    return rec
    return None
