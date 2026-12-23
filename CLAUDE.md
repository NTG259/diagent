# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

DiaAgent: a Vietnamese-language multi-agent diabetes advisory system (PTIT coursework, an academic prototype, not a medical device). FastAPI backend (`app/`) + static web UI (`web/`), PyTorch models and training scripts (`ml/`), knowledge base (`knowledge/`). User-facing text, docs and README are in Vietnamese; keep that convention for UI strings, agent answers and README edits. Python ≥ 3.12.

## Commands

```bash
python -m venv .venv && .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
cp .env.example .env

uvicorn app.main:app --port 8000          # API + UI at http://localhost:8000, API docs at /docs
pytest -q                                  # all tests (no Neo4j / network needed)
pytest tests/test_rule_agent_and_profile_extractor.py::test_name -q   # single test

docker compose up -d neo4j && python -m ml.build_knowledge_graph      # optional Neo4j backend
python -m ml.export_cypher                 # regenerate knowledge/DB_diabet.cypher from the JSON
python -m ml.evaluate_agents               # retrieval Recall@k/MRR, domain gate, safety rules

# retraining (needs raw datasets in ../data/raw or $DATA_DIR; trained models are already committed in artifacts/)
python -m ml.train_classifiers | ml.train_glucose_forecaster | ml.train_rl_agent
python -m ml.ingest_knowledge [--raw-only | --no-raw]   # crawl web/PDF sources -> KB_DIR/chunks.jsonl + raw/
```

The web UI is a React + shadcn/ui (base-ui, Tailwind v4) app in `frontend/`. `npm run build` there (Vite, `base=/static/`) emits into `web/`, which FastAPI serves; `web/` is generated output, so edit `frontend/src` instead. `npm run dev` in `frontend/` runs a dev server that proxies `/api` to port 8000.

No Python linter or formatter is configured. `tests/conftest.py` forces `GRAPH_BACKEND=memory`, `LLM_PROVIDER=none`, `USE_WEB_CHUNKS=0` and a temp `AUDIT_DIR`, so tests are hermetic.

## Architecture

**Coordinator (`app/agents/coordinator_graph.py`)** is a LangGraph `StateGraph` over a shared `CoordinatorState`. Two tasks:
- `chat`: intake → rules → (blocked | greeting | knowledge → explanation) → audit. A chat message that contains a health profile (`profile_extractor.is_risk_request`) is rerouted into the `assess` branch.
- `assess`: intake → rules (text safety) → patient data → prediction → rules (clinical/conflict) → feature attribution → knowledge → recommendation → explanation → audit. Invalid data stops the pipeline, goes straight to audit, and `/api/assess` returns 422 with `request_id`.

Each agent in `app/agents/` is one pipeline step and appends a structured message (via `audit_agent.step`) to the trace: `(request_id, agent, status, payload_summary, evidence, version, ms)`. The Audit Agent writes per-request JSONL to `artifacts/audit/<day>.jsonl` (served by `GET /api/audit/{request_id}`), including model versions (sha256 prefix + architecture + threshold). Uncertain or conflicting results must be flagged "needs human review", which is an invariant of the design.

**Knowledge layer (`app/kb/`)**: `graph_store` is Neo4j when reachable, otherwise an in-memory networkx graph built from `knowledge/kg_triples.json` (`GRAPH_BACKEND=auto|memory`). `document_retriever` is TF-IDF over `knowledge/documents.json` (manual, reviewed) plus optional ingested web/PDF chunks (`reviewed: false`, labelled as unreviewed in answers). GraphRAG = entity linking + neighbour relations + TF-IDF, with a domain gate (score threshold 0.20) that refuses out-of-scope questions. `LLM_PROVIDER` (none/ollama/gemini) only optionally rewrites the extractive, cited answer.

**ML (`ml/`)** trains the models loaded at runtime from `artifacts/models/` (MLP/CNN-1D classifiers for the CDC and Pima datasets, LSTM glucose forecaster, DQN recommender on the custom simulator `rl_environment.py`); evaluation reports go to `artifacts/reports/*.json` and are shown in the UI "Models" tab via `/api/metrics`. `experiments/` holds standalone coursework experiments, not used by the app.

**Ingestion (`ml/ingest_knowledge.py`, `ml/kb_ingest/`)** crawls `knowledge/web_sources.json` / `pdf_sources.json` politely (robots.txt, HTTPS only, same-host redirects, delays). Outputs live **outside the repo** at `KB_DIR` (default `<DATA_DIR>/../kb`) because the text is copyrighted; never commit them. Re-runs are idempotent and failed sources keep old data.

## Conventions

- `main` only takes changes via Pull Request; use `feature/*` branches and Conventional Commits (`feat(kb)`, `feat(agents)`, `fix`, `docs`, `test`, ...).
- Don't commit raw datasets, `.env`, `.venv`, or `artifacts/audit/`; small trained models and reports under `artifacts/` are versioned deliberately for reproducibility.
- `knowledge/DB_diabet.cypher` is generated; edit the JSON and re-run `ml.export_cypher`. Keep benchmark labels in `knowledge/evaluation_benchmark.json` pointing at manual documents.
- The README coordinator diagram image predates the Patient Data and Audit agents; the text description in `coordinator_graph.py` is authoritative.
