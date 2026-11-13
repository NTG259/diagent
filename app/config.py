"""Runtime settings read from environment variables (see .env.example)."""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
KNOWLEDGE_DIR = PROJECT_ROOT / "knowledge"
MODELS_DIR = PROJECT_ROOT / "artifacts" / "models"
REPORTS_DIR = PROJECT_ROOT / "artifacts" / "reports"
AUDIT_DIR = Path(os.getenv("AUDIT_DIR", PROJECT_ROOT / "artifacts" / "audit"))  # one JSONL file per day
# Raw datasets live outside the repo; scraped knowledge chunks (copyrighted text) go next to them, never in git
DATA_DIR = Path(os.getenv("DATA_DIR", PROJECT_ROOT.parent / "data" / "raw"))
KB_DIR = Path(os.getenv("KB_DIR", DATA_DIR.parent / "kb"))
CHUNKS_PATH = KB_DIR / "chunks.jsonl"
RAW_DIR = KB_DIR / "raw"  # original HTML/PDF files of the ingested sources + manifest.json
# "1": merge web/PDF chunks (if the file exists) into retrieval; "0": manual documents only
USE_WEB_CHUNKS = os.getenv("USE_WEB_CHUNKS", "1") == "1"

NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "diabetes-kg-2026")
# "auto": try Neo4j then fall back to the in-memory graph; "memory": never contact Neo4j
GRAPH_BACKEND = os.getenv("GRAPH_BACKEND", "auto")

# Optional LLM for answer rewriting: "none" | "ollama" | "gemini"
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "none")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")

RETRIEVAL_TOP_K = int(os.getenv("RETRIEVAL_TOP_K", "3"))
RETRIEVAL_MIN_SCORE = float(os.getenv("RETRIEVAL_MIN_SCORE", "0.08"))
