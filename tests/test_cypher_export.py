"""Tests for the standalone Cypher export of the knowledge graph."""
import json

from app import config
from ml.export_cypher import build_script, lit


def test_literal_escaping():
    assert lit('a "b" \\ c') == '"a \\"b\\" \\\\ c"'
    assert lit(["x", "y"]) == '["x", "y"]'
    assert lit(3) == "3" and lit(True) == "true"


def test_script_covers_whole_graph():
    kg = json.loads((config.KNOWLEDGE_DIR / "kg_triples.json").read_text(encoding="utf-8"))
    docs = json.loads((config.KNOWLEDGE_DIR / "documents.json").read_text(encoding="utf-8"))
    script = build_script()
    lines = script.splitlines()
    assert sum(l.startswith("MERGE (n:Entity") for l in lines) == len(kg["entities"])
    assert sum(l.startswith("MERGE (d:Document") for l in lines) == len(docs)
    links = sum(len(e.get("docs", [])) for e in kg["entities"])
    assert sum("DESCRIBED_IN" in l and l.startswith("MATCH") for l in lines) == links
    assert sum(l.startswith("MATCH (a:Entity") for l in lines) == len(kg["relations"])
    assert "CREATE CONSTRAINT entity_name IF NOT EXISTS" in script


def test_output_file_follows_spec_name():
    from ml.export_cypher import OUT
    assert OUT.name == "DB_diabet.cypher" and OUT.exists()
    assert OUT.read_text(encoding="utf-8") == build_script()  # committed file is up to date
