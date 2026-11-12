"""Retriever with web/PDF chunks: graceful when absent, KG linking, ranking prior, unreviewed-source labels."""
import json

from app.agents.explanation_agent import ExplanationAgent, source_label
from app.kb.chunk_entity_links import build_alias_patterns, link_text
from app.kb.document_retriever import DocumentRetriever

CHUNK_TEXT = ("Bệnh nhân đái tháo đường cần theo dõi HbA1c mỗi ba tháng để đánh giá kiểm soát đường huyết. "
              "Metformin là thuốc đầu tay trong điều trị đái tháo đường típ 2 theo nhiều hướng dẫn.")


def write_chunks(path, **over):
    row = {"id": "web-test0001-000", "source_type": "web", "url": "https://www.vinmec.com/vie/bai-viet/x",
           "title": "Theo dõi HbA1c", "site": "vinmec.com", "fetched_at": "2026-01-01T00:00:00+00:00",
           "chunk_index": 0, "text": CHUNK_TEXT, "reviewed": False, **over}
    path.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")


def test_retriever_is_graceful_without_chunk_store(tmp_path):
    r = DocumentRetriever(use_chunks=True, chunks_path=tmp_path / "nope.jsonl")
    assert r.n_chunks == 0 and len(r.docs) == 16 and r.docs[0]["source_type"] == "manual" and r.docs[0]["reviewed"]


def test_chunks_are_loaded_linked_and_found(tmp_path):
    p = tmp_path / "chunks.jsonl"
    write_chunks(p)
    r = DocumentRetriever(use_chunks=True, chunks_path=p)
    assert r.n_chunks == 1 and len(r.docs) == 17
    assert {"HbA1c", "Metformin"} <= set(r.chunk_entities["web-test0001-000"])
    assert r.chunk_ids_for(["Metformin"]) == ["web-test0001-000"] and r.chunk_ids_for(["Insulin"]) == []
    top = r.search("theo dõi HbA1c mỗi ba tháng", top_k=3)
    assert any(d["id"] == "web-test0001-000" and d["source_type"] == "web" and not d["reviewed"] for d in top)


def test_chunks_can_be_switched_off(tmp_path):
    p = tmp_path / "chunks.jsonl"
    write_chunks(p)
    assert DocumentRetriever(use_chunks=False, chunks_path=p).n_chunks == 0


def test_manual_prior_breaks_ties_but_not_the_score_gate(tmp_path):
    p = tmp_path / "chunks.jsonl"
    manual = DocumentRetriever(use_chunks=False).docs[2]
    write_chunks(p, id="web-test0001-000", title=manual["title"], text=manual["text"])  # identical content
    r = DocumentRetriever(use_chunks=True, chunks_path=p)
    top = r.search(manual["title"] + " " + manual["text"][:200], top_k=2)
    assert top[0]["id"] == manual["id"] and top[0]["score"] <= top[1]["score"]  # ranked first despite equal-or-lower raw score


def test_alias_linking_uses_word_boundaries_for_short_aliases():
    pats = build_alias_patterns()
    assert "HbA1c" in link_text("xét nghiệm HbA1c", pats)
    assert link_text("", pats) == []


def test_unreviewed_sources_are_labelled_with_url_in_chat_answer():
    web = {"id": "web-1", "title": "Bài Vinmec", "source": "vinmec.com (web)", "url": "https://www.vinmec.com/a",
           "score": 0.4, "source_type": "web", "reviewed": False}
    manual = {"id": "doc01", "title": "Tổng quan", "source": "WHO", "url": "https://who.int", "score": 0.5,
              "source_type": "manual", "reviewed": True}
    k = {"documents": [manual, web], "facts": [], "sentences": [
        {"sentence": "Đái tháo đường là bệnh mạn tính.", "doc_id": "doc01"},
        {"sentence": "Nên theo dõi HbA1c định kỳ.", "doc_id": "web-1"}]}
    out = ExplanationAgent().compose_chat("q", {"allowed": True, "flags": []}, k)
    assert "nguồn web chưa kiểm duyệt" in out["answer"] and "https://www.vinmec.com/a" in out["answer"]
    assert "nguồn [2]" in out["answer"]  # only the unreviewed source is flagged in the warning
    src = {s["id"]: s for s in out["sources"]}
    assert src["web-1"]["reviewed"] is False and src["doc01"]["label"] == source_label(manual)
    assert "đã kiểm duyệt" in src["doc01"]["label"]
