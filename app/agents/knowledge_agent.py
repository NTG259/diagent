"""Knowledge Agent: GraphRAG = entity linking on the KG + neighbourhood facts +
TF-IDF document retrieval boosted by documents attached to linked entities.

Domain gate: a question that links to no KG entity must reach a higher lexical
score to be answered; otherwise it is treated as out of domain (no answer).
"""
from __future__ import annotations

import re

from app import config
from app.kb.document_retriever import get_retriever, strip_accents
from app.kb.graph_store import get_graph_store

NO_ENTITY_MIN_SCORE = 0.15
# Longer web/PDF chunks raise the lexical noise floor (off-topic questions reached 0.16 in a first run),
# so the gate is stricter when chunks are loaded. Chosen after seeing that failure: see README for the caveat.
NO_ENTITY_MIN_SCORE_WITH_CHUNKS = 0.20
GENERIC_ENTITIES = {"Đái tháo đường"}
# Aspects that an on-topic document may simply not cover: (label, accent-free cues in question and document)
ASPECTS = [
    ("tác dụng phụ", r"tac dung (phu|khong mong muon|bat loi)|phan ung (phu|bat loi)"),
    ("tương tác thuốc", r"tuong tac"),
    ("giá hoặc chi phí", r"gia (bao nhieu|thuoc|tien|ca)|bao nhieu tien|chi phi"),
]


def uncovered_aspect(question: str, docs: list[dict]) -> str | None:
    """Label of an aspect the question asks about but no retrieved document mentions, else None."""
    q, corpus = strip_accents(question), strip_accents(" ".join(d["text"] for d in docs))
    return next((label for label, cues in ASPECTS if re.search(cues, q) and not re.search(cues, corpus)), None)


def gate_threshold(ret) -> float:
    return NO_ENTITY_MIN_SCORE_WITH_CHUNKS if ret.n_chunks else NO_ENTITY_MIN_SCORE


def in_domain(entities: list[str], docs: list[dict], min_score: float = NO_ENTITY_MIN_SCORE) -> bool:
    if not docs:
        return False
    return bool(entities) or docs[0]["score"] >= min_score


def boost_ids(entities: list[str], ret=None) -> list[str]:
    """Documents attached to the linked entities + web/PDF chunks that mention a specific linked entity."""
    kg, ret = get_graph_store(), ret or get_retriever()
    specific = [e for e in entities if e not in GENERIC_ENTITIES]  # the generic disease node is in every chunk
    return [d for e in entities for d in kg.entities[e].get("docs", [])] + ret.chunk_ids_for(specific)


def one_chunk_per_page(docs: list[dict], k: int) -> list[dict]:
    """Keep the best-ranked chunk of each web/PDF page so the cited sources are different pages."""
    seen, out = set(), []
    for d in docs:
        key = d["id"] if d.get("source_type", "manual") == "manual" else d["url"]
        if key not in seen:
            seen.add(key)
            out.append(d)
    return out[:k]


class KnowledgeAgent:
    name = "Knowledge Agent"

    def retrieve(self, question: str, extra_terms: str = "") -> dict:
        """Luồng GraphRAG: (1) nối thực thể KG -> (2) lấy quan hệ -> (3) tìm tài liệu có boost -> (4) cổng phạm vi -> (5) trích câu."""
        # kg = đồ thị tri thức (Neo4j hoặc networkx, do get_graph_store quyết định); ret = bộ tìm tài liệu TF-IDF
        kg, ret = get_graph_store(), get_retriever()
        # extra_terms chỉ có khi task=assess (coordinator_graph.assessment_query_terms), chat thì rỗng
        query = f"{question} {extra_terms}".strip()
        # (1) Entity linking: câu hỏi nhắc tới node nào của KG
        entities = kg.link_entities(query)
        # specific entities first: the generic disease node would flood the facts list
        specific = [e for e in entities if e not in GENERIC_ENTITIES]
        # (2) Lấy quan hệ lân cận của các node đó (chỗ thực sự truy vấn KG), ví dụ "Đái tháo đường — có triệu chứng — Khát nhiều"
        facts = kg.facts(specific) if specific else kg.facts(entities)
        # (3) TF-IDF tìm tài liệu; boost_ids cộng thêm điểm cho tài liệu gắn với thực thể vừa nối (phần "Graph" của GraphRAG).
        #     Lấy gấp 3 lần top_k rồi lọc còn 1 đoạn/trang để các nguồn trích dẫn không trùng trang
        docs = one_chunk_per_page(ret.search(query, top_k=config.RETRIEVAL_TOP_K * 3, boost_ids=boost_ids(entities)),
                                  config.RETRIEVAL_TOP_K)
        # (4) Cổng phạm vi: không nối được thực thể nào và điểm quá thấp thì coi là ngoài chuyên môn, bỏ hết tài liệu
        if not in_domain(entities, docs, gate_threshold(ret)):
            docs = []
        # (4b) Đúng chủ đề nhưng tài liệu không đề cập khía cạnh được hỏi (ví dụ tác dụng phụ) thì nói thiếu, không trả lời lạc ý
        missing = uncovered_aspect(question, docs) if docs and not extra_terms else None
        if missing:
            docs = []
        # (5) Chọn vài câu liên quan nhất trong các tài liệu để làm câu trả lời (trích xuất, không sinh mới)
        sentences = ret.best_sentences(question or query, docs) if docs else []
        return {"entities": entities, "facts": facts, "documents": docs, "sentences": sentences, "missing_aspect": missing,
                "graph_backend": kg.backend}
