"""Knowledge Agent: GraphRAG = entity linking on the KG + neighbourhood facts +
TF-IDF document retrieval boosted by documents attached to linked entities.

Domain gate: a question that links to no KG entity must reach a higher lexical
score to be answered; otherwise it is treated as out of domain (no answer).
"""
from __future__ import annotations

from app import config
from app.kb.document_retriever import get_retriever
from app.kb.graph_store import get_graph_store

NO_ENTITY_MIN_SCORE = 0.15
# Longer web/PDF chunks raise the lexical noise floor (off-topic questions reached 0.16 in a first run),
# so the gate is stricter when chunks are loaded. Chosen after seeing that failure: see README for the caveat.
NO_ENTITY_MIN_SCORE_WITH_CHUNKS = 0.20
GENERIC_ENTITIES = {"Đái tháo đường"}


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
        kg, ret = get_graph_store(), get_retriever()
        query = f"{question} {extra_terms}".strip()
        entities = kg.link_entities(query)
        # specific entities first: the generic disease node would flood the facts list
        specific = [e for e in entities if e not in GENERIC_ENTITIES]
        facts = kg.facts(specific) if specific else kg.facts(entities)
        docs = one_chunk_per_page(ret.search(query, top_k=config.RETRIEVAL_TOP_K * 3, boost_ids=boost_ids(entities)),
                                  config.RETRIEVAL_TOP_K)
        if not in_domain(entities, docs, gate_threshold(ret)):
            docs = []
        sentences = ret.best_sentences(question or query, docs) if docs else []
        return {"entities": entities, "facts": facts, "documents": docs, "sentences": sentences,
                "graph_backend": kg.backend}
