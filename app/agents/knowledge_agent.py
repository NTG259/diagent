"""Knowledge Agent: GraphRAG = entity linking on the KG + neighbourhood facts +
TF-IDF document retrieval boosted by documents attached to linked entities.

Domain gate: a question that links to no KG entity must reach a higher lexical
score to be answered; otherwise it is treated as out of domain (no answer).
"""
from __future__ import annotations

from app.kb.document_retriever import get_retriever
from app.kb.graph_store import get_graph_store

NO_ENTITY_MIN_SCORE = 0.15
GENERIC_ENTITIES = {"Đái tháo đường"}


def in_domain(entities: list[str], docs: list[dict]) -> bool:
    if not docs:
        return False
    return bool(entities) or docs[0]["score"] >= NO_ENTITY_MIN_SCORE


class KnowledgeAgent:
    name = "Knowledge Agent"

    def retrieve(self, question: str, extra_terms: str = "") -> dict:
        kg, ret = get_graph_store(), get_retriever()
        query = f"{question} {extra_terms}".strip()
        entities = kg.link_entities(query)
        # specific entities first: the generic disease node would flood the facts list
        specific = [e for e in entities if e not in GENERIC_ENTITIES]
        facts = kg.facts(specific) if specific else kg.facts(entities)
        boost = [d for e in entities for d in kg.entities[e].get("docs", [])]
        docs = ret.search(query, boost_ids=boost)
        if not in_domain(entities, docs):
            docs = []
        sentences = ret.best_sentences(question or query, docs) if docs else []
        return {"entities": entities, "facts": facts, "documents": docs, "sentences": sentences,
                "graph_backend": kg.backend}
