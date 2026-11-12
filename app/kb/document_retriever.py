"""Lexical document retriever (TF-IDF, word + character n-grams) over knowledge/documents.json.

Character n-grams make matching robust to Vietnamese word segmentation and missing
diacritics in short queries. Also provides sentence-level extraction for answers.
"""
from __future__ import annotations

import json
import re
import unicodedata
from functools import lru_cache

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer

from app import config
from app.kb.chunk_entity_links import link_chunks


def strip_accents(text: str) -> str:
    text = unicodedata.normalize("NFD", text.lower()).replace("đ", "d")
    return "".join(c for c in text if unicodedata.category(c) != "Mn")


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if len(s.strip()) > 20]


MANUAL_PRIOR = 0.03  # ranking prior for reviewed manual documents (does not change the score gate)


def load_chunk_docs(path=None) -> list[dict]:
    """Web/PDF chunks (ml/ingest_knowledge.py) as retriever documents; [] when the store is absent."""
    path = path or config.CHUNKS_PATH
    if not path.exists():
        return []
    docs = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            c = json.loads(line)
            docs.append({**c, "topic": "", "source": f"{c['site']} ({'PDF' if c['source_type'] == 'pdf' else 'web'})"})
    return docs


class DocumentRetriever:
    def __init__(self, use_chunks: bool | None = None, chunks_path=None):
        manual = json.loads((config.KNOWLEDGE_DIR / "documents.json").read_text(encoding="utf-8"))
        for d in manual:
            d.setdefault("source_type", "manual")
            d.setdefault("reviewed", True)
        use = config.USE_WEB_CHUNKS if use_chunks is None else use_chunks
        chunks = load_chunk_docs(chunks_path) if use else []
        self.n_chunks = len(chunks)  # web/PDF chunks merged into the corpus
        self.docs = manual + chunks
        self.chunk_entities = link_chunks(chunks) if chunks else {}  # chunk id -> mentioned KG entities
        corpus = [self._prep(d["title"] + ". " + d["topic"] + ". " + d["text"]) for d in self.docs]
        self.word_vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        self.char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        self.matrix = self._l2(hstack([self.word_vec.fit_transform(corpus), self.char_vec.fit_transform(corpus)]))

    @staticmethod
    def _prep(text: str) -> str:
        return strip_accents(text)

    @staticmethod
    def _l2(m):
        norms = np.sqrt(m.multiply(m).sum(axis=1)).A1
        norms[norms == 0] = 1
        return m.multiply(1 / norms[:, None]).tocsr()

    def _embed(self, text: str):
        t = self._prep(text)
        return self._l2(hstack([self.word_vec.transform([t]), self.char_vec.transform([t])]))

    def search(self, query: str, top_k: int | None = None, boost_ids: list[str] | None = None) -> list[dict]:
        """Cosine similarity; documents linked to KG entities get a small boost (GraphRAG)."""
        scores = (self.matrix @ self._embed(query).T).toarray().ravel()
        boost = set(boost_ids or [])
        for i, d in enumerate(self.docs):
            if d["id"] in boost:
                scores[i] += 0.05
        prior = np.array([MANUAL_PRIOR if d["source_type"] == "manual" and d["reviewed"] else 0.0 for d in self.docs])
        order = np.argsort(-(scores + prior))[: top_k or config.RETRIEVAL_TOP_K]  # rank with prior, gate on raw score
        return [{**self.docs[i], "score": round(float(scores[i]), 4)} for i in order
                if scores[i] >= config.RETRIEVAL_MIN_SCORE]

    def chunk_ids_for(self, entities: list[str]) -> list[str]:
        """Chunks that mention any of the given entities (GraphRAG boost for web/PDF text)."""
        want = set(entities)
        return [cid for cid, ents in self.chunk_entities.items() if want & set(ents)]

    def best_sentences(self, query: str, docs: list[dict], n: int = 4) -> list[dict]:
        """Rank sentences of retrieved docs by similarity to the query (extractive answer)."""
        cands = [(s, d) for d in docs for s in split_sentences(d["text"])]
        if not cands:
            return []
        q = self._embed(query)
        sent_m = self._l2(hstack([self.word_vec.transform([self._prep(s) for s, _ in cands]),
                                  self.char_vec.transform([self._prep(s) for s, _ in cands])]))
        sims = (sent_m @ q.T).toarray().ravel()
        # prefer sentences from higher-ranked documents, drop weakly related sentences
        rank_bonus = np.array([0.15 * max(0, 1 - docs.index(d) / 2) for _, d in cands])
        score = sims + rank_bonus
        keep = [i for i in np.argsort(-score)[:n] if score[i] >= 0.5 * score.max()]
        picked = sorted(keep, key=lambda i: (docs.index(cands[i][1]), i))
        return [{"sentence": cands[i][0], "doc_id": cands[i][1]["id"]} for i in picked]


@lru_cache(maxsize=1)
def get_retriever() -> DocumentRetriever:
    return DocumentRetriever()
