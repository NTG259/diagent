"""Link knowledge chunks (web/PDF text) to the KG entities whose names or aliases they mention.

Dictionary matching on the same alias list used for question entity linking. Very short aliases
(<= 4 chars, e.g. "ADA", "BMI") must match as whole words to avoid hits inside other words.
Used by the in-memory retriever and by the Neo4j loader ((:Chunk)-[:MENTIONS]->(:Entity)).
"""
from __future__ import annotations

import re

from app.kb.graph_store import load_triples, normalize

SHORT_ALIAS = 4


def build_alias_patterns() -> list[tuple[re.Pattern, str]]:
    """[(compiled regex, entity name)] for every alias of every entity."""
    pats = []
    for e in load_triples()["entities"]:
        for alias in {normalize(a) for a in e["aliases"] + [e["name"]]}:
            body = re.escape(alias)
            pats.append((re.compile(rf"(?<!\w){body}(?!\w)" if len(alias) <= SHORT_ALIAS else body), e["name"]))
    return pats


def link_text(text: str, patterns: list[tuple[re.Pattern, str]]) -> list[str]:
    """All entities mentioned in `text` (order of first appearance in the alias list)."""
    t = normalize(text)
    found: list[str] = []
    for pat, name in patterns:
        if name not in found and pat.search(t):
            found.append(name)
    return found


def link_chunks(chunks: list[dict]) -> dict[str, list[str]]:
    """chunk id -> entity names mentioned in the chunk text."""
    pats = build_alias_patterns()
    return {c["id"]: link_text(c["text"], pats) for c in chunks}
