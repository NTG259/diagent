"""Knowledge-graph access: Neo4j when reachable, otherwise an in-memory networkx copy.

Both backends load the same knowledge/kg_triples.json, so answers are identical;
Neo4j is the production store (see ml/build_knowledge_graph.py), networkx keeps the
app runnable without Docker.
"""
from __future__ import annotations

import json
import logging
import unicodedata
from functools import lru_cache

import networkx as nx

from app import config

log = logging.getLogger(__name__)


def normalize(text: str) -> str:
    return unicodedata.normalize("NFC", text).lower()


def load_triples() -> dict:
    return json.loads((config.KNOWLEDGE_DIR / "kg_triples.json").read_text(encoding="utf-8"))


class GraphStore:
    """Common interface: entity linking + neighbourhood facts + subgraph for UI."""

    backend = "base"

    def __init__(self):
        data = load_triples()
        self.entities = {e["name"]: e for e in data["entities"]}
        self.alias_index = sorted(
            ((normalize(a), e["name"]) for e in data["entities"] for a in e["aliases"] + [e["name"]]),
            key=lambda x: -len(x[0]))

    def link_entities(self, text: str, limit: int = 5) -> list[str]:
        """Dictionary-based entity linking (longest alias first)."""
        t, found = normalize(text), []
        for alias, name in self.alias_index:
            if alias in t and name not in found:
                found.append(name)
                t = t.replace(alias, " ")
        return found[:limit]

    def facts(self, names: list[str], limit: int = 12) -> list[dict]:
        raise NotImplementedError

    def subgraph(self, name: str | None) -> dict:
        raise NotImplementedError


class MemoryGraphStore(GraphStore):
    backend = "memory (networkx)"

    def __init__(self):
        super().__init__()
        self.g = nx.MultiDiGraph()
        for name, e in self.entities.items():
            self.g.add_node(name, type=e["type"])
        for h, r, t, props in load_triples()["relations"]:
            self.g.add_edge(h, t, rel=r, **props)

    def facts(self, names, limit=12):
        out = []
        for n in names:
            if n not in self.g:
                continue
            edges = list(self.g.out_edges(n, data=True)) + list(self.g.in_edges(n, data=True))
            for h, t, d in edges:
                fact = {"head": h, "rel": d["rel"], "tail": t,
                        "props": {k: v for k, v in d.items() if k != "rel"}}
                if fact not in out:
                    out.append(fact)
        return out[:limit]

    def subgraph(self, name=None):
        nodes = set(self.g.nodes) if not name else {name, *self.g.successors(name), *self.g.predecessors(name)}
        sub = self.g.subgraph(nodes)
        return {"nodes": [{"id": n, "type": d["type"]} for n, d in sub.nodes(data=True)],
                "edges": [{"from": h, "to": t, "rel": d["rel"]} for h, t, d in sub.edges(data=True)]}


class Neo4jGraphStore(GraphStore):
    backend = "neo4j"

    def __init__(self, driver):
        super().__init__()
        self.driver = driver

    def facts(self, names, limit=12):
        q = ("MATCH (a:Entity)-[r]-(b:Entity) WHERE a.name IN $names "
             "RETURN startNode(r).name AS head, type(r) AS rel, endNode(r).name AS tail, "
             "properties(r) AS props LIMIT $limit")
        with self.driver.session() as s:
            return [dict(rec) for rec in s.run(q, names=names, limit=limit)]

    def subgraph(self, name=None):
        if name:
            q = ("MATCH (a:Entity {name:$name})-[r]-(b:Entity) "
                 "RETURN startNode(r).name AS h, labels(startNode(r)) AS hl, type(r) AS rel, "
                 "endNode(r).name AS t, labels(endNode(r)) AS tl")
        else:
            q = ("MATCH (a:Entity)-[r]->(b:Entity) RETURN a.name AS h, labels(a) AS hl, type(r) AS rel, "
                 "b.name AS t, labels(b) AS tl")
        nodes, edges = {}, []
        with self.driver.session() as s:
            for rec in s.run(q, name=name):
                for key, lab in (("h", "hl"), ("t", "tl")):
                    nodes[rec[key]] = next((x for x in rec[lab] if x != "Entity"), "Entity")
                edges.append({"from": rec["h"], "to": rec["t"], "rel": rec["rel"]})
        return {"nodes": [{"id": n, "type": t} for n, t in nodes.items()], "edges": edges}


@lru_cache(maxsize=1)
def get_graph_store() -> GraphStore:
    if config.GRAPH_BACKEND != "memory":
        try:
            from neo4j import GraphDatabase
            driver = GraphDatabase.driver(config.NEO4J_URI, auth=(config.NEO4J_USER, config.NEO4J_PASSWORD),
                                          connection_timeout=3)
            driver.verify_connectivity()
            with driver.session() as s:
                if s.run("MATCH (n:Entity) RETURN count(n) AS c").single()["c"] > 0:
                    log.info("Using Neo4j graph store")
                    return Neo4jGraphStore(driver)
            log.warning("Neo4j is empty - run `python -m ml.build_knowledge_graph`; using memory graph")
        except Exception as exc:  # noqa: BLE001 - any connection problem -> fallback
            log.warning("Neo4j unavailable (%s); using in-memory graph", exc.__class__.__name__)
    return MemoryGraphStore()
