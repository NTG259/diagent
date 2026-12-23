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
        """Dictionary-based entity linking (longest alias first).

        Nối câu hỏi với các node của KG bằng cách tra từ điển alias (không dùng ML).
        Hàm này chạy trong Python trên kg_triples.json, kể cả khi backend là Neo4j.
        """
        t, found = normalize(text), []
        # alias_index đã sắp xếp theo độ dài giảm dần: alias dài ("đái tháo đường típ 2") được thử trước alias ngắn
        for alias, name in self.alias_index:
            if alias in t and name not in found:
                found.append(name)
                # Xóa đoạn đã khớp để alias ngắn hơn nằm bên trong nó không khớp lặp lại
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
        """Bản networkx: lấy các quan hệ (head, rel, tail) quanh các node trong `names`."""
        out = []
        for n in names:
            if n not in self.g:
                continue
            # Lấy cả cạnh đi ra lẫn đi vào node, vì quan hệ có hướng nhưng ý nghĩa liên quan hai chiều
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
        """Bản Neo4j: cùng kết quả với bản networkx nhưng truy vấn bằng Cypher."""
        # Pattern (a)-[r]-(b) không có mũi tên nên khớp cả hai chiều; startNode/endNode khôi phục lại hướng thật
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


@lru_cache(maxsize=1)  # chỉ chạy 1 lần cho cả tiến trình; bật Neo4j sau đó thì phải restart uvicorn
def get_graph_store() -> GraphStore:
    """ĐIỂM KẾT NỐI KG DUY NHẤT: mọi agent đều lấy đối tượng đồ thị tri thức qua hàm này.

    Thứ tự: thử Neo4j -> nếu không kết nối được / DB rỗng thì dùng networkx trong bộ nhớ.
    Biến cấu hình (app/config.py, đọc từ .env): GRAPH_BACKEND, NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD.
    """
    # GRAPH_BACKEND=memory (ví dụ khi chạy test) thì bỏ qua Neo4j hoàn toàn
    if config.GRAPH_BACKEND != "memory":
        try:
            from neo4j import GraphDatabase
            # Mở kết nối tới Neo4j, chờ tối đa 3 giây
            driver = GraphDatabase.driver(config.NEO4J_URI, auth=(config.NEO4J_USER, config.NEO4J_PASSWORD),
                                          connection_timeout=3)
            driver.verify_connectivity()  # server không chạy thì ném lỗi -> xuống except
            with driver.session() as s:
                # Neo4j sống nhưng chưa nạp dữ liệu (chưa chạy ml.build_knowledge_graph) thì không dùng được
                if s.run("MATCH (n:Entity) RETURN count(n) AS c").single()["c"] > 0:
                    log.info("Using Neo4j graph store")
                    return Neo4jGraphStore(driver)
            log.warning("Neo4j is empty - run `python -m ml.build_knowledge_graph`; using memory graph")
        except Exception as exc:  # noqa: BLE001 - any connection problem -> fallback
            # Mọi lỗi kết nối đều không làm sập app, chỉ rơi xuống bản in-memory bên dưới
            log.warning("Neo4j unavailable (%s); using in-memory graph", exc.__class__.__name__)
    # Fallback: dựng đồ thị networkx từ knowledge/kg_triples.json, không cần Docker
    return MemoryGraphStore()
