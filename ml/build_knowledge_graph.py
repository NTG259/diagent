"""Load knowledge/kg_triples.json + documents.json into Neo4j.

Schema: (:Entity:<Type> {name, aliases}) -[:<REL> {props}]-> (:Entity)
        (:Document {id, title, source, url, text}) <-[:DESCRIBED_IN]- (:Entity)
Idempotent (MERGE). Run: python -m ml.build_knowledge_graph
"""
from __future__ import annotations

import json

from neo4j import GraphDatabase

from app import config


def main():
    kg = json.loads((config.KNOWLEDGE_DIR / "kg_triples.json").read_text(encoding="utf-8"))
    docs = json.loads((config.KNOWLEDGE_DIR / "documents.json").read_text(encoding="utf-8"))
    driver = GraphDatabase.driver(config.NEO4J_URI, auth=(config.NEO4J_USER, config.NEO4J_PASSWORD))
    with driver.session() as s:
        s.run("CREATE CONSTRAINT entity_name IF NOT EXISTS FOR (e:Entity) REQUIRE e.name IS UNIQUE")
        s.run("CREATE CONSTRAINT doc_id IF NOT EXISTS FOR (d:Document) REQUIRE d.id IS UNIQUE")
        for d in docs:
            s.run("MERGE (d:Document {id:$id}) SET d.title=$title, d.source=$source, d.url=$url, "
                  "d.topic=$topic, d.text=$text", **d)
        for e in kg["entities"]:
            # label names cannot be parameterised in Cypher -> validated identifier
            assert e["type"].isidentifier()
            s.run(f"MERGE (n:Entity {{name:$name}}) SET n:{e['type']}, n.aliases=$aliases, n.type=$type",
                  name=e["name"], aliases=e["aliases"], type=e["type"])
            for doc_id in e.get("docs", []):
                s.run("MATCH (n:Entity {name:$name}), (d:Document {id:$id}) MERGE (n)-[:DESCRIBED_IN]->(d)",
                      name=e["name"], id=doc_id)
        for h, rel, t, props in kg["relations"]:
            assert rel.isidentifier()
            s.run(f"MATCH (a:Entity {{name:$h}}), (b:Entity {{name:$t}}) MERGE (a)-[r:{rel}]->(b) SET r += $props",
                  h=h, t=t, props=props)
        stats = s.run("MATCH (n) WITH count(n) AS nodes MATCH ()-[r]->() RETURN nodes, count(r) AS rels").single()
    driver.close()
    print(f"Neo4j loaded: {stats['nodes']} nodes, {stats['rels']} relationships")


if __name__ == "__main__":
    main()
