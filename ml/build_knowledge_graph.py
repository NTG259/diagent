"""Load knowledge/kg_triples.json + documents.json into Neo4j.

Schema: (:Entity:<Type> {name, aliases}) -[:<REL> {props}]-> (:Entity)
        (:Document {id, title, source, url, text}) <-[:DESCRIBED_IN]- (:Entity)
        (:Chunk {id, url, site, source_type, reviewed, text}) -[:MENTIONS]-> (:Entity)   [optional, from chunks.jsonl]
Idempotent (MERGE). Run: python -m ml.build_knowledge_graph
"""
from __future__ import annotations

import json

from neo4j import GraphDatabase

from app import config
from app.kb.chunk_entity_links import link_chunks
from app.kb.document_retriever import load_chunk_docs


def load_chunks(session) -> None:
    """Optional: web/PDF chunks as (:Chunk)-[:MENTIONS]->(:Entity). Skipped when no chunk store exists."""
    chunks = load_chunk_docs()
    if not chunks:
        print("No chunks.jsonl found - skipping (:Chunk) nodes (run python -m ml.ingest_knowledge)")
        return
    session.run("CREATE CONSTRAINT chunk_id IF NOT EXISTS FOR (c:Chunk) REQUIRE c.id IS UNIQUE")
    links = link_chunks(chunks)
    for c in chunks:
        session.run("MERGE (c:Chunk {id:$id}) SET c.title=$title, c.url=$url, c.site=$site, c.source_type=$st, "
                    "c.reviewed=$rv, c.chunk_index=$ix, c.text=$text",
                    id=c["id"], title=c["title"], url=c["url"], site=c["site"], st=c["source_type"],
                    rv=c["reviewed"], ix=c["chunk_index"], text=c["text"])
        for name in links[c["id"]]:
            session.run("MATCH (c:Chunk {id:$id}), (e:Entity {name:$name}) MERGE (c)-[:MENTIONS]->(e)", id=c["id"], name=name)
    print(f"Loaded {len(chunks)} chunks with {sum(map(len, links.values()))} MENTIONS links")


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
        load_chunks(s)
        stats = s.run("MATCH (n) WITH count(n) AS nodes MATCH ()-[r]->() RETURN nodes, count(r) AS rels").single()
    driver.close()
    print(f"Neo4j loaded: {stats['nodes']} nodes, {stats['rels']} relationships")


if __name__ == "__main__":
    main()
