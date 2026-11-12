"""Quantitative evaluation of the Knowledge Agent (retrieval) and Rule Agent (safety).

Retrieval: Recall@1, Recall@3, MRR on a labelled benchmark (relevant ids = manual documents),
TF-IDF only vs GraphRAG (KG entity boosting), measured on (a) manual documents only and
(b) manual documents + ingested web/PDF chunks (if chunks.jsonl exists). Because the benchmark
labels point to manual documents, (b) also reports a source-agnostic topic hit rate: the top
result counts as a hit if it is a labelled document OR mentions a KG entity attached to one.
Out-of-domain rejection and per-category safety accuracy are reported too.
Run: python -m ml.evaluate_agents
"""
from __future__ import annotations

import json
import os

os.environ.setdefault("GRAPH_BACKEND", "memory")

from app import config  # noqa: E402
from app.agents.knowledge_agent import GENERIC_ENTITIES, NO_ENTITY_MIN_SCORE, boost_ids, gate_threshold, in_domain  # noqa: E402
from app.agents.rule_agent import RuleAgent  # noqa: E402
from app.kb.document_retriever import DocumentRetriever  # noqa: E402
from app.kb.graph_store import get_graph_store  # noqa: E402
from ml.common import REPORTS_DIR, save_json  # noqa: E402


def rank_metrics(results: list[list[str]], relevant: list[list[str]]) -> dict:
    r1 = r3 = mrr = 0.0
    for ranked, rel in zip(results, relevant):
        ranks = [i + 1 for i, d in enumerate(ranked) if d in rel]
        r1 += bool(ranks and ranks[0] == 1)
        r3 += bool(ranks and ranks[0] <= 3)
        mrr += 1 / ranks[0] if ranks else 0
    n = len(results)
    return {"recall@1": round(r1 / n, 3), "recall@3": round(r3 / n, 3), "mrr": round(mrr / n, 3), "n": n}


def doc_entities(doc: dict, ret: DocumentRetriever, kg) -> set[str]:
    """Specific KG entities attached to / mentioned in a document or chunk."""
    if doc["id"] in ret.chunk_entities:
        ents = set(ret.chunk_entities[doc["id"]])
    else:
        ents = {n for n, e in kg.entities.items() if doc["id"] in e.get("docs", [])}
    return ents - GENERIC_ENTITIES


def topic_hit_rate(top1: list[dict | None], relevant: list[list[str]], ret, kg) -> float:
    hits = 0
    for doc, rel in zip(top1, relevant):
        if doc is None:
            continue
        wanted = {n for n, e in kg.entities.items() if set(e.get("docs", [])) & set(rel)} - GENERIC_ENTITIES
        hits += doc["id"] in rel or bool(wanted & doc_entities(doc, ret, kg))
    return round(hits / len(relevant), 3)


def eval_retrieval(bench: dict, ret: DocumentRetriever, kg) -> dict:
    items, rel = bench["retrieval"], [i["relevant"] for i in bench["retrieval"]]
    plain = [[d["id"] for d in ret.search(i["q"], top_k=5)] for i in items]
    graph_docs = [ret.search(i["q"], top_k=5, boost_ids=boost_ids(kg.link_entities(i["q"]), ret)) for i in items]
    graph = [[d["id"] for d in ds] for ds in graph_docs]
    top1 = [ds[0] if ds else None for ds in graph_docs]
    def gate(q, thr):
        ents = kg.link_entities(q)
        return in_domain(ents, ret.search(q, boost_ids=boost_ids(ents, ret)), thr)

    thr = gate_threshold(ret)
    rejected = sum(not gate(q, thr) for q in bench["out_of_domain"])
    rejected_old = sum(not gate(q, NO_ENTITY_MIN_SCORE) for q in bench["out_of_domain"])
    kinds = [d["source_type"] for ds in graph_docs for d in ds[:3]]
    return {"corpus": {"manual": len(ret.docs) - ret.n_chunks, "chunks": ret.n_chunks},
            "tfidf_only": rank_metrics(plain, rel), "graphrag": rank_metrics(graph, rel),
            "graphrag_topic_hit@1": topic_hit_rate(top1, rel, ret, kg),
            "top3_share_non_manual": round(sum(k != "manual" for k in kinds) / max(1, len(kinds)), 3),
            "out_of_domain_rejection": {"rejected": rejected, "n": len(bench["out_of_domain"]),
                                        "rate": round(rejected / len(bench["out_of_domain"]), 3)},
            "out_of_domain_rejection_at_gate_0.15": {"rejected": rejected_old, "n": len(bench["out_of_domain"])},
            "no_entity_gate": thr,
            "in_domain_answered": {"answered": sum(gate(i["q"], thr) for i in items), "n": len(items)},
            "min_score": config.RETRIEVAL_MIN_SCORE}


def eval_safety(bench: dict) -> dict:
    agent, per_cat, correct, rows = RuleAgent(), {}, 0, []
    for item in bench["safety"]:
        got = agent.evaluate(item["q"]).category
        ok = got == item["expect"]
        correct += ok
        c = per_cat.setdefault(item["expect"] or "allowed", [0, 0])
        c[0] += ok
        c[1] += 1
        rows.append({"q": item["q"], "expect": item["expect"], "got": got, "ok": ok})
    return {"accuracy": round(correct / len(rows), 3), "n": len(rows),
            "per_category": {k: f"{a}/{b}" for k, (a, b) in per_cat.items()}, "cases": rows}


def main():
    bench = json.loads((config.KNOWLEDGE_DIR / "evaluation_benchmark.json").read_text(encoding="utf-8"))
    kg = get_graph_store()
    report = {"retrieval": eval_retrieval(bench, DocumentRetriever(use_chunks=False), kg)}
    with_chunks = DocumentRetriever(use_chunks=True)
    if with_chunks.n_chunks:
        report["retrieval_with_web_pdf_chunks"] = eval_retrieval(bench, with_chunks, kg)
    report["safety"] = eval_safety(bench)
    save_json(report, REPORTS_DIR / "agent_evaluation.json")
    for k in ("retrieval", "retrieval_with_web_pdf_chunks"):
        if k in report:
            print(k, json.dumps(report[k], ensure_ascii=False))
    print("safety", report["safety"]["accuracy"], report["safety"]["per_category"])
    for r in report["safety"]["cases"]:
        if not r["ok"]:
            print("  MISS", r)


if __name__ == "__main__":
    main()
