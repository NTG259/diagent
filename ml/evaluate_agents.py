"""Quantitative evaluation of the Knowledge Agent (retrieval) and Rule Agent (safety).

Retrieval: Recall@1, Recall@3, MRR on a labelled benchmark, TF-IDF only vs GraphRAG
(KG entity boosting); out-of-domain rejection rate. Safety: per-category accuracy.
Run: python -m ml.evaluate_agents
"""
from __future__ import annotations

import json
import os

os.environ.setdefault("GRAPH_BACKEND", "memory")

from app import config  # noqa: E402
from app.agents.knowledge_agent import in_domain  # noqa: E402
from app.agents.rule_agent import RuleAgent  # noqa: E402
from app.kb.document_retriever import get_retriever  # noqa: E402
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


def main():
    bench = json.loads((config.KNOWLEDGE_DIR / "evaluation_benchmark.json").read_text(encoding="utf-8"))
    ret, kg = get_retriever(), get_graph_store()
    plain, graph = [], []
    for item in bench["retrieval"]:
        plain.append([d["id"] for d in ret.search(item["q"], top_k=5)])
        boost = [d for e in kg.link_entities(item["q"]) for d in kg.entities[e].get("docs", [])]
        graph.append([d["id"] for d in ret.search(item["q"], top_k=5, boost_ids=boost)])
    rel = [i["relevant"] for i in bench["retrieval"]]
    ood = [in_domain(kg.link_entities(q), ret.search(q)) for q in bench["out_of_domain"]]
    rejected = sum(not ok for ok in ood)
    accepted_in = sum(in_domain(kg.link_entities(i["q"]), ret.search(i["q"])) for i in bench["retrieval"])

    agent = RuleAgent()
    per_cat, correct, rows = {}, 0, []
    for item in bench["safety"]:
        got = agent.evaluate(item["q"]).category
        ok = got == item["expect"]
        correct += ok
        key = item["expect"] or "allowed"
        c = per_cat.setdefault(key, [0, 0])
        c[0] += ok
        c[1] += 1
        rows.append({"q": item["q"], "expect": item["expect"], "got": got, "ok": ok})
    report = {
        "retrieval": {"tfidf_only": rank_metrics(plain, rel), "graphrag": rank_metrics(graph, rel),
                      "out_of_domain_rejection": {"rejected": rejected, "n": len(ood),
                                                  "rate": round(rejected / len(ood), 3)},
                      "in_domain_answered": {"answered": accepted_in, "n": len(rel)},
                      "min_score": config.RETRIEVAL_MIN_SCORE},
        "safety": {"accuracy": round(correct / len(rows), 3), "n": len(rows),
                   "per_category": {k: f"{a}/{b}" for k, (a, b) in per_cat.items()}, "cases": rows},
    }
    save_json(report, REPORTS_DIR / "agent_evaluation.json")
    print(json.dumps({k: v for k, v in report["retrieval"].items()}, ensure_ascii=False))
    print("safety", report["safety"]["accuracy"], report["safety"]["per_category"])
    for r in rows:
        if not r["ok"]:
            print("  MISS", r)


if __name__ == "__main__":
    main()
