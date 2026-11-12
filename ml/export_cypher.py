"""Export the knowledge graph (knowledge/*.json) to a standalone Cypher script.

The generated knowledge/DB_diabet.cypher can be pasted into Neo4j Browser or run with
`cypher-shell -f knowledge/DB_diabet.cypher`. It uses MERGE + constraints, so running it
several times never creates duplicates. JSON stays the single source of truth.

Run: python -m ml.export_cypher
"""
from __future__ import annotations

import json

from app import config

OUT = config.KNOWLEDGE_DIR / "DB_diabet.cypher"

SAMPLE_QUERIES = """
// ---------------------------------------------------------------------------
// Truy vấn mẫu (bỏ dấu // ở đầu dòng để chạy)
// 1) Các yếu tố làm tăng nguy cơ đái tháo đường típ 2
// MATCH (r:Entity)-[:INCREASES_RISK]->(:Entity {name: "Đái tháo đường típ 2"}) RETURN r.name;
// 2) Xét nghiệm nào dùng để chẩn đoán, với ngưỡng bao nhiêu
// MATCH (t:Test)-[d:DIAGNOSES]->(x) RETURN t.name, x.name, d.threshold;
// 3) Toàn bộ lân cận một bước của thực thể Hạ glucose máu
// MATCH (e:Entity {name: "Hạ glucose máu"})-[r]-(n) RETURN e, r, n;
// 4) Tài liệu nguồn hỗ trợ cho thực thể HbA1c
// MATCH (:Entity {name: "HbA1c"})-[:DESCRIBED_IN]->(d:Document) RETURN d.title, d.source, d.url;
// 5) Xem toàn bộ đồ thị
// MATCH (n)-[r]->(m) RETURN n, r, m;
"""


def lit(value) -> str:
    """Cypher literal for str / number / list of str (strings escaped)."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, list):
        return "[" + ", ".join(lit(v) for v in value) + "]"
    return '"' + str(value).replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ") + '"'


def props(d: dict) -> str:
    return "{" + ", ".join(f"{k}: {lit(v)}" for k, v in d.items()) + "}"


def build_script() -> str:
    kg = json.loads((config.KNOWLEDGE_DIR / "kg_triples.json").read_text(encoding="utf-8"))
    docs = json.loads((config.KNOWLEDGE_DIR / "documents.json").read_text(encoding="utf-8"))
    lines = [
        "// Đồ thị tri thức đái tháo đường – DiaAgent",
        "// Sinh tự động bởi `python -m ml.export_cypher` từ knowledge/kg_triples.json và documents.json.",
        f"// {len(kg['entities'])} thực thể, {len(kg['relations'])} quan hệ y khoa, {len(docs)} tài liệu.",
        "",
        "// 1. Ràng buộc duy nhất (chạy lại không tạo trùng)",
        "CREATE CONSTRAINT entity_name IF NOT EXISTS FOR (e:Entity) REQUIRE e.name IS UNIQUE;",
        "CREATE CONSTRAINT doc_id IF NOT EXISTS FOR (d:Document) REQUIRE d.id IS UNIQUE;",
        "",
        "// 2. Tài liệu nguồn",
    ]
    for d in docs:
        p = {k: d[k] for k in ("title", "topic", "source", "url", "text", "source_type", "reviewed")}
        lines.append(f"MERGE (d:Document {{id: {lit(d['id'])}}}) SET d += {props(p)};")
    lines += ["", "// 3. Thực thể (nhãn chung Entity + nhãn theo loại)"]
    for e in kg["entities"]:
        assert e["type"].isidentifier()
        lines.append(f"MERGE (n:Entity {{name: {lit(e['name'])}}}) SET n:{e['type']}, "
                     f"n.type = {lit(e['type'])}, n.aliases = {lit(e['aliases'])};")
    lines += ["", "// 4. Liên kết thực thể -> tài liệu hỗ trợ"]
    for e in kg["entities"]:
        for doc_id in e.get("docs", []):
            lines.append(f"MATCH (n:Entity {{name: {lit(e['name'])}}}), (d:Document {{id: {lit(doc_id)}}}) "
                         f"MERGE (n)-[:DESCRIBED_IN]->(d);")
    lines += ["", "// 5. Quan hệ y khoa"]
    for h, rel, t, p in kg["relations"]:
        assert rel.isidentifier()
        set_part = f" SET r += {props(p)}" if p else ""
        lines.append(f"MATCH (a:Entity {{name: {lit(h)}}}), (b:Entity {{name: {lit(t)}}}) "
                     f"MERGE (a)-[r:{rel}]->(b){set_part};")
    return "\n".join(lines) + "\n" + SAMPLE_QUERIES


def main():
    OUT.write_text(build_script(), encoding="utf-8")
    print(f"written {OUT} ({OUT.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
