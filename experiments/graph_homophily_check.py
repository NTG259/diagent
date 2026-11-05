"""Chương 9: đo độ đồng nhãn của cạnh (edge homophily) cho Karate và KG tiểu đường."""
import json
import networkx as nx
from exp_common import DIA_AGENT, save_json

kg = json.loads((DIA_AGENT / "knowledge" / "kg_triples.json").read_text(encoding="utf-8"))
t = {e["name"]: e["type"] for e in kg["entities"]}
E = {tuple(sorted((h, x))) for h, _, x, _ in kg["relations"]}      # cạnh vô hướng, loại trùng
same = sum(t[a] == t[b] for a, b in E)
K = nx.karate_club_graph()
ks = sum(K.nodes[a]["club"] == K.nodes[b]["club"] for a, b in K.edges())
out = {"kg": {"undirected_edges": len(E), "same_type_edges": same, "homophily": same / len(E),
              "connected": nx.is_connected(nx.Graph(list(E)))},
       "karate": {"edges": K.number_of_edges(), "same_club_edges": ks, "homophily": ks / K.number_of_edges()}}
print(out); save_json(out, "c9_homophily.json")
