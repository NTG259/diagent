"""Test configuration: use the in-memory knowledge graph so tests never need Neo4j."""
import os

os.environ["GRAPH_BACKEND"] = "memory"
os.environ["LLM_PROVIDER"] = "none"
