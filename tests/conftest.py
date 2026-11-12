"""Test configuration: use the in-memory knowledge graph so tests never need Neo4j."""
import os
import tempfile

os.environ["GRAPH_BACKEND"] = "memory"
os.environ["LLM_PROVIDER"] = "none"
# audit logs of the test run go to a throw-away folder, never into artifacts/audit
os.environ["AUDIT_DIR"] = tempfile.mkdtemp(prefix="diaagent-audit-")
# keep tests independent of locally ingested web/PDF chunks
os.environ.setdefault("USE_WEB_CHUNKS", "0")
