"""Raw archive of fetched sources: the original HTML/PDF bytes next to the chunk store.

Layout (outside git, copyrighted content):
    <KB_DIR>/raw/<site>/<sha1(url)[:8]>-<slug>.html|.pdf
    <KB_DIR>/raw/manifest.json   one entry per source URL (file, final_url, fetched_at, bytes, sha256)

Chunks keep their source `url`, so every chunk can be traced back to the archived original via the manifest.
"""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import unquote, urlparse

MANIFEST = "manifest.json"


def slugify(url: str, max_len: int = 60) -> str:
    """Readable ASCII file stem from the last URL path segment (falls back to the host)."""
    path = unquote(urlparse(url).path).rstrip("/")
    stem = path.rsplit("/", 1)[-1] or urlparse(url).hostname or "page"
    stem = re.sub(r"\.(html?|pdf|aspx?)$", "", stem, flags=re.I)
    stem = unicodedata.normalize("NFKD", stem.replace("đ", "d").replace("Đ", "D"))
    stem = re.sub(r"[^A-Za-z0-9]+", "-", stem.encode("ascii", "ignore").decode()).strip("-").lower()
    return (stem or "page")[:max_len].rstrip("-")


class RawArchive:
    """Writes original response bodies and keeps manifest.json in sync (idempotent per URL)."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.manifest_path = self.root / MANIFEST
        self.entries: dict[str, dict] = {}
        if self.manifest_path.exists():
            self.entries = {e["url"]: e for e in json.loads(self.manifest_path.read_text(encoding="utf-8"))}

    def path_for(self, src: dict, kind: str) -> Path:
        uid = hashlib.sha1(src["url"].encode()).hexdigest()[:8]
        ext = "pdf" if kind == "pdf" else "html"
        return self.root / src["site"] / f"{uid}-{slugify(src['url'])}.{ext}"

    def save(self, src: dict, kind: str, body: bytes, final_url: str) -> dict:
        """Store the bytes and update the manifest entry of this source URL."""
        path = self.path_for(src, kind)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(body)
        entry = {"url": src["url"], "final_url": final_url, "site": src["site"], "kind": kind,
                 "title": src.get("title", ""), "file": path.relative_to(self.root).as_posix(),
                 "bytes": len(body), "sha256": hashlib.sha256(body).hexdigest(),
                 "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        self.entries[src["url"]] = entry
        self._write_manifest()
        return entry

    def _write_manifest(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        rows = sorted(self.entries.values(), key=lambda e: (e["site"], e["url"]))
        self.manifest_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
