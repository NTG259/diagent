"""Chunking, content-hash dedupe and the idempotent chunks.jsonl store.

Chunks (~800-1200 chars, split on paragraph boundaries) carry the metadata the retriever and the
report need: {id, source_type, url, title, site, fetched_at, chunk_index, text, reviewed}.
The store lives OUTSIDE the repo (copyrighted text); re-running keeps old data for sources that
fail, replaces data for sources that succeed, and leaves unchanged chunks byte-identical.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path

MIN_CHARS, TARGET_CHARS, MAX_CHARS = 800, 1000, 1200


def content_hash(text: str) -> str:
    norm = re.sub(r"\W+", " ", text.lower()).strip()
    return hashlib.sha1(norm.encode("utf-8")).hexdigest()


def _split_long(par: str) -> list[str]:
    """A paragraph longer than MAX_CHARS is cut on sentence boundaries."""
    out, cur = [], ""
    for sent in re.split(r"(?<=[.!?;])\s+", par):
        if cur and len(cur) + len(sent) + 1 > MAX_CHARS:
            out.append(cur)
            cur = ""
        cur = f"{cur} {sent}".strip()
        while len(cur) > MAX_CHARS:  # a single endless sentence: hard cut on a space
            cut = cur.rfind(" ", 0, MAX_CHARS)
            cut = cut if cut > 0 else MAX_CHARS
            out.append(cur[:cut])
            cur = cur[cut:].strip()
    if cur:
        out.append(cur)
    return out


def chunk_paragraphs(paragraphs: list[str]) -> list[str]:
    """Greedy packing of paragraphs into chunks of ~TARGET_CHARS (never above MAX_CHARS)."""
    pieces = [x for p in paragraphs for x in (_split_long(p) if len(p) > MAX_CHARS else [p])]
    chunks, cur = [], ""
    for piece in pieces:
        if cur and (len(cur) + len(piece) + 1 > MAX_CHARS or len(cur) >= TARGET_CHARS):
            chunks.append(cur)
            cur = ""
        cur = f"{cur}\n{piece}".strip()
    if cur:
        if chunks and len(cur) < MIN_CHARS // 2 and len(chunks[-1]) + len(cur) + 1 <= MAX_CHARS:
            chunks[-1] += "\n" + cur  # tiny tail is merged into the previous chunk
        else:
            chunks.append(cur)
    return chunks


def build_chunks(source_type: str, url: str, title: str, site: str, paragraphs: list[str],
                 fetched_at: str | None = None) -> list[dict]:
    fetched_at = fetched_at or datetime.now(timezone.utc).isoformat(timespec="seconds")
    uid = hashlib.sha1(url.encode()).hexdigest()[:8]
    return [{"id": f"{source_type}-{uid}-{i:03d}", "source_type": source_type, "url": url, "title": title,
             "site": site, "fetched_at": fetched_at, "chunk_index": i, "text": text, "reviewed": False}
            for i, text in enumerate(chunk_paragraphs(paragraphs))]


def load_chunks(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def merge_source(existing: list[dict], url: str, new: list[dict]) -> tuple[list[dict], dict]:
    """Replace the chunks of one URL with `new`; drop duplicates of text kept for OTHER sources.

    Unchanged chunks keep their old fetched_at/reviewed (so a re-run changes nothing and a human
    review flag is never lost). Returns (merged list, stats).
    """
    others = [c for c in existing if c["url"] != url]
    old_by_hash = {content_hash(c["text"]): c for c in existing if c["url"] == url}
    seen = {content_hash(c["text"]) for c in others}
    kept, dup = [], 0
    for c in new:
        h = content_hash(c["text"])
        if h in seen:
            dup += 1
            continue
        seen.add(h)
        if h in old_by_hash:
            c = {**c, "fetched_at": old_by_hash[h]["fetched_at"], "reviewed": old_by_hash[h].get("reviewed", False)}
        kept.append(c)
    for i, c in enumerate(kept):  # re-number after dropping duplicates
        c["chunk_index"], c["id"] = i, f"{c['source_type']}-{c['id'].split('-')[1]}-{i:03d}"
    return others + kept, {"chunks": len(kept), "duplicates": dup}


def save_chunks(path: Path, chunks: list[dict]) -> None:
    """Atomic write (temp file + replace) so a crash never corrupts the existing store."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in chunks), encoding="utf-8")
    os.replace(tmp, path)
