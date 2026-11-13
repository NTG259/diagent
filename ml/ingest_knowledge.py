"""Ingest public web pages and PDF guidelines into the knowledge chunk store.

Sources: knowledge/web_sources.json, knowledge/pdf_sources.json (committed).
Output : <DATA_DIR>/../kb/chunks.jsonl (NOT committed - copyrighted text; chunks are marked reviewed=false).
         <DATA_DIR>/../kb/raw/<site>/*.html|*.pdf + raw/manifest.json - the original downloaded files.

Run: python -m ml.ingest_knowledge            # web + pdf (chunks + raw originals)
     python -m ml.ingest_knowledge --web      # only web pages
     python -m ml.ingest_knowledge --pdf      # only PDFs
     python -m ml.ingest_knowledge --raw-only # download the originals only, chunks.jsonl untouched
     python -m ml.ingest_knowledge --no-raw   # chunks only, do not keep the originals
     python -m ml.ingest_knowledge --dry-run  # fetch + extract, print stats, write nothing
Idempotent: re-running replaces chunks of sources that were fetched, keeps old chunks of sources that failed.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter

from app import config
from ml.kb_ingest.chunk_store import build_chunks, load_chunks, merge_source, save_chunks
from ml.kb_ingest.polite_fetcher import FetchError, PoliteFetcher
from ml.kb_ingest.raw_archive import RawArchive
from ml.kb_ingest.text_extractors import extract_html, extract_pdf

MIN_TOTAL_CHARS = 600  # a page with less main text than this is a menu/redirect page, not an article


def ingest_source(fetcher: PoliteFetcher, src: dict, kind: str,
                  archive: RawArchive | None = None) -> tuple[str, list[dict]]:
    """Fetch one source -> (final_url, chunks). Raises FetchError when nothing usable was obtained.
    With `archive`, the original bytes are kept on disk before extraction."""
    body, final_url = fetcher.fetch(src["url"], "pdf" if kind == "pdf" else "html")
    if archive is not None:
        archive.save(src, kind, body, final_url)
    if kind == "pdf":
        title, paras = extract_pdf(body, src.get("max_pages", 400), src.get("first_page", 1))
    else:
        title, paras = extract_html(body.decode("utf-8", errors="replace"))
    if sum(map(len, paras)) < MIN_TOTAL_CHARS:
        raise FetchError("no substantial article text extracted")
    chunks = build_chunks("pdf" if kind == "pdf" else "web", src["url"], src.get("title") or title, src["site"], paras)
    if "max_chunks" in src:  # long guidelines: keep the first N chunks only (small, focused KB)
        chunks = chunks[: src["max_chunks"]]
    return final_url, chunks


def archive_source(fetcher: PoliteFetcher, src: dict, kind: str, archive: RawArchive) -> dict:
    """Download one source and keep only the original file (no extraction, chunk store untouched)."""
    body, final_url = fetcher.fetch(src["url"], "pdf" if kind == "pdf" else "html")
    return archive.save(src, kind, body, final_url)


def run(kinds: list[str], dry_run: bool = False, fetcher: PoliteFetcher | None = None,
        archive: RawArchive | None = None, raw_only: bool = False) -> dict:
    """Ingest sources. `archive` keeps the originals; `raw_only` downloads originals without touching chunks."""
    if raw_only and archive is None:
        raise ValueError("raw_only needs an archive")
    fetcher = fetcher or PoliteFetcher()
    store = load_chunks(config.CHUNKS_PATH)
    report = {"ok": [], "failed": []}
    for kind in kinds:
        sources = json.loads((config.KNOWLEDGE_DIR / f"{kind}_sources.json").read_text(encoding="utf-8"))
        for src in sources:
            try:
                if raw_only:
                    entry = archive_source(fetcher, src, kind, archive)
                    report["ok"].append({"url": src["url"], "site": src["site"], "kind": kind, "chunks": 0,
                                         "file": entry["file"], "bytes": entry["bytes"]})
                    print(f"  raw  {src['url']} -> {entry['file']} ({entry['bytes']:,} bytes)")
                    continue
                _, chunks = ingest_source(fetcher, src, kind, archive)
            except FetchError as exc:
                report["failed"].append({"url": src["url"], "reason": str(exc)})
                print(f"  FAIL {src['url']}: {exc}")
                continue
            store, stats = merge_source(store, src["url"], chunks)
            report["ok"].append({"url": src["url"], "site": src["site"], "kind": kind, **stats})
            print(f"  ok   {src['url']}: {stats['chunks']} chunks ({stats['duplicates']} duplicates dropped)")
    if not dry_run and not raw_only and report["ok"]:
        save_chunks(config.CHUNKS_PATH, store)
    report["total_chunks"] = len(store)
    return report


def summarize(report: dict) -> str:
    by_site = Counter()
    for r in report["ok"]:
        by_site[r["site"]] += r["chunks"]
    kinds = Counter(r["kind"] for r in report["ok"])
    lines = [f"sources ok: {len(report['ok'])} (web {kinds['web']}, pdf {kinds['pdf']}); failed: {len(report['failed'])}",
             f"total chunks in store: {report['total_chunks']} -> {config.CHUNKS_PATH}"]
    if report["ok"] and all("file" in r for r in report["ok"]):  # --raw-only: report downloaded files, not chunks
        files, size = Counter(r["site"] for r in report["ok"]), Counter()
        for r in report["ok"]:
            size[r["site"]] += r["bytes"]
        return "\n".join(lines + [f"  {s}: {n} raw files, {size[s] / 1e6:.1f} MB" for s, n in files.most_common()])
    lines += [f"  {site}: {n} chunks" for site, n in by_site.most_common()]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--web", action="store_true")
    ap.add_argument("--pdf", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--raw-only", action="store_true", help="download original files only, keep chunks.jsonl")
    ap.add_argument("--no-raw", action="store_true", help="do not keep the original files")
    a = ap.parse_args()
    if a.raw_only and a.no_raw:
        ap.error("--raw-only and --no-raw are mutually exclusive")
    kinds = [k for k, on in (("web", a.web), ("pdf", a.pdf)) if on] or ["web", "pdf"]
    archive = None if (a.no_raw or a.dry_run) else RawArchive(config.RAW_DIR)
    print(summarize(run(kinds, a.dry_run, archive=archive, raw_only=a.raw_only)))
    if archive is not None:
        print(f"raw originals: {len(archive.entries)} files -> {config.RAW_DIR} (index: {archive.manifest_path.name})")


if __name__ == "__main__":
    main()
