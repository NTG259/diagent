"""Knowledge ingestion: chunker, store merge, polite fetcher (robots, HTTPS, redirects, size) - no network."""
import json

import httpx
import pytest

from ml import ingest_knowledge
from ml.kb_ingest.chunk_store import (MAX_CHARS, build_chunks, chunk_paragraphs, content_hash, load_chunks,
                                      merge_source, save_chunks)
from ml.kb_ingest.polite_fetcher import FetchError, PoliteFetcher
from ml.kb_ingest.raw_archive import RawArchive, slugify
from ml.kb_ingest.text_extractors import extract_html, extract_pdf

HTML = """<html><head><title>Site | Tiểu đường</title><meta property="og:title" content="Tiểu đường là gì"></head>
<body><nav><p>Trang chủ Giới thiệu Liên hệ Đặt lịch khám ngay hôm nay nhé các bạn</p></nav>
<script>var tracking = "x";</script>
<article><h1>Tiểu đường là gì</h1>
<p>Đái tháo đường là bệnh rối loạn chuyển hóa mạn tính với đặc trưng là tăng glucose máu kéo dài.</p>
<h2>Triệu chứng</h2>
<p>Người bệnh thường khát nhiều, tiểu nhiều, sụt cân không rõ nguyên nhân và hay mệt mỏi.</p>
<div class="related-posts"><p>Bài viết liên quan: mười món ăn tốt cho người bị tiểu đường típ hai</p></div>
</article><footer><p>Bản quyền thuộc về bệnh viện, mọi quyền được bảo lưu trên toàn quốc.</p></footer></body></html>"""


def make_pdf(text: str) -> bytes:
    """Minimal one-page PDF with a Helvetica text line (pypdf rebuilds the xref table itself)."""
    stream = f"BT /F1 12 Tf 72 700 Td ({text}) Tj ET".encode()
    objs = [b"<< /Type /Catalog /Pages 2 0 R >>", b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
            b"/Resources << /Font << /F1 5 0 R >> >> >>",
            b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    out = b"%PDF-1.4\n"
    for i, o in enumerate(objs, 1):
        out += b"%d 0 obj\n" % i + o + b"\nendobj\n"
    return out + b"trailer\n<< /Root 1 0 R /Size 6 >>\nstartxref\n0\n%%EOF\n"


def fetcher(handler) -> PoliteFetcher:
    return PoliteFetcher(httpx.Client(transport=httpx.MockTransport(handler)), delay=(0, 0))


def site(pages: dict, robots="User-agent: *\nAllow: /"):
    def handler(req: httpx.Request):
        if req.url.path == "/robots.txt":
            return httpx.Response(200, text=robots) if robots is not None else httpx.Response(404)
        body = pages.get(req.url.path)
        if body is None:
            return httpx.Response(404)
        if isinstance(body, httpx.Response):
            return body
        return httpx.Response(200, content=body, headers={"content-type": "text/html; charset=utf-8"})
    return handler


# ---------------------------------------------------------------- extraction
def test_html_extraction_drops_navigation_footer_scripts_and_related_blocks():
    title, paras = extract_html(HTML)
    text = " ".join(paras)
    assert title == "Tiểu đường là gì"
    assert "tăng glucose máu" in text and "Triệu chứng" in paras and "khát nhiều" in text
    for junk in ("Trang chủ", "tracking", "Bản quyền", "Bài viết liên quan"):
        assert junk not in text


def test_pdf_extraction_reads_text():
    txt = "Diabetes is a chronic metabolic disease characterised by elevated blood glucose levels over time."
    _, paras = extract_pdf(make_pdf(txt))
    assert paras and "elevated blood glucose" in paras[0]


# ------------------------------------------------------------------ chunking
def test_chunks_respect_size_and_paragraph_boundaries():
    paras = [f"Đoạn {i}: " + "đường huyết cao kéo dài gây biến chứng. " * 8 for i in range(12)]
    chunks = chunk_paragraphs(paras)
    assert len(chunks) > 1 and all(len(c) <= MAX_CHARS for c in chunks)
    assert all(any(c.startswith(p[:15]) for p in paras) for c in chunks)  # every chunk starts at a paragraph start
    assert " ".join("\n".join(chunks).split()) == " ".join(" ".join(paras).split())  # nothing lost or reordered


def test_overlong_paragraph_is_split_on_sentences():
    para = "Câu số một nói về glucose. " * 120
    chunks = chunk_paragraphs([para])
    assert len(chunks) >= 3 and all(len(c) <= MAX_CHARS for c in chunks)


def test_chunk_metadata():
    c = build_chunks("web", "https://x.vn/a", "Tiêu đề", "x.vn", ["Đoạn văn đủ dài. " * 10])[0]
    assert {"id", "source_type", "url", "title", "site", "fetched_at", "chunk_index", "text", "reviewed"} <= set(c)
    assert c["reviewed"] is False and c["source_type"] == "web" and c["chunk_index"] == 0


# -------------------------------------------------------------- store/merge
def test_merge_is_idempotent_dedupes_and_keeps_review_flag():
    a = build_chunks("web", "https://x.vn/a", "A", "x.vn", ["Nội dung bài A về đường huyết. " * 10])
    store, st = merge_source([], "https://x.vn/a", a)
    assert st == {"chunks": 1, "duplicates": 0}
    store[0]["reviewed"] = True  # a human reviewed it
    again, _ = merge_source(store, "https://x.vn/a", build_chunks("web", "https://x.vn/a", "A", "x.vn",
                                                                  ["Nội dung bài A về đường huyết. " * 10]))
    assert again == store and again[0]["reviewed"] is True
    dup = build_chunks("web", "https://y.vn/b", "B", "y.vn", ["Nội dung bài A về đường huyết. " * 10])
    merged, st2 = merge_source(store, "https://y.vn/b", dup)  # same text on another site -> dropped
    assert st2["duplicates"] == 1 and len(merged) == 1
    assert content_hash("A  b!") == content_hash("a B")


def test_save_and_load_roundtrip(tmp_path):
    chunks = build_chunks("pdf", "https://x.vn/a.pdf", "T", "x.vn", ["Văn bản tiếng Việt có dấu. " * 12])
    save_chunks(tmp_path / "kb" / "chunks.jsonl", chunks)
    assert load_chunks(tmp_path / "kb" / "chunks.jsonl") == chunks
    assert load_chunks(tmp_path / "missing.jsonl") == []


# ------------------------------------------------------------------- fetcher
def test_fetcher_happy_path_sends_custom_user_agent():
    seen = []

    def handler(req):
        seen.append(req.headers["user-agent"])
        return site({"/a": b"<html>ok</html>"})(req)
    body, url = fetcher(handler).fetch("https://x.vn/a")
    assert body == b"<html>ok</html>" and url == "https://x.vn/a"
    assert all("DiaAgent-edu-crawler" in ua for ua in seen)


def test_fetcher_respects_robots_disallow():
    f = fetcher(site({"/private/a": b"x", "/ok": b"y"}, robots="User-agent: *\nDisallow: /private/"))
    with pytest.raises(FetchError, match="robots"):
        f.fetch("https://x.vn/private/a")
    assert f.fetch("https://x.vn/ok")[0] == b"y"


def test_fetcher_blocks_when_robots_unreachable_but_allows_missing_robots():
    def broken(req):
        return httpx.Response(503)
    with pytest.raises(FetchError, match="robots"):
        fetcher(broken).fetch("https://x.vn/a")
    assert fetcher(site({"/a": b"fine"}, robots=None)).fetch("https://x.vn/a")[0] == b"fine"


def test_fetcher_rejects_plain_http():
    with pytest.raises(FetchError, match="HTTPS"):
        fetcher(site({})).fetch("http://x.vn/a")


def test_fetcher_follows_same_host_redirect_only():
    pages = {"/old": httpx.Response(301, headers={"location": "https://www.x.vn/new"}),
             "/new": b"moved", "/out": httpx.Response(302, headers={"location": "https://evil.example/a"}),
             "/down": httpx.Response(302, headers={"location": "http://x.vn/a"})}
    f = fetcher(site(pages))
    body, final = f.fetch("https://x.vn/old")
    assert body == b"moved" and final == "https://www.x.vn/new"
    for path in ("/out", "/down"):
        with pytest.raises(FetchError, match="redirect"):
            f.fetch("https://x.vn" + path)


def test_fetcher_size_limit_status_and_content_type():
    big = httpx.Response(200, content=b"a" * 3_100_000, headers={"content-type": "text/html"})
    f = fetcher(site({"/big": big, "/img": httpx.Response(200, content=b"x", headers={"content-type": "image/png"})}))
    with pytest.raises(FetchError, match="larger"):
        f.fetch("https://x.vn/big")
    with pytest.raises(FetchError, match="content-type"):
        f.fetch("https://x.vn/img")
    with pytest.raises(FetchError, match="404"):
        f.fetch("https://x.vn/none")


# -------------------------------------------------------- end-to-end ingest
def test_run_ingests_and_failures_keep_old_data(tmp_path, monkeypatch):
    kb = tmp_path / "kb"
    kb_dir = tmp_path / "knowledge"
    kb_dir.mkdir()
    ok_url, bad_url = "https://x.vn/ok", "https://x.vn/bad"
    (kb_dir / "web_sources.json").write_text(json.dumps([{"url": ok_url, "site": "x.vn"}, {"url": bad_url, "site": "x.vn"}]))
    monkeypatch.setattr(ingest_knowledge.config, "KNOWLEDGE_DIR", kb_dir)
    monkeypatch.setattr(ingest_knowledge.config, "CHUNKS_PATH", kb / "chunks.jsonl")
    article = "<html><body><article>" + "".join(f"<p>Đoạn {i}: glucose máu tăng cao kéo dài gây biến chứng mạch máu và thần kinh.</p>"
                                              for i in range(14)) + "</article></body></html>"
    rep = ingest_knowledge.run(["web"], fetcher=fetcher(site({"/ok": article.encode(), "/bad": b"<html><body>hi</body></html>"})))
    assert [r["url"] for r in rep["ok"]] == [ok_url] and rep["failed"][0]["url"] == bad_url
    first = (kb / "chunks.jsonl").read_bytes()
    assert load_chunks(kb / "chunks.jsonl")[0]["site"] == "x.vn"
    # second run: network down for everything -> old chunks are kept untouched
    def down(req):
        return httpx.Response(503)
    rep2 = ingest_knowledge.run(["web"], fetcher=fetcher(down))
    assert not rep2["ok"] and (kb / "chunks.jsonl").read_bytes() == first
    # third run: same content again -> byte-identical file (idempotent)
    ingest_knowledge.run(["web"], fetcher=fetcher(site({"/ok": article.encode()})))
    assert (kb / "chunks.jsonl").read_bytes() == first


# ------------------------------------------------------------ raw archive
def test_slugify_is_readable_ascii():
    assert slugify("https://www.vinmec.com/vie/bai-viet/benh-tieu-duong-la-gi-vi") == "benh-tieu-duong-la-gi-vi"
    assert slugify("https://x.vn/files/2_%20T%C3%80I%20LI%E1%BB%86U%20%C4%90%C3%94NG.pdf") == "2-tai-lieu-dong"
    assert slugify("https://x.vn/") == "x-vn"


def test_raw_archive_saves_original_and_manifest(tmp_path, monkeypatch):
    kb_dir = tmp_path / "knowledge"
    kb_dir.mkdir()
    ok_url = "https://x.vn/bai-viet/tieu-duong"
    (kb_dir / "web_sources.json").write_text(json.dumps([{"url": ok_url, "site": "x.vn", "title": "T"}]))
    monkeypatch.setattr(ingest_knowledge.config, "KNOWLEDGE_DIR", kb_dir)
    monkeypatch.setattr(ingest_knowledge.config, "CHUNKS_PATH", tmp_path / "kb" / "chunks.jsonl")
    article = ("<html><body><article>" + "".join(f"<p>Đoạn {i}: glucose máu tăng cao kéo dài gây biến chứng mạch máu.</p>"
                                                 for i in range(14)) + "</article></body></html>").encode()
    archive = RawArchive(tmp_path / "kb" / "raw")
    # raw-only: original saved, chunk store not written
    rep = ingest_knowledge.run(["web"], fetcher=fetcher(site({"/bai-viet/tieu-duong": article})), archive=archive,
                               raw_only=True)
    entry = json.loads(archive.manifest_path.read_text(encoding="utf-8"))[0]
    assert rep["ok"][0]["file"] == entry["file"] and entry["file"].startswith("x.vn/") and entry["file"].endswith(".html")
    assert (archive.root / entry["file"]).read_bytes() == article and entry["bytes"] == len(article)
    assert not (tmp_path / "kb" / "chunks.jsonl").exists()
    # normal run with archive: chunks written and manifest still one entry per URL (re-fetch overwrites)
    ingest_knowledge.run(["web"], fetcher=fetcher(site({"/bai-viet/tieu-duong": article})), archive=archive)
    assert load_chunks(tmp_path / "kb" / "chunks.jsonl") and len(RawArchive(archive.root).entries) == 1


def test_raw_only_requires_archive():
    with pytest.raises(ValueError):
        ingest_knowledge.run(["web"], raw_only=True)
