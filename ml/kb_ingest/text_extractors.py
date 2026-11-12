"""Main-text extraction: HTML articles (beautifulsoup4) and PDFs (pypdf) -> clean paragraphs."""
from __future__ import annotations

import io
import re
import unicodedata

from bs4 import BeautifulSoup
from pypdf import PdfReader

DROP_TAGS = ["script", "style", "noscript", "svg", "iframe", "form", "nav", "footer", "header", "aside",
             "button", "select", "template"]
# class/id fragments of boilerplate blocks (menus, share bars, related posts, comments, ads...)
BOILER_RE = re.compile(r"(^|[-_ ])(nav|menu|footer|sidebar|breadcrumb|share|social|related|comment|banner|cookie|"
                       r"popup|modal|advert|ads|promo|tag|author-box|newsletter|rating|booking|hotline)([-_ ]|$)", re.I)
MIN_PARAGRAPH = 40  # characters; shorter lines are usually UI labels
LISTING_RE = re.compile(r"^\d{1,2}/\d{1,2}/\d{4}\s*\|")  # "31/12/2023 | Title" = related-article listing line


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text).replace("\xa0", " ").replace("​", "")
    return re.sub(r"\s+", " ", text).strip()  # also joins hard-wrapped lines inside one paragraph


def _main_container(soup: BeautifulSoup):
    for sel in ("article", "[itemprop=articleBody]", "main", "[role=main]"):
        found = soup.select(sel)
        if found:
            return max(found, key=lambda e: len(e.get_text(" ", strip=True)))
    # fallback: the block that holds the most paragraph text
    best, best_len = soup.body or soup, 0
    for el in soup.find_all(["div", "section"]):
        n = sum(len(p.get_text(" ", strip=True)) for p in el.find_all("p", recursive=False))
        if n > best_len:
            best, best_len = el, n
    return best


def extract_html(html: str) -> tuple[str, list[str]]:
    """Return (title, paragraphs) of the main article; menus, footers and scripts are stripped."""
    soup = BeautifulSoup(html, "html.parser")
    og = soup.find("meta", property="og:title")
    h1 = soup.find("h1")
    title = clean_text((og and og.get("content")) or (h1 and h1.get_text(" ")) or (soup.title and soup.title.get_text(" ")) or "")
    for t in soup(DROP_TAGS):
        t.decompose()
    targets = []
    for el in soup.find_all(True):
        ident = " ".join(el.get("class") or []) + " " + (el.get("id") or "")
        if ident.strip() and BOILER_RE.search(ident) and el.name not in ("html", "body", "article", "main"):
            targets.append(el)
    for el in targets:
        try:
            el.decompose()
        except Exception:  # noqa: BLE001 - already removed together with a parent block
            pass
    root = _main_container(soup)
    paras, seen = [], set()
    for el in root.find_all(["p", "h2", "h3", "h4", "li"]):
        txt = clean_text(el.get_text(" ", strip=True))
        if el.name in ("h2", "h3", "h4"):
            if len(txt) >= 5:
                paras.append(txt)  # headings are kept (short) so chunks carry their section title
        elif len(txt) >= MIN_PARAGRAPH and txt not in seen and not LISTING_RE.match(txt):
            paras.append(txt)
            seen.add(txt)
    return title, paras


def extract_pdf(data: bytes, max_pages: int = 400, first_page: int = 1) -> tuple[str, list[str]]:
    """Return (title, paragraphs) from PDF bytes (pages first_page .. first_page+max_pages-1); paragraphs split on blank lines, hyphenation repaired."""
    reader = PdfReader(io.BytesIO(data))
    meta_title = clean_text((reader.metadata.title if reader.metadata and reader.metadata.title else "") or "")
    paras: list[str] = []
    for page in reader.pages[first_page - 1:first_page - 1 + max_pages]:
        try:
            raw = page.extract_text() or ""
        except Exception:  # noqa: BLE001 - one broken page must not drop the whole document
            continue
        raw = re.sub(r"-\n(?=[a-zà-ỹ])", "", raw)
        for block in re.split(r"\n\s*\n", raw):
            txt = clean_text(re.sub(r"\s*\n\s*", " ", block))
            if len(txt) >= MIN_PARAGRAPH and sum(c.isalpha() for c in txt) > 0.5 * len(txt):
                paras.append(txt)  # drops tables of digits, page numbers, dot leaders
    return meta_title, paras
