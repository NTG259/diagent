"""Polite HTTP fetcher for the knowledge crawler.

Rules: HTTPS only, robots.txt respected (custom User-Agent), 1-2 s delay between requests to the
same host, timeouts, response size cap, and redirects followed only inside the same host.
A `httpx.Client` can be injected so tests run against a mock transport (no network).
"""
from __future__ import annotations

import random
import time
import urllib.robotparser
from urllib.parse import urljoin, urlparse

import httpx

USER_AGENT = "DiaAgent-edu-crawler/1.0 (educational project; diabetes knowledge base)"
MAX_BYTES = {"html": 3_000_000, "pdf": 30_000_000}
MAX_REDIRECTS = 4
TIMEOUT = httpx.Timeout(20.0, connect=10.0)


class FetchError(Exception):
    """Any reason a source cannot be fetched (the caller keeps the previously stored data)."""


def _host(url: str) -> str:
    h = (urlparse(url).hostname or "").lower()
    return h[4:] if h.startswith("www.") else h  # www.x.com and x.com count as the same host


class PoliteFetcher:
    def __init__(self, client: httpx.Client | None = None, delay: tuple[float, float] = (1.0, 2.0)):
        self.client = client or httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=TIMEOUT, follow_redirects=False)
        self.delay = delay
        self._last: dict[str, float] = {}
        self._robots: dict[str, urllib.robotparser.RobotFileParser | None] = {}

    def _wait(self, host: str) -> None:
        gap = random.uniform(*self.delay) - (time.monotonic() - self._last.get(host, 0.0))
        if gap > 0:
            time.sleep(gap)
        self._last[host] = time.monotonic()

    def _robots_for(self, url: str):
        """RobotFileParser for the host; 4xx = no rules (allow), network/5xx error = treated as disallow."""
        origin = f"https://{urlparse(url).netloc}"
        if origin not in self._robots:
            rp = urllib.robotparser.RobotFileParser()
            self._wait(_host(url))
            try:
                r = self.client.get(origin + "/robots.txt", headers={"User-Agent": USER_AGENT})
                if r.status_code >= 500:
                    rp = None
                elif r.status_code >= 400:
                    rp.parse([])
                else:
                    rp.parse(r.text.splitlines())
            except httpx.HTTPError:
                rp = None
            self._robots[origin] = rp
        return self._robots[origin]

    def allowed(self, url: str) -> bool:
        rp = self._robots_for(url)
        return rp is not None and rp.can_fetch(USER_AGENT, url)

    def fetch(self, url: str, kind: str = "html") -> tuple[bytes, str]:
        """Return (body, final_url). Raises FetchError on policy violations or HTTP problems."""
        if urlparse(url).scheme != "https":
            raise FetchError("only HTTPS URLs are allowed")
        if not self.allowed(url):
            raise FetchError("blocked by robots.txt (or robots.txt unreachable)")
        start_host, current = _host(url), url
        for _ in range(MAX_REDIRECTS + 1):
            self._wait(start_host)
            try:
                with self.client.stream("GET", current, headers={"User-Agent": USER_AGENT}) as r:
                    if r.status_code in (301, 302, 303, 307, 308):
                        nxt = urljoin(current, r.headers.get("location", ""))
                        if urlparse(nxt).scheme != "https" or _host(nxt) != start_host:
                            raise FetchError(f"redirect leaves host or downgrades to http: {nxt}")
                        if not self.allowed(nxt):
                            raise FetchError("redirect target blocked by robots.txt")
                        current = nxt
                        continue
                    if r.status_code != 200:
                        raise FetchError(f"HTTP {r.status_code}")
                    ctype = r.headers.get("content-type", "").lower()
                    if kind == "html" and "html" not in ctype:
                        raise FetchError(f"unexpected content-type {ctype!r}")
                    if kind == "pdf" and "pdf" not in ctype and "octet-stream" not in ctype:
                        raise FetchError(f"unexpected content-type {ctype!r}")
                    body, cap = bytearray(), MAX_BYTES[kind]
                    for part in r.iter_bytes():
                        body += part
                        if len(body) > cap:
                            raise FetchError(f"response larger than {cap} bytes")
                    return bytes(body), current
            except httpx.HTTPError as exc:
                raise FetchError(f"network error: {exc.__class__.__name__}") from exc
        raise FetchError("too many redirects")
