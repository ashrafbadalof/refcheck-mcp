"""arXiv API client (Atom XML). Knows nothing about MCP.

Docs: https://info.arxiv.org/help/api/user-manual.html
arXiv asks clients to wait about 3 seconds between requests; `min_interval` does that.
"""

from __future__ import annotations

import asyncio
import re
import time
import xml.etree.ElementTree as ET

import httpx

from refcheck_mcp import __version__
from refcheck_mcp.models import ARXIV_DOI_PREFIX, Author, Paper
from refcheck_mcp.sources.errors import SourceError

API_URL = "https://export.arxiv.org/api/query"
NS = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}

# Words dropped from search queries: too common to help, and AND/OR/NOT are operators.
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "by", "for", "from", "in", "is", "it", "of",
    "on", "or", "not", "the", "to", "with", "via", "we", "our", "its", "into", "andnot",
}
_MAX_QUERY_WORDS = 10
_ID_IN_URL = re.compile(r"arxiv\.org/abs/(.+?)(v\d+)?$")


class ArxivClient:
    def __init__(self, http: httpx.AsyncClient, min_interval: float = 3.0) -> None:
        self._http = http
        self._min_interval = min_interval
        self._lock = asyncio.Lock()
        self._last_request = 0.0

    async def get_by_id(self, arxiv_id: str) -> Paper | None:
        """Fetch one paper by arXiv id (e.g. '1706.03762'). None if it does not exist."""
        resp = await self._request({"id_list": arxiv_id, "max_results": "1"})
        if resp.status_code == 400:  # malformed id: arXiv answers 400 with an "Error" entry
            return None
        papers = parse_feed(self._check(resp))
        return papers[0] if papers else None

    async def search(
        self, title: str, authors: list[str] | None = None, max_results: int = 5
    ) -> list[Paper]:
        """Title search. All meaningful title words must appear (AND)."""
        words = title_query_words(title)
        if not words:
            return []
        query = " AND ".join(f"ti:{w}" for w in words)
        resp = await self._request({"search_query": query, "max_results": str(max_results)})
        return parse_feed(self._check(resp))

    async def _request(self, params: dict[str, str]) -> httpx.Response:
        async with self._lock:
            wait = self._last_request + self._min_interval - time.monotonic()
            if wait > 0:
                await asyncio.sleep(wait)
            try:
                return await self._http.get(
                    API_URL, params=params, headers={"User-Agent": f"refcheck-mcp/{__version__}"}
                )
            except httpx.HTTPError as exc:
                raise SourceError(f"arXiv request failed: {type(exc).__name__}: {exc}") from exc
            finally:
                self._last_request = time.monotonic()

    @staticmethod
    def _check(resp: httpx.Response) -> str:
        if resp.status_code >= 400:
            raise SourceError(f"arXiv returned HTTP {resp.status_code}")
        return resp.text


def title_query_words(title: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", title.lower())
    meaningful = [w for w in words if w not in _STOPWORDS and len(w) > 1]
    return meaningful[:_MAX_QUERY_WORDS]


def parse_feed(xml_text: str) -> list[Paper]:
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        raise SourceError("arXiv returned invalid XML") from exc
    papers = []
    for entry in root.findall("a:entry", NS):
        paper = _parse_entry(entry)
        if paper is not None:
            papers.append(paper)
    return papers


def _parse_entry(entry: ET.Element) -> Paper | None:
    entry_id = (entry.findtext("a:id", "", NS) or "").strip()
    match = _ID_IN_URL.search(entry_id)
    title = " ".join((entry.findtext("a:title", "", NS) or "").split())
    if not match or not title:
        return None
    arxiv_id = match.group(1)
    published = (entry.findtext("a:published", "", NS) or "").strip()
    authors = tuple(
        Author(name=" ".join(n.split()))
        for n in (a.findtext("a:name", "", NS) for a in entry.findall("a:author", NS))
        if n and n.strip()
    )
    journal_ref = " ".join((entry.findtext("arxiv:journal_ref", "", NS) or "").split())
    journal_doi = (entry.findtext("arxiv:doi", "", NS) or "").strip().lower() or None
    return Paper(
        title=title,
        authors=authors,
        year=int(published[:4]) if published[:4].isdigit() else None,
        doi=ARXIV_DOI_PREFIX + arxiv_id.lower(),
        venue=journal_ref or "arXiv",
        url=f"https://arxiv.org/abs/{arxiv_id}",
        source="arxiv",
        arxiv_id=arxiv_id,
        extra={"journal_doi": journal_doi},
    )
