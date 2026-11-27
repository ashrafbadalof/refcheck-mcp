"""Crossref REST API client. Knows nothing about MCP.

Docs: https://api.crossref.org/swagger-ui/index.html
"""

from __future__ import annotations

import html
from typing import Any
from urllib.parse import quote

import httpx

from refcheck_mcp import __version__
from refcheck_mcp.models import Author, Paper
from refcheck_mcp.sources.errors import SourceError

BASE_URL = "https://api.crossref.org"
SEARCH_FIELDS = "DOI,title,author,issued,container-title,type,URL,score"


def user_agent(mailto: str | None) -> str:
    ua = f"refcheck-mcp/{__version__}"
    return ua + (f" (mailto:{mailto})" if mailto else "")


class CrossrefClient:
    def __init__(self, http: httpx.AsyncClient, mailto: str | None = None) -> None:
        self._http = http
        self._mailto = mailto

    async def get_by_doi(self, doi: str) -> Paper | None:
        """Fetch the record for a (normalised) DOI. None if Crossref does not know it."""
        data = await self._get(f"/works/{quote(doi, safe='/')}", {})
        if data is None:
            return None
        return parse_work(data["message"])

    async def search(
        self, title: str, authors: list[str] | None = None, rows: int = 5
    ) -> list[Paper]:
        """Bibliographic search. The year is left out on purpose: a wrong cited
        year should not push the real paper down the list."""
        query = " ".join([title, *(authors or [])])
        params = {"query.bibliographic": query, "rows": str(rows), "select": SEARCH_FIELDS}
        data = await self._get("/works", params)
        items = data["message"]["items"] if data else []
        return [p for p in (parse_work(it) for it in items) if p is not None]

    async def _get(self, path: str, params: dict[str, str]) -> dict[str, Any] | None:
        if self._mailto:
            params = {**params, "mailto": self._mailto}
        try:
            resp = await self._http.get(
                BASE_URL + path, params=params, headers={"User-Agent": user_agent(self._mailto)}
            )
        except httpx.HTTPError as exc:
            raise SourceError(f"Crossref request failed: {type(exc).__name__}: {exc}") from exc
        if resp.status_code == 404:
            return None
        if resp.status_code == 429:
            raise SourceError("Crossref rate limit hit (HTTP 429); try again shortly")
        if resp.status_code >= 400:
            raise SourceError(f"Crossref returned HTTP {resp.status_code}")
        try:
            return resp.json()
        except ValueError as exc:
            raise SourceError("Crossref returned invalid JSON") from exc


def parse_work(item: dict[str, Any]) -> Paper | None:
    """Convert one Crossref 'work' JSON object into a Paper (None if it has no title)."""
    titles = item.get("title") or []
    if not titles or not titles[0].strip():
        return None
    authors = []
    for a in item.get("author") or []:
        family = (a.get("family") or "").strip() or None
        given = (a.get("given") or "").strip()
        name = " ".join(x for x in (given, family) if x) or (a.get("name") or "").strip()
        if name:
            authors.append(Author(name=name, family=family))
    venue = item.get("container-title") or []
    doi = (item.get("DOI") or "").lower() or None
    return Paper(
        title=" ".join(html.unescape(titles[0]).split()),
        authors=tuple(authors),
        year=_year(item),
        doi=doi,
        venue=html.unescape(venue[0]) if venue else None,
        url=item.get("URL") or (f"https://doi.org/{doi}" if doi else None),
        source="crossref",
        extra={"type": item.get("type"), "crossref_score": item.get("score")},
    )


def _year(item: dict[str, Any]) -> int | None:
    for key in ("issued", "published", "published-print", "published-online", "created"):
        parts = (item.get(key) or {}).get("date-parts") or []
        if parts and parts[0] and parts[0][0]:
            return int(parts[0][0])
    return None
