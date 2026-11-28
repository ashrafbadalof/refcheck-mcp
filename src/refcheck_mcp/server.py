from __future__ import annotations

from typing import Annotated, Any

import httpx
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field

from refcheck_mcp import __version__
from refcheck_mcp.config import Settings
from refcheck_mcp.sources.arxiv import ArxivClient
from refcheck_mcp.sources.crossref import CrossrefClient
from refcheck_mcp.sources.errors import SourceError
from refcheck_mcp.verifier import Verifier

INSTRUCTIONS = """\
Checks whether academic references (journal articles, conference papers, preprints) are real
and correctly cited, using Crossref and arXiv. Use verify_reference once per reference; it
returns one of: verified, details_wrong (says which fields differ), not_found (likely
fabricated), ambiguous (a human should look). Books, websites and court cases are out of scope.
"""

READ_ONLY = ToolAnnotations(read_only_hint=True, open_world_hint=True)

Title = Annotated[str, Field(description="Paper title exactly as cited.")]
Authors = Annotated[
    list[str] | None,
    Field(
        description='Author names as cited, e.g. ["J. Smith", "Ana García"]. Include "et al." '
        "if the citation uses it. Omit if the citation names no authors."
    ),
]
Year = Annotated[int | None, Field(description="Publication year as cited, if any.")]
Doi = Annotated[str | None, Field(description="DOI as cited (bare or as a doi.org URL), if any.")]


def build_verifier(settings: Settings, http: httpx.AsyncClient) -> Verifier:
    return Verifier(CrossrefClient(http, mailto=settings.crossref_mailto), ArxivClient(http))


def create_server(verifier: Verifier) -> MCPServer:
    mcp = MCPServer("refcheck", version=__version__, instructions=INSTRUCTIONS)

    @mcp.tool(annotations=READ_ONLY)
    async def lookup_doi(
        doi: Annotated[
            str, Field(description="A DOI, e.g. 10.1038/nature14539 or https://doi.org/...")
        ],
    ) -> dict[str, Any]:
        """Check whether a DOI exists and return the real record it points to.

        arXiv DOIs (10.48550/arXiv.*) are looked up on arXiv, all others on Crossref.
        """
        try:
            paper = await verifier.lookup_doi(doi)
        except (ValueError, SourceError) as exc:
            raise ToolError(str(exc)) from exc
        return {
            "found": paper is not None,
            "doi": doi,
            "record": paper.to_dict() if paper else None,
        }

    @mcp.tool(annotations=READ_ONLY)
    async def search_paper(
        title: Title,
        authors: Authors = None,
        year: Year = None,
        limit: Annotated[int, Field(ge=1, le=10, description="How many candidates to return.")] = 5,
    ) -> dict[str, Any]:
        """Find the real papers closest to a title (and optional authors/year), best first.

        Each candidate has title_score (0-100), which cited authors matched, and year_diff.
        Use this to explore; use verify_reference to get a verdict.
        """
        try:
            candidates, failed = await verifier.search(title, authors, year, limit)
        except SourceError as exc:
            raise ToolError(str(exc)) from exc
        return {"candidates": [c.to_dict() for c in candidates], "sources_failed": failed}

    @mcp.tool(annotations=READ_ONLY)
    async def verify_reference(
        title: Title, authors: Authors = None, year: Year = None, doi: Doi = None
    ) -> dict[str, Any]:
        """Verify one reference: does it exist, and do its details match the real record?

        Returns verdict (verified | details_wrong | not_found | ambiguous), a one-line summary,
        mismatches (field, cited, actual, message), minor notes (e.g. year off by one,
        usually preprint vs published), the matched record and the closest candidates.
        """
        try:
            result = await verifier.verify(title, authors, year, doi)
        except (ValueError, SourceError) as exc:
            raise ToolError(str(exc)) from exc
        return result.to_dict()

    @mcp.prompt()
    def check_references(text: str) -> str:
        """Check every reference in a text and report a table of verdicts."""
        return CHECK_REFERENCES_PROMPT.format(text=text)

    return mcp


CHECK_REFERENCES_PROMPT = """\
Check every reference (citation) in the text below for whether it is real and correctly cited.

Steps:
1. Find every reference in the text: the reference list and any full citations in the body.
   For each, extract: title, authors (as written; keep "et al."), year, and DOI if present.
   Do not fix or complete anything; pass what the text says.
2. Call the verify_reference tool once per reference, one at a time.
3. Base your report only on the tool results. Do not judge from your own memory.
   If a tool call fails, mark that reference "could not check" and give the error.

Report:
- A markdown table: # | Reference (short: first author, year, short title) | Verdict | Details.
  For details_wrong, give each mismatch message (e.g. "year: cited 2019, actual 2021") and the
  correct record. For not_found, say it may be fabricated. For ambiguous, list the candidates.
  Mention notes such as a year off by one, but do not count them as errors.
- Then one line of totals per verdict.
- Out of scope: books, websites, court cases, non-English sources. If you meet one, say so
  in its row instead of calling it fabricated.

Text:
<<<
{text}
>>>
"""
