from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from refcheck_mcp.matching import (
    TITLE_PLAUSIBLE,
    Assessment,
    Candidate,
    CitedRef,
    decide,
    dedupe,
    score_candidate,
    title_similarity,
)
from refcheck_mcp.models import Paper, arxiv_id_from_doi, normalize_doi
from refcheck_mcp.sources.arxiv import ArxivClient
from refcheck_mcp.sources.crossref import CrossrefClient
from refcheck_mcp.sources.errors import SourceError


@dataclass
class VerifyResult:
    assessment: Assessment
    sources_checked: list[str] = field(default_factory=list)
    sources_failed: list[str] = field(default_factory=list)

    @property
    def verdict(self) -> str:
        return self.assessment.verdict

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.assessment.to_dict(),
            "sources_checked": self.sources_checked,
            "sources_failed": self.sources_failed,
        }


class Verifier:
    def __init__(self, crossref: CrossrefClient, arxiv: ArxivClient) -> None:
        self.crossref = crossref
        self.arxiv = arxiv

    async def lookup_doi(self, doi: str) -> Paper | None:
        """Resolve a DOI. arXiv DOIs go to arXiv (they are not in Crossref).
        Raises ValueError for text that is not a DOI, SourceError if the source is down."""
        doi = normalize_doi(doi)
        arxiv_id = arxiv_id_from_doi(doi)
        if arxiv_id:
            return await self.arxiv.get_by_id(arxiv_id)
        return await self.crossref.get_by_doi(doi)

    async def search(
        self, title: str, authors: list[str] | None = None, year: int | None = None, limit: int = 5
    ) -> tuple[list[Candidate], list[str]]:
        """Search all sources; return candidates best-first and the list of failed sources."""
        ref = CitedRef(title.strip(), tuple(authors or ()), year)
        papers, failed = [], []
        for name, call in (
            ("crossref", self.crossref.search(ref.title, list(ref.authors))),
            ("arxiv", self.arxiv.search(ref.title, list(ref.authors))),
        ):
            try:
                papers += await call
            except SourceError as exc:
                failed.append(f"{name}: {exc}")
        if len(failed) == 2:
            raise SourceError("All sources failed: " + " | ".join(failed))
        scored = sorted((score_candidate(ref, p) for p in papers), key=lambda c: -c.rank)
        return dedupe(scored)[:limit], failed

    async def verify(
        self,
        title: str,
        authors: list[str] | None = None,
        year: int | None = None,
        doi: str | None = None,
    ) -> VerifyResult:
        ref = CitedRef(
            title=title.strip(),
            authors=tuple(a.strip() for a in authors or () if a.strip()),
            year=year,
            doi=normalize_doi(doi) if doi and doi.strip() else None,
        )
        if not ref.title:
            raise ValueError("title must not be empty")

        checked: list[str] = []
        failed: list[str] = []
        doi_record: Paper | None = None
        doi_checked = False

        # 1. A cited DOI that resolves to a paper with a matching title settles it.
        if ref.doi:
            source = "arxiv" if arxiv_id_from_doi(ref.doi) else "crossref"
            try:
                doi_record = await self.lookup_doi(ref.doi)
                doi_checked = True
                checked.append(f"{source} (doi)")
            except SourceError as exc:
                failed.append(f"{source} (doi): {exc}")
            if doi_record and title_similarity(ref.title, doi_record.title) >= TITLE_PLAUSIBLE:
                return VerifyResult(
                    decide(ref, [], doi_record=doi_record, doi_checked=True), checked, failed
                )

        # 2. Search Crossref; stop early if that already verifies the reference.
        candidates: list[Paper] = []
        candidates += await self._try(
            self.crossref.search(ref.title, list(ref.authors)), "crossref", checked, failed
        )
        result = decide(ref, candidates, doi_record=doi_record, doi_checked=doi_checked)
        if result.verdict == "verified":
            return VerifyResult(result, checked, failed)

        # 3. Also search arXiv (many ML papers exist only there).
        candidates += await self._try(
            self.arxiv.search(ref.title, list(ref.authors)), "arxiv", checked, failed
        )
        result = decide(ref, candidates, doi_record=doi_record, doi_checked=doi_checked)

        # 4. Never call something fabricated when we could not check everywhere.
        if result.verdict == "not_found" and failed:
            raise SourceError(
                "Could not complete the check because a source failed, so 'not found' "
                "would be unreliable: " + " | ".join(failed)
            )
        return VerifyResult(result, checked, failed)

    @staticmethod
    async def _try(call, name: str, checked: list[str], failed: list[str]) -> list[Paper]:
        try:
            papers = await call
        except SourceError as exc:
            failed.append(f"{name}: {exc}")
            return []
        checked.append(name)
        return papers
