"""Shared data types and identifier helpers.

Every source (Crossref, arXiv, ...) converts its own response format into `Paper`,
so the matching code only has to understand one shape.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

ARXIV_DOI_PREFIX = "10.48550/arxiv."

_DOI_PREFIXES = re.compile(r"^(https?://(dx\.)?doi\.org/|doi:\s*)", re.IGNORECASE)
_DOI_SHAPE = re.compile(r"^10\.\d{4,9}/\S+$")


@dataclass(frozen=True)
class Author:
    name: str  # as displayed, e.g. "Yann LeCun"
    family: str | None = None


@dataclass(frozen=True)
class Paper:
    title: str
    authors: tuple[Author, ...] = ()
    year: int | None = None
    doi: str | None = None
    venue: str | None = None
    url: str | None = None
    source: str = ""  # "crossref" or "arxiv"
    arxiv_id: str | None = None
    extra: dict[str, Any] = field(default_factory=dict, compare=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "authors": [a.name for a in self.authors],
            "year": self.year,
            "doi": self.doi,
            "venue": self.venue,
            "url": self.url,
            "source": self.source,
            "arxiv_id": self.arxiv_id,
        }


def normalize_doi(raw: str) -> str:
    """Return a DOI in canonical form (no URL prefix, lowercase).

    DOIs are case-insensitive, so lowercase is safe for comparing.
    Raises ValueError if the text does not look like a DOI.
    """
    doi = _DOI_PREFIXES.sub("", raw.strip()).strip().rstrip(".").lower()
    if not _DOI_SHAPE.match(doi):
        raise ValueError(f"Not a valid DOI: {raw!r} (a DOI looks like 10.1234/abc)")
    return doi


def arxiv_id_from_doi(doi: str) -> str | None:
    """arXiv DOIs (10.48550/arXiv.XXXX) are registered with DataCite, not Crossref.

    Return the arXiv id for such a DOI so the caller can ask arXiv instead.
    `doi` must already be normalised.
    """
    if doi.startswith(ARXIV_DOI_PREFIX):
        return doi[len(ARXIV_DOI_PREFIX) :] or None
    return None
