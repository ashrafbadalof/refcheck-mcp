from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Literal

from rapidfuzz import fuzz

from refcheck_mcp.models import Author, Paper

TITLE_SAME = 95.0  # title score >= this: same title (tiny differences only)
TITLE_PLAUSIBLE = 80.0  # below this, a candidate is not considered the cited paper
AUTHOR_NAME_SIMILARITY = 90.0  # family names this similar count as equal (typos, transliteration)
AMBIGUITY_MARGIN = 3.0  # two different works within this rank distance -> ambiguous
MAX_AUTHORS_SHOWN = 6

Verdict = Literal["verified", "details_wrong", "not_found", "ambiguous"]

_ET_AL = {"et al", "et al.", "others", "and others", "et. al.", "etal"}
_NAME_SUFFIXES = {"jr", "sr", "ii", "iii", "iv"}
_INITIALS = re.compile(r"^(?:[A-Z]\.?){1,3}$")  # "J", "J.", "JA", "J.A."
_TRAILING_ET_AL = re.compile(r"[\s,]+(et\.?\s*al\.?|and others)\s*$", re.IGNORECASE)


@dataclass(frozen=True)
class CitedRef:
    """A reference as the user's text cites it (extracted by the client model)."""

    title: str
    authors: tuple[str, ...] = ()
    year: int | None = None
    doi: str | None = None


@dataclass(frozen=True)
class Candidate:
    paper: Paper
    title_score: float
    authors_matched: tuple[str, ...]
    authors_missing: tuple[str, ...]
    year_diff: int | None
    rank: float

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.paper.to_dict(),
            "title_score": self.title_score,
            "authors_matched": list(self.authors_matched),
            "authors_missing": list(self.authors_missing),
            "year_diff": self.year_diff,
        }


@dataclass(frozen=True)
class Mismatch:
    field: str
    cited: Any
    actual: Any
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "field": self.field,
            "cited": self.cited,
            "actual": self.actual,
            "message": self.message,
        }


@dataclass
class Assessment:
    verdict: Verdict
    summary: str
    matched: Candidate | None = None
    mismatches: list[Mismatch] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    candidates: list[Candidate] = field(default_factory=list)

    def to_dict(self, max_candidates: int = 3) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "summary": self.summary,
            "mismatches": [m.to_dict() for m in self.mismatches],
            "notes": self.notes,
            "matched": self.matched.to_dict() if self.matched else None,
            "candidates": [c.to_dict() for c in self.candidates[:max_candidates]],
        }


# ---------- normalising and comparing single fields ----------


def normalize_text(text: str) -> str:
    """Lowercase, strip HTML tags, accents, punctuation; collapse whitespace."""
    text = re.sub(r"<[^>]+>", " ", text)
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def title_similarity(a: str, b: str) -> float:
    """0-100 similarity of two titles after normalising."""
    return round(fuzz.ratio(normalize_text(a), normalize_text(b)), 1)


def family_key(name: str) -> str:
    """Reduce a person's name to a comparable family-name key.

    'J. Smith', 'John Smith', 'Smith, J.', 'Smith J' and 'Smith Jr.' -> 'smith'.
    Multi-word family names use their last word ('van der Berg' -> 'berg'),
    the same rule on both sides, so they still compare equal.
    A trailing "et al." is ignored: 'Vaswani et al.' -> 'vaswani'.
    """
    name = _TRAILING_ET_AL.sub("", name)
    if "," in name:
        name = name.split(",")[0]
    raw = [t for t in name.split() if normalize_text(t) not in _NAME_SUFFIXES]
    if len(raw) >= 2 and _INITIALS.match(raw[-1]) and not _INITIALS.match(raw[0]):
        raw = raw[:-1]  # "Smith J" / "Smith JA": family name comes first
    tokens = normalize_text(" ".join(raw)).split()
    return tokens[-1] if tokens else ""


def _author_key(author: Author) -> str:
    return family_key(author.family or author.name)


def _is_et_al(name: str) -> bool:
    return name.strip().lower() in _ET_AL


def compare_authors(
    cited: tuple[str, ...], found: tuple[Author, ...]
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return (matched, missing) cited authors. Only the cited names are checked:
    citations often list just the first few authors."""
    found_keys = [_author_key(a) for a in found]
    matched, missing = [], []
    for name in cited:
        if _is_et_al(name):
            continue
        key = family_key(name)
        if not key:
            continue
        hit = any(fuzz.ratio(key, fk) >= AUTHOR_NAME_SIMILARITY for fk in found_keys if fk)
        (matched if hit else missing).append(name)
    return tuple(matched), tuple(missing)


def score_candidate(ref: CitedRef, paper: Paper) -> Candidate:
    t = title_similarity(ref.title, paper.title)
    matched, missing = compare_authors(ref.authors, paper.authors)
    checked = len(matched) + len(missing)
    author_bonus = 10.0 * len(matched) / checked if checked else 0.0
    year_diff = abs(ref.year - paper.year) if ref.year and paper.year else None
    year_bonus = {0: 5.0, 1: 2.0}.get(year_diff, 0.0) if year_diff is not None else 0.0
    return Candidate(paper, t, matched, missing, year_diff, round(t + author_bonus + year_bonus, 1))


def same_work(a: Paper, b: Paper) -> bool:
    """Two records of one work, e.g. the arXiv preprint and the published version."""
    dois_a = {a.doi, a.extra.get("journal_doi")} - {None}
    dois_b = {b.doi, b.extra.get("journal_doi")} - {None}
    if dois_a & dois_b:
        return True
    if title_similarity(a.title, b.title) < TITLE_SAME:
        return False
    if not a.authors or not b.authors:
        return True
    return _author_key(a.authors[0]) == _author_key(b.authors[0])


# ---------- the decision ----------


def compare_fields(ref: CitedRef, cand: Candidate) -> tuple[list[Mismatch], list[str]]:
    mismatches: list[Mismatch] = []
    notes: list[str] = []
    paper = cand.paper

    if cand.title_score < TITLE_SAME:
        mismatches.append(
            Mismatch(
                "title",
                ref.title,
                paper.title,
                f"title: cited '{ref.title}', actual '{paper.title}' "
                f"(similarity {cand.title_score:.0f}/100)",
            )
        )
    if cand.authors_missing:
        actual = [a.name for a in paper.authors]
        shown = ", ".join(actual[:MAX_AUTHORS_SHOWN]) + (
            " et al." if len(actual) > MAX_AUTHORS_SHOWN else ""
        )
        missing = ", ".join(cand.authors_missing)
        mismatches.append(
            Mismatch(
                "authors",
                list(cand.authors_missing),
                actual,
                f"authors: {missing} not among the actual authors ({shown or 'none listed'})",
            )
        )
    if cand.year_diff == 1:
        notes.append(
            f"year: cited {ref.year}, actual {paper.year} (off by one; often preprint vs published)"
        )
    elif cand.year_diff:
        mismatches.append(
            Mismatch("year", ref.year, paper.year, f"year: cited {ref.year}, actual {paper.year}")
        )
    return mismatches, notes


def decide(
    ref: CitedRef,
    candidates: list[Paper],
    *,
    doi_record: Paper | None = None,
    doi_checked: bool = False,
) -> Assessment:
    """Decide the verdict for one cited reference.

    candidates:  papers found by searching (any source, any order).
    doi_record:  the record the cited DOI resolves to, if it resolved.
    doi_checked: True if the cited DOI was looked up (so doi_record=None means it does not exist).
    """
    pool = list(candidates) + ([doi_record] if doi_record else [])
    scored = sorted((score_candidate(ref, p) for p in pool), key=lambda c: -c.rank)
    scored = dedupe(scored)

    doi_cand = score_candidate(ref, doi_record) if doi_record else None

    # 1. The cited DOI resolves to a paper with a matching title: the DOI pins it down.
    if doi_cand and doi_cand.title_score >= TITLE_PLAUSIBLE:
        return _verdict_for(ref, doi_cand, scored, [])

    # Otherwise the DOI itself is a problem (if one was cited).
    doi_problem = _doi_problem(ref, doi_record, doi_checked)
    plausible = [c for c in scored if c.title_score >= TITLE_PLAUSIBLE]

    # 2. Nothing close enough anywhere.
    if not plausible:
        msg = "No plausible match in any source; the reference may be fabricated."
        notes = [doi_problem] if doi_problem else []
        return Assessment("not_found", msg, notes=notes, candidates=scored)

    # 3. Two different works fit about equally well.
    best = plausible[0]
    rivals = [c for c in plausible[1:] if not same_work(c.paper, best.paper)]
    if rivals and best.rank - rivals[0].rank <= AMBIGUITY_MARGIN:
        msg = (
            f"Several different papers match about equally well "
            f"('{best.paper.title}' and '{rivals[0].paper.title}'); a human should check."
        )
        notes = [doi_problem] if doi_problem else []
        return Assessment("ambiguous", msg, candidates=[best, *rivals], notes=notes)

    # 4. One clear match: compare its fields.
    extra = []
    if doi_problem:
        actual = best.paper.doi
        extra.append(
            Mismatch("doi", ref.doi, actual, f"{doi_problem}; the matching paper's DOI is {actual}")
        )
    return _verdict_for(ref, best, scored, extra)


def _verdict_for(
    ref: CitedRef, cand: Candidate, scored: list[Candidate], extra: list[Mismatch]
) -> Assessment:
    mismatches, notes = compare_fields(ref, cand)
    mismatches = extra + mismatches
    p = cand.paper
    where = f"'{p.title}' ({p.year}, {p.source})"
    if mismatches:
        fields = ", ".join(m.field for m in mismatches)
        return Assessment(
            "details_wrong",
            f"Paper exists, but these details are wrong: {fields}. Real record: {where}.",
            cand,
            mismatches,
            notes,
            scored,
        )
    return Assessment("verified", f"Found and details match: {where}.", cand, [], notes, scored)


def _doi_problem(ref: CitedRef, doi_record: Paper | None, doi_checked: bool) -> str | None:
    if not ref.doi or not doi_checked:
        return None
    if doi_record is None:
        return f"doi: cited DOI {ref.doi} does not exist"
    return f"doi: cited DOI {ref.doi} belongs to a different paper ('{doi_record.title}')"


def dedupe(scored: list[Candidate]) -> list[Candidate]:
    """Drop exact duplicate records (same source and DOI), keeping the best-ranked one."""
    seen: set[tuple[str, str | None, str]] = set()
    out = []
    for c in scored:
        key = (c.paper.source, c.paper.doi, normalize_text(c.paper.title))
        if key not in seen:
            seen.add(key)
            out.append(c)
    return out
