"""Canned API responses shared by several test files (shapes copied from real responses)."""

from __future__ import annotations


def crossref_work(
    doi: str,
    title: str,
    authors: list[tuple[str, str]],
    year: int,
    venue: str = "Some Journal",
) -> dict:
    return {
        "DOI": doi,
        "title": [title],
        "author": [{"given": g, "family": f, "sequence": "additional"} for g, f in authors],
        "issued": {"date-parts": [[year, 5, 27]]},
        "container-title": [venue],
        "type": "journal-article",
        "URL": f"https://doi.org/{doi}",
    }


DEEP_LEARNING = crossref_work(
    "10.1038/nature14539",
    "Deep learning",
    [("Yann", "LeCun"), ("Yoshua", "Bengio"), ("Geoffrey", "Hinton")],
    2015,
    "Nature",
)


def arxiv_entry(
    arxiv_id: str, title: str, authors: list[str], published: str, doi: str = ""
) -> str:
    names = "".join(f"<author><name>{n}</name></author>" for n in authors)
    doi_el = f"<arxiv:doi>{doi}</arxiv:doi>" if doi else ""
    return f"""
  <entry>
    <id>http://arxiv.org/abs/{arxiv_id}v7</id>
    <title>{title}</title>
    <published>{published}</published>
    {names}{doi_el}
  </entry>"""


def arxiv_feed(*entries: str) -> str:
    return f"""<?xml version='1.0' encoding='UTF-8'?>
<feed xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/"
      xmlns:arxiv="http://arxiv.org/schemas/atom" xmlns="http://www.w3.org/2005/Atom">
  <opensearch:totalResults>{len(entries)}</opensearch:totalResults>
  {"".join(entries)}
</feed>"""


ATTENTION = arxiv_entry(
    "1706.03762",
    "Attention Is All\n      You Need",
    ["Ashish Vaswani", "Noam Shazeer", "Niki Parmar"],
    "2017-06-12T17:57:34Z",
)
