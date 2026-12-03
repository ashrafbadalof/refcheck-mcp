import httpx
import pytest

from refcheck_mcp.sources.crossref import CrossrefClient, parse_work
from refcheck_mcp.sources.errors import SourceError
from tests.fakes import DEEP_LEARNING


def make_client(handler, mailto=None):
    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return CrossrefClient(http, mailto=mailto)


@pytest.mark.anyio
async def test_get_by_doi_parses_record():
    seen = []

    def handler(request: httpx.Request):
        seen.append(request)
        return httpx.Response(200, json={"status": "ok", "message": DEEP_LEARNING})

    paper = await make_client(handler).get_by_doi("10.1038/nature14539")

    assert seen[0].url.path == "/works/10.1038/nature14539"
    assert paper.title == "Deep learning"
    assert paper.year == 2015
    assert paper.venue == "Nature"
    assert [a.family for a in paper.authors] == ["LeCun", "Bengio", "Hinton"]
    assert paper.authors[0].name == "Yann LeCun"
    assert paper.source == "crossref"


@pytest.mark.anyio
async def test_unknown_doi_returns_none():
    client = make_client(lambda r: httpx.Response(404, text="Resource not found."))
    assert await client.get_by_doi("10.1038/doesnotexist") is None


@pytest.mark.anyio
async def test_search_sends_query_and_returns_papers():
    seen = []

    def handler(request: httpx.Request):
        seen.append(request)
        return httpx.Response(200, json={"message": {"items": [DEEP_LEARNING, {"title": []}]}})

    papers = await make_client(handler).search(
        "Deep learning", ["et al.", "LeCun", "Bengio"], rows=3
    )

    params = seen[0].url.params
    assert params["query.bibliographic"] == "Deep learning"
    assert params["query.author"] == "LeCun"  # first real author only, in its own field
    assert params["rows"] == "3"
    assert "type:journal-article" in params["filter"]  # only paper types are searched
    assert "type:dataset" not in params["filter"]
    assert [p.doi for p in papers] == ["10.1038/nature14539"]  # item without title skipped


@pytest.mark.anyio
async def test_mailto_is_sent_only_when_configured():
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json={"message": {"items": []}})

    await make_client(handler, mailto="me@example.org").search("x")
    await make_client(handler).search("x")

    assert seen[0].url.params["mailto"] == "me@example.org"
    assert "mailto:me@example.org" in seen[0].headers["User-Agent"]
    assert "mailto" not in seen[1].url.params
    assert "mailto" not in seen[1].headers["User-Agent"]


@pytest.mark.anyio
@pytest.mark.parametrize("status", [429, 500, 503])
async def test_server_errors_raise_source_error(status):
    client = make_client(lambda r: httpx.Response(status))
    with pytest.raises(SourceError):
        await client.get_by_doi("10.1/x")


@pytest.mark.anyio
async def test_network_error_raises_source_error():
    def handler(request):
        raise httpx.ConnectError("no network")

    with pytest.raises(SourceError, match="Crossref request failed"):
        await make_client(handler).search("x")


def test_parse_work_handles_organisation_author_and_missing_date():
    paper = parse_work({"title": ["A  report\n"], "author": [{"name": "WHO"}], "DOI": "10.1/ABC"})
    assert paper.title == "A report"
    assert paper.authors[0].name == "WHO" and paper.authors[0].family is None
    assert paper.year is None
    assert paper.doi == "10.1/abc"


def test_parse_work_decodes_html_entities():
    # Seen on real data: Crossref sends "&" as "&amp;" in some titles.
    item = {
        "title": ["Deep learning &amp; convolutional networks"],
        "container-title": ["Science &amp; Society"],
    }
    paper = parse_work(item)
    assert paper.title == "Deep learning & convolutional networks"
    assert paper.venue == "Science & Society"
