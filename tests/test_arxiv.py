import httpx
import pytest

from refcheck_mcp.sources.arxiv import ArxivClient, parse_feed, title_query_words
from refcheck_mcp.sources.errors import SourceError
from tests.fakes import ATTENTION, arxiv_entry, arxiv_feed

ERROR_FEED = """<?xml version='1.0' encoding='UTF-8'?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>https://arxiv.org/api/errors#incorrect_id_format_for_notanid</id>
    <title>Error</title>
    <author><name>arXiv api core</name></author>
  </entry>
</feed>"""


def make_client(handler):
    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return ArxivClient(http, min_interval=0)


@pytest.mark.anyio
async def test_get_by_id_parses_entry():
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, text=arxiv_feed(ATTENTION))

    paper = await make_client(handler).get_by_id("1706.03762")

    assert seen[0].url.params["id_list"] == "1706.03762"
    assert paper.title == "Attention Is All You Need"  # newlines/indent collapsed
    assert paper.year == 2017
    assert paper.arxiv_id == "1706.03762"  # version suffix removed
    assert paper.doi == "10.48550/arxiv.1706.03762"
    assert paper.venue == "arXiv"
    assert [a.name for a in paper.authors][:2] == ["Ashish Vaswani", "Noam Shazeer"]


@pytest.mark.anyio
async def test_unknown_id_returns_none():
    # Real arXiv behaviour: a well-formed but unknown id gives 200 with no entries.
    client = make_client(lambda r: httpx.Response(200, text=arxiv_feed()))
    assert await client.get_by_id("2501.99999") is None


@pytest.mark.anyio
async def test_malformed_id_returns_none():
    client = make_client(lambda r: httpx.Response(400, text=ERROR_FEED))
    assert await client.get_by_id("notanid") is None


@pytest.mark.anyio
async def test_search_builds_and_query():
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, text=arxiv_feed(ATTENTION))

    papers = await make_client(handler).search("Attention Is All You Need!")
    assert seen[0].url.params["search_query"] == "ti:attention AND ti:all AND ti:you AND ti:need"
    assert len(papers) == 1


@pytest.mark.anyio
async def test_search_with_only_stopwords_makes_no_request():
    def handler(request):
        raise AssertionError("should not be called")

    assert await make_client(handler).search("The of and") == []


@pytest.mark.anyio
async def test_server_error_raises():
    client = make_client(lambda r: httpx.Response(503))
    with pytest.raises(SourceError):
        await client.search("attention")


def test_error_entries_are_ignored():
    assert parse_feed(ERROR_FEED) == []


def test_invalid_xml_raises():
    with pytest.raises(SourceError):
        parse_feed("<not xml")


def test_old_style_id_and_journal_fields():
    entry = arxiv_entry(
        "hep-th/9901001", "Old paper", ["A. Author"], "1999-01-01T00:00:00Z", doi="10.1000/J.X"
    )
    paper = parse_feed(arxiv_feed(entry))[0]
    assert paper.arxiv_id == "hep-th/9901001"
    assert paper.extra["journal_doi"] == "10.1000/j.x"


def test_query_words_drop_stopwords_and_operators():
    assert title_query_words("A Study of AND/OR in the Wild") == ["study", "wild"]


@pytest.mark.anyio
async def test_throttle_spaces_requests(monkeypatch):
    sleeps = []

    async def fake_sleep(seconds):
        sleeps.append(seconds)

    monkeypatch.setattr("refcheck_mcp.sources.arxiv.asyncio.sleep", fake_sleep)
    http = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda r: httpx.Response(200, text=arxiv_feed()))
    )
    client = ArxivClient(http, min_interval=3.0)
    await client.get_by_id("1")
    await client.get_by_id("2")
    assert len(sleeps) == 1 and 2.5 < sleeps[0] <= 3.0
