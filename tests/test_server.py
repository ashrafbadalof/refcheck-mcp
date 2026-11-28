"""End-to-end through the real MCP protocol (in-process), with fake HTTP underneath."""

import httpx
import pytest
from mcp import Client

from refcheck_mcp.server import create_server
from refcheck_mcp.sources.arxiv import ArxivClient
from refcheck_mcp.sources.crossref import CrossrefClient
from refcheck_mcp.verifier import Verifier
from tests.fakes import ATTENTION, DEEP_LEARNING, arxiv_feed


class FakeInternet:
    """Answers like Crossref and arXiv for a tiny world of two papers."""

    def __init__(self, crossref_down: bool = False):
        self.crossref_down = crossref_down
        self.calls: list[str] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        host, path, params = request.url.host, request.url.path, request.url.params
        self.calls.append(f"{host}{path}")
        if host == "api.crossref.org":
            if self.crossref_down:
                return httpx.Response(503)
            if path == "/works/10.1038/nature14539":
                return httpx.Response(200, json={"message": DEEP_LEARNING})
            if path.startswith("/works/"):
                return httpx.Response(404)
            hit = "deep learning" in params["query.bibliographic"].lower()
            return httpx.Response(200, json={"message": {"items": [DEEP_LEARNING] if hit else []}})
        if host == "export.arxiv.org":
            wanted = params.get("id_list") == "1706.03762" or "ti:attention" in params.get(
                "search_query", ""
            )
            return httpx.Response(200, text=arxiv_feed(ATTENTION) if wanted else arxiv_feed())
        return httpx.Response(500)


def make_server(internet: FakeInternet):
    http = httpx.AsyncClient(transport=httpx.MockTransport(internet))
    return create_server(Verifier(CrossrefClient(http), ArxivClient(http, min_interval=0)))


@pytest.mark.anyio
async def test_lists_three_read_only_tools_and_prompt():
    async with Client(make_server(FakeInternet())) as client:
        tools = (await client.list_tools()).tools
        prompts = (await client.list_prompts()).prompts
    assert sorted(t.name for t in tools) == ["lookup_doi", "search_paper", "verify_reference"]
    assert all(t.annotations.read_only_hint for t in tools)
    assert [p.name for p in prompts] == ["check_references"]


@pytest.mark.anyio
async def test_verify_with_correct_doi():
    internet = FakeInternet()
    async with Client(make_server(internet)) as client:
        result = await client.call_tool(
            "verify_reference",
            {
                "title": "Deep learning",
                "authors": ["Y. LeCun", "G. Hinton"],
                "year": 2015,
                "doi": "https://doi.org/10.1038/NATURE14539",
            },
        )
    data = result.structured_content
    assert data["verdict"] == "verified"
    assert data["sources_checked"] == ["crossref (doi)"]
    assert internet.calls == ["api.crossref.org/works/10.1038/nature14539"]  # no search needed


@pytest.mark.anyio
async def test_arxiv_doi_goes_to_arxiv_not_crossref():
    internet = FakeInternet()
    async with Client(make_server(internet)) as client:
        result = await client.call_tool(
            "verify_reference",
            {
                "title": "Attention is all you need",
                "authors": ["Vaswani et al."],
                "year": 2017,
                "doi": "10.48550/arXiv.1706.03762",
            },
        )
    assert result.structured_content["verdict"] == "verified"
    assert all("crossref" not in c for c in internet.calls)


@pytest.mark.anyio
async def test_arxiv_only_paper_found_via_search():
    async with Client(make_server(FakeInternet())) as client:
        result = await client.call_tool(
            "verify_reference",
            {
                "title": "Attention Is All You Need",
                "authors": ["A. Vaswani", "N. Shazeer"],
                "year": 2017,
            },
        )
    data = result.structured_content
    assert data["verdict"] == "verified"
    assert data["matched"]["source"] == "arxiv"
    assert data["sources_checked"] == ["crossref", "arxiv"]


@pytest.mark.anyio
async def test_wrong_year_reports_mismatch():
    async with Client(make_server(FakeInternet())) as client:
        result = await client.call_tool(
            "verify_reference", {"title": "Deep learning", "authors": ["LeCun"], "year": 2012}
        )
    data = result.structured_content
    assert data["verdict"] == "details_wrong"
    assert data["mismatches"][0]["message"] == "year: cited 2012, actual 2015"


@pytest.mark.anyio
async def test_invented_reference_not_found():
    async with Client(make_server(FakeInternet())) as client:
        result = await client.call_tool(
            "verify_reference",
            {"title": "Neural folding of quantum llamas", "authors": ["Z. Nobody"], "year": 2020},
        )
    assert result.structured_content["verdict"] == "not_found"


@pytest.mark.anyio
async def test_source_down_is_an_error_not_a_false_not_found():
    async with Client(make_server(FakeInternet(crossref_down=True))) as client:
        result = await client.call_tool(
            "verify_reference", {"title": "Neural folding of quantum llamas", "year": 2020}
        )
    assert result.is_error
    assert "would be unreliable" in result.content[0].text


@pytest.mark.anyio
async def test_lookup_doi_found_and_missing():
    async with Client(make_server(FakeInternet())) as client:
        found = await client.call_tool("lookup_doi", {"doi": "10.1038/nature14539"})
        missing = await client.call_tool("lookup_doi", {"doi": "10.1038/nope"})
        invalid = await client.call_tool("lookup_doi", {"doi": "not a doi"})
    assert found.structured_content["found"] is True
    assert found.structured_content["record"]["year"] == 2015
    assert missing.structured_content == {"found": False, "doi": "10.1038/nope", "record": None}
    assert invalid.is_error and "Not a valid DOI" in invalid.content[0].text


@pytest.mark.anyio
async def test_search_paper_ranks_candidates():
    async with Client(make_server(FakeInternet())) as client:
        result = await client.call_tool(
            "search_paper", {"title": "Deep learning", "authors": ["LeCun"]}
        )
    cands = result.structured_content["candidates"]
    assert cands[0]["doi"] == "10.1038/nature14539"
    assert cands[0]["title_score"] == 100.0


@pytest.mark.anyio
async def test_prompt_includes_text_and_instructions():
    async with Client(make_server(FakeInternet())) as client:
        prompt = await client.get_prompt("check_references", {"text": "Smith (2020). A paper."})
    text = prompt.messages[0].content.text
    assert "Smith (2020). A paper." in text
    assert "verify_reference" in text
