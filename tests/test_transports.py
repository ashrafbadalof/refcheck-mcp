import httpx
import pytest

from refcheck_mcp.transports import CachingTransport, RateLimitTransport


class Network:
    """A fake network that counts calls and answers with the next status in `statuses`."""

    def __init__(self, *statuses: int) -> None:
        self.statuses = list(statuses) or [200]
        self.calls = 0

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.calls += 1
        status = self.statuses[min(self.calls, len(self.statuses)) - 1]
        return httpx.Response(status, text=f"answer {self.calls} for {request.url.path}")


def cached_client(network: Network, tmp_path) -> tuple[httpx.AsyncClient, CachingTransport]:
    cache = CachingTransport(httpx.MockTransport(network), tmp_path)
    return httpx.AsyncClient(transport=cache), cache


@pytest.mark.anyio
async def test_second_identical_request_comes_from_disk(tmp_path):
    network = Network()
    http, cache = cached_client(network, tmp_path)

    first = await http.get("https://api.crossref.org/works", params={"q": "deep learning"})
    second = await http.get("https://api.crossref.org/works", params={"q": "deep learning"})

    assert network.calls == 1
    assert (cache.misses, cache.hits) == (1, 1)
    assert second.status_code == 200 and second.text == first.text == "answer 1 for /works"


@pytest.mark.anyio
async def test_different_requests_are_cached_separately(tmp_path):
    network = Network()
    http, _ = cached_client(network, tmp_path)
    await http.get("https://api.crossref.org/works", params={"q": "a"})
    await http.get("https://api.crossref.org/works", params={"q": "b"})
    assert network.calls == 2


@pytest.mark.anyio
async def test_mailto_is_not_part_of_the_key_or_the_file(tmp_path):
    network = Network()
    http, _ = cached_client(network, tmp_path)
    await http.get("https://api.crossref.org/works", params={"q": "a", "mailto": "me@example.org"})
    await http.get("https://api.crossref.org/works", params={"q": "a"})

    assert network.calls == 1
    files = list(tmp_path.glob("*.json"))
    assert len(files) == 1 and "me@example.org" not in files[0].read_text(encoding="utf-8")


@pytest.mark.anyio
@pytest.mark.parametrize("status", [429, 500, 503])
async def test_failures_are_not_cached(tmp_path, status):
    network = Network(status, 200)  # fails once, then works
    http, _ = cached_client(network, tmp_path)

    first = await http.get("https://api.crossref.org/works/10.1/x")
    second = await http.get("https://api.crossref.org/works/10.1/x")

    assert first.status_code == status
    assert second.status_code == 200
    assert network.calls == 2


@pytest.mark.anyio
async def test_not_found_is_a_real_answer_and_is_cached(tmp_path):
    network = Network(404)
    http, _ = cached_client(network, tmp_path)
    await http.get("https://api.crossref.org/works/10.1/fake")
    again = await http.get("https://api.crossref.org/works/10.1/fake")
    assert again.status_code == 404 and network.calls == 1


@pytest.mark.anyio
async def test_rate_limit_waits_only_for_listed_hosts(monkeypatch):
    sleeps = []

    async def fake_sleep(seconds):
        sleeps.append(seconds)

    monkeypatch.setattr("refcheck_mcp.transports.asyncio.sleep", fake_sleep)
    limited = RateLimitTransport(httpx.MockTransport(Network()), {"export.arxiv.org": 3.0})
    http = httpx.AsyncClient(transport=limited)

    await http.get("https://export.arxiv.org/api/query")  # first request: no wait
    await http.get("https://api.crossref.org/works")  # other host: no wait
    await http.get("https://export.arxiv.org/api/query")  # second arXiv request: waits

    assert len(sleeps) == 1 and 2.5 < sleeps[0] <= 3.0


@pytest.mark.anyio
async def test_cache_hit_skips_the_rate_limit(monkeypatch, tmp_path):
    sleeps = []

    async def fake_sleep(seconds):
        sleeps.append(seconds)

    monkeypatch.setattr("refcheck_mcp.transports.asyncio.sleep", fake_sleep)
    network = Network()
    limited = RateLimitTransport(httpx.MockTransport(network), {"export.arxiv.org": 3.0})
    http = httpx.AsyncClient(transport=CachingTransport(limited, tmp_path))

    await http.get("https://export.arxiv.org/api/query", params={"id_list": "1"})
    await http.get("https://export.arxiv.org/api/query", params={"id_list": "1"})

    assert network.calls == 1 and sleeps == []
