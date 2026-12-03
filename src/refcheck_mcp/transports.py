from __future__ import annotations

import asyncio
import hashlib
import json
import time
from collections.abc import Mapping
from pathlib import Path

import httpx

DEFAULT_INTERVALS = {"export.arxiv.org": 3.0}


class RateLimitTransport(httpx.AsyncBaseTransport):
    """Waits so that requests to the same host are at least `interval` seconds apart."""

    def __init__(self, inner: httpx.AsyncBaseTransport, intervals: Mapping[str, float]) -> None:
        self._inner = inner
        self._intervals = dict(intervals)
        self._locks: dict[str, asyncio.Lock] = {}
        self._last: dict[str, float] = {}

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        host = request.url.host
        interval = self._intervals.get(host)
        if not interval:
            return await self._inner.handle_async_request(request)
        async with self._locks.setdefault(host, asyncio.Lock()):
            last = self._last.get(host)
            if last is not None:
                wait = last + interval - time.monotonic()
                if wait > 0:
                    await asyncio.sleep(wait)
            try:
                return await self._inner.handle_async_request(request)
            finally:
                self._last[host] = time.monotonic()

    async def aclose(self) -> None:
        await self._inner.aclose()


class RetryTransport(httpx.AsyncBaseTransport):
    """Tries again after a short pause when a request fails for a temporary reason
    (429, 5xx, timeout, connection error). Waits 1 s, then 2 s; then gives up."""

    def __init__(self, inner: httpx.AsyncBaseTransport, retries: int = 2, backoff: float = 1.0):
        self._inner = inner
        self._retries = retries
        self._backoff = backoff

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        for attempt in range(self._retries + 1):
            last_try = attempt == self._retries
            delay = self._backoff * 2**attempt
            try:
                response = await self._inner.handle_async_request(request)
            except httpx.TransportError:
                if last_try:
                    raise
            else:
                if is_real_answer(response.status_code) or last_try:
                    return response
                retry_after = response.headers.get("retry-after", "")
                if retry_after.isdigit():  # the server says how long to wait (capped)
                    delay = max(delay, min(float(retry_after), 10.0))
                await response.aclose()
            await asyncio.sleep(delay)
        raise AssertionError("unreachable")

    async def aclose(self) -> None:
        await self._inner.aclose()


class CachingTransport(httpx.AsyncBaseTransport):
    """Saves real answers to disk (one JSON file per URL) and replays them later.

    Failures (429 rate limit, 5xx server errors, network errors) are never saved,
    so a one-off hiccup cannot become a permanent answer.
    """

    def __init__(self, inner: httpx.AsyncBaseTransport, directory: Path) -> None:
        self._inner = inner
        self._dir = Path(directory)
        self.hits = 0
        self.misses = 0

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if request.method != "GET":
            return await self._inner.handle_async_request(request)
        url = str(request.url.copy_remove_param("mailto"))  # keep emails out of the cache
        path = self._dir / (hashlib.sha256(url.encode()).hexdigest()[:32] + ".json")

        if path.exists():
            self.hits += 1
            return _to_response(json.loads(path.read_text(encoding="utf-8")), request)

        self.misses += 1
        response = await self._inner.handle_async_request(request)
        await response.aread()
        entry = {
            "url": url,
            "status": response.status_code,
            "content_type": response.headers.get("content-type", ""),
            "body": response.content.decode("utf-8", errors="replace"),  # both APIs send UTF-8
        }
        await response.aclose()
        if is_real_answer(response.status_code):
            self._dir.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(entry, ensure_ascii=False, indent=1), encoding="utf-8")
            tmp.replace(path)  # write then rename: a crash never leaves half a file
        return _to_response(entry, request)

    async def aclose(self) -> None:
        await self._inner.aclose()


def is_real_answer(status: int) -> bool:
    """True for answers worth keeping: 200, and also 404/400 ("does not exist", "bad id")."""
    return status < 500 and status != 429


def polite_transport() -> httpx.AsyncBaseTransport:
    """The real network with retries and per-host rate limits.

    Retry sits above the rate limit, so every retry also respects the limit.
    """
    return RetryTransport(RateLimitTransport(httpx.AsyncHTTPTransport(), DEFAULT_INTERVALS))


def _to_response(entry: dict, request: httpx.Request) -> httpx.Response:
    return httpx.Response(
        entry["status"],
        headers={"content-type": entry["content_type"]},
        content=entry["body"].encode("utf-8"),
        request=request,
    )
