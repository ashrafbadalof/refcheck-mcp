from __future__ import annotations

import argparse
import asyncio
import json
import logging
import shutil
import time
from pathlib import Path

import httpx
from dotenv import load_dotenv

from refcheck_mcp.config import Settings
from refcheck_mcp.server import build_verifier
from refcheck_mcp.sources.errors import SourceError
from refcheck_mcp.transports import CachingTransport, polite_transport

DATA = Path(__file__).parent / "references.jsonl"
CACHE_DIR = Path(__file__).parent.parent / ".cache" / "http"


def load_cases(path: Path, split: str | None = None) -> list[dict]:
    cases = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    return [c for c in cases if split is None or c["split"] == split]


async def run_case(verifier, case: dict) -> dict:
    """Verify one reference. A source failure becomes the verdict 'error', not a crash."""
    start = time.monotonic()
    try:
        result = await verifier.verify(case["title"], case["authors"], case["year"], case["doi"])
        got, summary = result.verdict, result.assessment.summary
    except SourceError as exc:
        got, summary = "error", str(exc)
    return {**case, "got": got, "summary": summary, "seconds": time.monotonic() - start}


def print_report(rows: list[dict]) -> None:
    print(f"\n{'id':12} {'expected':14} {'got':14} {'ok':4} {'time':>5}  summary")
    for r in rows:
        ok = "OK" if r["got"] == r["expected"] else "MISS"
        print(
            f"{r['id']:12} {r['expected']:14} {r['got']:14} {ok:4} "
            f"{r['seconds']:4.1f}s  {r['summary'][:70]}"
        )

    real = [r for r in rows if r["group"] == "real"]
    broken = [r for r in rows if r["group"] == "broken"]
    exact = sum(r["got"] == r["expected"] for r in rows)
    detected = sum(r["got"] != "verified" for r in broken)
    false_alarms = sum(r["got"] != "verified" for r in real)
    errors = sum(r["got"] == "error" for r in rows)

    print(f"\nExact verdict:   {exact}/{len(rows)}")
    print(f"Detection rate:  {detected}/{len(broken)} broken references flagged")
    print(f"False alarms:    {false_alarms}/{len(real)} real references flagged")
    print(f"Source errors:   {errors}")


async def main(split: str | None, refresh: bool) -> None:
    cases = load_cases(DATA, split)
    load_dotenv()
    settings = Settings.from_env()
    if refresh:
        shutil.rmtree(CACHE_DIR, ignore_errors=True)
    cache = CachingTransport(polite_transport(), CACHE_DIR)
    start = time.monotonic()
    async with httpx.AsyncClient(
        transport=cache, timeout=settings.timeout, follow_redirects=True
    ) as http:
        verifier = build_verifier(settings, http)
        rows = [await run_case(verifier, c) for c in cases]
    print_report(rows)
    print(f"Cache:           {cache.hits} hits, {cache.misses} misses")
    print(f"Total time:      {time.monotonic() - start:.1f}s")


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)  # hide httpx's per-request INFO lines
    parser = argparse.ArgumentParser(description="Score Verifier.verify on the reference test set.")
    parser.add_argument("--split", choices=["dev", "holdout"], help="only run this split")
    parser.add_argument("--refresh", action="store_true", help="empty the cache first")
    args = parser.parse_args()
    asyncio.run(main(args.split, args.refresh))
