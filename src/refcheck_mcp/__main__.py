"""Run the server over stdio: python -m refcheck_mcp

stdout is the MCP protocol channel, so nothing here may print to stdout.
Logs go to stderr.
"""

from __future__ import annotations

import logging
import sys

import anyio
import httpx
from dotenv import load_dotenv

from refcheck_mcp.config import Settings
from refcheck_mcp.server import build_verifier, create_server
from refcheck_mcp.transports import polite_transport


async def _serve(settings: Settings) -> None:
    transport = polite_transport()  # rate limits; no cache: users want fresh answers
    async with httpx.AsyncClient(
        transport=transport, timeout=settings.timeout, follow_redirects=True
    ) as http:
        server = create_server(build_verifier(settings, http))
        await server.run_stdio_async()


def main() -> None:
    logging.basicConfig(stream=sys.stderr, level=logging.INFO)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    load_dotenv()
    anyio.run(_serve, Settings.from_env())


if __name__ == "__main__":
    main()
