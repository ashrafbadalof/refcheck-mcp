"""Settings read from the environment (and .env).

Only this module reads environment variables. Everything else gets a `Settings`
object passed in, which keeps the rest of the code easy to test.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass

DEFAULT_TIMEOUT = 15.0


@dataclass(frozen=True)
class Settings:
    crossref_mailto: str | None = None
    timeout: float = DEFAULT_TIMEOUT

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> Settings:
        env = os.environ if environ is None else environ
        mailto = (env.get("CROSSREF_MAILTO") or "").strip() or None
        raw_timeout = (env.get("REFCHECK_TIMEOUT") or "").strip()
        try:
            timeout = float(raw_timeout) if raw_timeout else DEFAULT_TIMEOUT
        except ValueError as exc:
            raise ValueError(f"REFCHECK_TIMEOUT must be a number, got {raw_timeout!r}") from exc
        if timeout <= 0:
            raise ValueError("REFCHECK_TIMEOUT must be positive")
        return cls(crossref_mailto=mailto, timeout=timeout)
