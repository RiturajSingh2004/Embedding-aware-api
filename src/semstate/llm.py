"""LLM client: protocol, cached wrapper, call logger, retry logic.

Requirements from PLAN.md section 5:
- CachedLLM: key = sha256(model, system, user, temperature, max_tokens)
- Cache hits increment cache_hits but NOT llm_calls_billed
- Every call logged to calls.jsonl
- Retry with exponential backoff
- On persistent JSON failure, return sentinel and count in stats
"""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import time
from pathlib import Path
from typing import Any

from semstate.types import LLMClient

logger = logging.getLogger(__name__)


class StubLLMClient:
    """A stub LLM client for testing — returns empty JSON."""

    def __init__(self, model: str = "stub", temperature: float = 0.0):
        self.model = model
        self.temperature = temperature

    def complete(
        self,
        system: str,
        user: str,
        *,
        max_tokens: int = 512,
        json_mode: bool = False,
        tag: str = "",
    ) -> str:
        if json_mode:
            return '{"items": []}'
        return ""


class AnthropicLLMClient:
    """LLM client backed by the Anthropic API."""

    def __init__(self, model: str, temperature: float = 0.0, api_key: str | None = None):
        import anthropic
        self.model = model
        self.temperature = temperature
        self._client = anthropic.Anthropic(api_key=api_key) if api_key else anthropic.Anthropic()

    def complete(
        self,
        system: str,
        user: str,
        *,
        max_tokens: int = 512,
        json_mode: bool = False,
        tag: str = "",
    ) -> str:
        message = self._client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            temperature=self.temperature,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        return message.content[0].text


class CallLogger:
    """Logs every LLM call to a JSONL file."""

    def __init__(self, log_path: str | Path | None = None):
        self._log_path = Path(log_path) if log_path else None
        self._records: list[dict[str, Any]] = []

    def log(
        self,
        tag: str,
        model: str,
        in_tokens: int,
        out_tokens: int,
        latency_ms: float,
        cached: bool,
    ) -> None:
        record = {
            "tag": tag,
            "model": model,
            "in_tokens": in_tokens,
            "out_tokens": out_tokens,
            "latency_ms": latency_ms,
            "cached": cached,
            "timestamp": time.time(),
        }
        self._records.append(record)
        if self._log_path:
            self._log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self._log_path, "a") as f:
                f.write(json.dumps(record) + "\n")

    @property
    def records(self) -> list[dict[str, Any]]:
        return list(self._records)


class LLMCache:
    """SQLite-backed deterministic cache for LLM calls.

    Key = sha256(model, system, user, temperature, max_tokens).
    """

    def __init__(self, cache_path: str | Path):
        self._path = Path(cache_path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self._path))
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS cache "
            "(key TEXT PRIMARY KEY, response TEXT NOT NULL, created_at REAL NOT NULL)"
        )
        self._conn.commit()

    @staticmethod
    def _make_key(
        model: str, system: str, user: str, temperature: float, max_tokens: int
    ) -> str:
        payload = json.dumps(
            {
                "model": model,
                "system": system,
                "user": user,
                "temperature": temperature,
                "max_tokens": max_tokens,
            },
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode()).hexdigest()

    def get(
        self, model: str, system: str, user: str, temperature: float, max_tokens: int
    ) -> str | None:
        key = self._make_key(model, system, user, temperature, max_tokens)
        row = self._conn.execute(
            "SELECT response FROM cache WHERE key = ?", (key,)
        ).fetchone()
        return row[0] if row else None

    def put(
        self,
        model: str,
        system: str,
        user: str,
        temperature: float,
        max_tokens: int,
        response: str,
    ) -> None:
        key = self._make_key(model, system, user, temperature, max_tokens)
        self._conn.execute(
            "INSERT OR REPLACE INTO cache (key, response, created_at) VALUES (?, ?, ?)",
            (key, response, time.time()),
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()


class CachedLLM:
    """LLM client wrapper with caching, logging, and retry.

    Wraps any LLMClient-compatible client with:
    - Deterministic disk cache (cache hits don't count as billed calls)
    - Call logging to JSONL
    - Exponential backoff retry on failure
    - JSON parse failure sentinel
    """

    SENTINEL = '{"error": "llm_parse_failure"}'
    MAX_RETRIES = 3
    INITIAL_BACKOFF_S = 1.0

    def __init__(
        self,
        client: Any,  # LLMClient protocol
        cache_path: str | Path | None = None,
        call_log_path: str | Path | None = None,
    ):
        self._client = client
        self._cache = LLMCache(cache_path) if cache_path else None
        self._logger = CallLogger(call_log_path)

        # Counters
        self._llm_calls_billed = 0
        self._cache_hits = 0
        self._total_in_tokens = 0
        self._total_out_tokens = 0
        self._llm_parse_failures = 0

    @property
    def model(self) -> str:
        return getattr(self._client, "model", "unknown")

    @property
    def temperature(self) -> float:
        return getattr(self._client, "temperature", 0.0)

    def complete(
        self,
        system: str,
        user: str,
        *,
        max_tokens: int = 512,
        json_mode: bool = False,
        tag: str = "",
    ) -> str:
        # Check cache
        if self._cache:
            cached = self._cache.get(
                self.model, system, user, self.temperature, max_tokens
            )
            if cached is not None:
                self._cache_hits += 1
                # Estimate tokens for logging
                from semstate.tokens import count_tokens
                in_tok = count_tokens(system + user)
                out_tok = count_tokens(cached)
                self._logger.log(tag, self.model, in_tok, out_tok, 0.0, True)
                return cached

        # Call with retry
        response = self._call_with_retry(system, user, max_tokens=max_tokens, tag=tag)

        # Validate JSON if required
        if json_mode:
            try:
                json.loads(response)
            except (json.JSONDecodeError, TypeError):
                logger.warning("LLM returned invalid JSON for tag=%s: %s", tag, response[:200])
                self._llm_parse_failures += 1
                response = self.SENTINEL

        # Cache the result
        if self._cache:
            self._cache.put(
                self.model, system, user, self.temperature, max_tokens, response
            )

        return response

    def _call_with_retry(
        self,
        system: str,
        user: str,
        *,
        max_tokens: int,
        tag: str,
    ) -> str:
        from semstate.tokens import count_tokens

        backoff = self.INITIAL_BACKOFF_S
        last_error: Exception | None = None

        for attempt in range(self.MAX_RETRIES):
            try:
                t0 = time.time()
                response = self._client.complete(
                    system, user, max_tokens=max_tokens, tag=tag
                )
                latency_ms = (time.time() - t0) * 1000

                in_tok = count_tokens(system + user)
                out_tok = count_tokens(response)
                self._llm_calls_billed += 1
                self._total_in_tokens += in_tok
                self._total_out_tokens += out_tok
                self._logger.log(tag, self.model, in_tok, out_tok, latency_ms, False)
                return response

            except Exception as e:
                last_error = e
                logger.warning(
                    "LLM call failed (attempt %d/%d, tag=%s): %s",
                    attempt + 1, self.MAX_RETRIES, tag, e,
                )
                if attempt < self.MAX_RETRIES - 1:
                    time.sleep(backoff)
                    backoff *= 2

        logger.error("LLM call failed after %d retries: %s", self.MAX_RETRIES, last_error)
        self._llm_parse_failures += 1
        return self.SENTINEL

    def stats(self) -> dict[str, float]:
        return {
            "llm_calls_billed": float(self._llm_calls_billed),
            "cache_hits": float(self._cache_hits),
            "total_in_tokens": float(self._total_in_tokens),
            "total_out_tokens": float(self._total_out_tokens),
            "llm_parse_failures": float(self._llm_parse_failures),
        }
