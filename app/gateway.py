"""The LLM gateway: every model call in the platform goes through here.

route -> cache lookup -> provider call with retries -> cost -> log.
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
from dataclasses import dataclass
from typing import Any

from .config import ModelTier, Settings
from .providers import Completion, Provider, TransientError
from .router import RouteDecision, route
from .store import RequestLog, Store


class ResponseCache:
    """In-memory TTL cache for identical single-turn chat requests."""

    def __init__(self, ttl_seconds: int) -> None:
        self.ttl = ttl_seconds
        self._data: dict[str, tuple[float, Completion]] = {}
        self._lock = threading.Lock()

    @staticmethod
    def key(model: str, system: str | None, messages: list[dict[str, Any]]) -> str:
        raw = json.dumps([model, system, messages], sort_keys=True, default=str)
        return hashlib.sha256(raw.encode()).hexdigest()

    def get(self, key: str) -> Completion | None:
        with self._lock:
            hit = self._data.get(key)
            if not hit:
                return None
            ts, value = hit
            if time.time() - ts > self.ttl:
                del self._data[key]
                return None
            return value

    def put(self, key: str, value: Completion) -> None:
        with self._lock:
            self._data[key] = (time.time(), value)


@dataclass
class ChatResult:
    answer: str
    tier: str
    model: str
    route_reason: str
    route_score: int
    latency_ms: float
    input_tokens: int
    output_tokens: int
    cost_usd: float
    cost_inr: float
    cached: bool
    attempts: int


class Gateway:
    def __init__(self, provider: Provider, store: Store, settings: Settings) -> None:
        self.provider = provider
        self.store = store
        self.settings = settings
        self.cache = ResponseCache(settings.cache_ttl_seconds)

    # -- public: one-shot chat with auto-routing ----------------------------
    def chat(self, query: str, tier: str | None = None, system: str | None = None) -> ChatResult:
        decision: RouteDecision = route(query, tier)
        messages = [{"role": "user", "content": query}]
        key = self.cache.key(decision.tier.model, system, messages)

        cached = self.cache.get(key)
        if cached is not None:
            self.store.log_request(RequestLog(
                source="chat", tier=decision.tier.name, model=cached.model,
                status="cache_hit", attempts=0, latency_ms=0.0,
                input_tokens=0, output_tokens=0, cost_usd=0.0,
                route_reason=decision.reason, prompt=query,
            ))
            return self._result(decision, cached, 0.0, 0.0, cached=True, attempts=0)

        comp, latency_ms, attempts = self.complete(
            decision.tier, messages, system=system, source="chat",
            route_reason=decision.reason,
        )
        if comp.stop_reason == "end_turn":
            self.cache.put(key, comp)
        cost = decision.tier.cost_usd(comp.input_tokens, comp.output_tokens)
        return self._result(decision, comp, latency_ms, cost, cached=False, attempts=attempts)

    # -- public: low-level call used by chat and the agent loop -------------
    def complete(
        self,
        tier: ModelTier,
        messages: list[dict[str, Any]],
        system: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        source: str = "chat",
        route_reason: str = "",
    ) -> tuple[Completion, float, int]:
        prompt = _preview(messages)
        last_error: Exception | None = None
        for attempt in range(1, self.settings.max_retries + 2):
            start = time.perf_counter()
            try:
                comp = self.provider.complete(
                    tier, messages, system=system, tools=tools,
                    max_tokens=self.settings.max_tokens,
                )
            except TransientError as e:
                last_error = e
                if attempt <= self.settings.max_retries:
                    time.sleep(self._backoff(attempt))
                    continue
                break
            except Exception as e:  # non-retryable: log and re-raise
                self._log_error(tier, source, route_reason, prompt, attempt, start, e)
                raise
            latency_ms = (time.perf_counter() - start) * 1000
            self.store.log_request(RequestLog(
                source=source, tier=tier.name, model=comp.model,
                status="ok" if attempt == 1 else "retry_ok", attempts=attempt,
                latency_ms=latency_ms, input_tokens=comp.input_tokens,
                output_tokens=comp.output_tokens,
                cost_usd=tier.cost_usd(comp.input_tokens, comp.output_tokens),
                route_reason=route_reason, prompt=prompt,
                error=str(last_error) if last_error else "",
            ))
            return comp, latency_ms, attempt

        self._log_error(tier, source, route_reason, prompt,
                        self.settings.max_retries + 1, time.perf_counter(), last_error)
        raise RuntimeError(f"model call failed after retries: {last_error}")

    # -- helpers --------------------------------------------------------------
    def _backoff(self, attempt: int) -> float:
        """Exponential backoff: 1s, 2s, 4s... (scaled down for the mock)."""
        base = 0.2 * self.settings.mock_latency_scale if self.provider.name == "mock" else 1.0
        return min(base * 2 ** (attempt - 1), 8.0)

    def _log_error(self, tier, source, reason, prompt, attempts, start, err) -> None:
        self.store.log_request(RequestLog(
            source=source, tier=tier.name, model=tier.model, status="error",
            attempts=attempts, latency_ms=(time.perf_counter() - start) * 1000,
            input_tokens=0, output_tokens=0, cost_usd=0.0,
            route_reason=reason, prompt=prompt, error=str(err),
        ))

    def _result(self, d: RouteDecision, c: Completion, latency_ms: float,
                cost: float, cached: bool, attempts: int) -> ChatResult:
        return ChatResult(
            answer=c.text, tier=d.tier.name, model=c.model,
            route_reason=d.reason, route_score=d.score, latency_ms=latency_ms,
            input_tokens=0 if cached else c.input_tokens,
            output_tokens=0 if cached else c.output_tokens,
            cost_usd=cost, cost_inr=cost * self.settings.usd_to_inr,
            cached=cached, attempts=attempts,
        )


def _preview(messages: list[dict[str, Any]]) -> str:
    for m in messages:
        if m["role"] == "user" and isinstance(m["content"], str):
            return m["content"]
    return ""
