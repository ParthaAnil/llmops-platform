"""Model providers behind one interface.

- AnthropicProvider calls Claude through the official `anthropic` SDK.
- MockProvider runs offline with deterministic answers, so the whole platform
  (dashboard, routing, evals) works without an API key.
"""
from __future__ import annotations

import random
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Protocol

from .config import ModelTier, Settings


@dataclass
class ToolCall:
    id: str
    name: str
    input: dict[str, Any]


@dataclass
class Completion:
    text: str
    model: str
    stop_reason: str
    input_tokens: int
    output_tokens: int
    # Raw assistant content, replayed unchanged in multi-turn agent loops.
    content: list[Any] = field(default_factory=list)
    tool_calls: list[ToolCall] = field(default_factory=list)


class TransientError(Exception):
    """A failure worth retrying (rate limit, overload, network)."""


class Provider(Protocol):
    name: str

    def complete(
        self,
        tier: ModelTier,
        messages: list[dict[str, Any]],
        system: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int = 16000,
    ) -> Completion: ...


# --------------------------------------------------------------------------
# Real provider
# --------------------------------------------------------------------------
class AnthropicProvider:
    name = "anthropic"

    def __init__(self) -> None:
        import anthropic

        self._anthropic = anthropic
        # Retries are done by the gateway so every attempt is logged.
        self.client = anthropic.Anthropic(max_retries=0)

    def complete(self, tier, messages, system=None, tools=None, max_tokens=16000):
        a = self._anthropic
        kwargs: dict[str, Any] = {
            "model": tier.model,
            "max_tokens": max_tokens,
            "messages": messages,
            "output_config": {"effort": tier.effort},
        }
        if system:
            kwargs["system"] = system
        if tools:
            kwargs["tools"] = tools
        try:
            if tier.refusal_fallback:
                # On a safety refusal the API re-runs the request on a
                # fallback model chosen by refusal category.
                resp = self.client.beta.messages.create(
                    betas=["server-side-fallback-2026-07-01"],
                    fallbacks="default",
                    **kwargs,
                )
            else:
                resp = self.client.messages.create(**kwargs)
        except a.RateLimitError as e:
            raise TransientError(f"rate limited: {e.message}") from e
        except a.APIStatusError as e:
            if e.status_code >= 500:
                raise TransientError(f"server error {e.status_code}") from e
            raise
        except a.APIConnectionError as e:
            raise TransientError("connection error") from e

        text = "".join(b.text for b in resp.content if b.type == "text")
        calls = [
            ToolCall(b.id, b.name, dict(b.input))
            for b in resp.content
            if b.type == "tool_use"
        ]
        return Completion(
            text=text,
            model=resp.model,
            stop_reason=resp.stop_reason or "end_turn",
            input_tokens=resp.usage.input_tokens,
            output_tokens=resp.usage.output_tokens,
            content=list(resp.content),
            tool_calls=calls,
        )


# --------------------------------------------------------------------------
# Offline mock provider
# --------------------------------------------------------------------------
_MOCK_LATENCY = {"small": 0.15, "medium": 0.5, "large": 1.2}
_CANNED = {"capital of france": "The capital of France is Paris."}


def _tokens(text: str) -> int:
    return max(1, len(text) // 4)


def _last_user_text(messages: list[dict[str, Any]]) -> str:
    for m in reversed(messages):
        if m["role"] == "user" and isinstance(m["content"], str):
            return m["content"]
    return ""


def _last_tool_results(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    last = messages[-1]
    if last["role"] == "user" and isinstance(last["content"], list):
        return [b for b in last["content"] if b.get("type") == "tool_result"]
    return []


def _previous_tool_call(messages: list[dict[str, Any]]) -> dict[str, Any] | None:
    for m in reversed(messages):
        if m["role"] == "assistant" and isinstance(m["content"], list):
            for b in m["content"]:
                if isinstance(b, dict) and b.get("type") == "tool_use":
                    return b
    return None


class MockProvider:
    """Deterministic stand-in for Claude, good enough to demo every feature.

    For agent tasks it picks tools by keyword, and for "a x b" maths it first
    sends a malformed expression so the eval trace shows a failed call
    followed by a retry with a fix.
    """

    name = "mock"

    def __init__(self, settings: Settings, seed: int | None = None) -> None:
        self.settings = settings
        self.rng = random.Random(seed)

    def complete(self, tier, messages, system=None, tools=None, max_tokens=16000):
        time.sleep(_MOCK_LATENCY[tier.name] * self.settings.mock_latency_scale)
        if self.rng.random() < self.settings.mock_failure_rate:
            raise TransientError("mock: simulated 529 overloaded")

        prompt = " ".join(
            m["content"] if isinstance(m["content"], str) else str(m["content"])
            for m in messages
        )
        if tools:
            content = self._agent_step(messages, {t["name"] for t in tools})
        else:
            content = [{"type": "text", "text": self._answer(tier, _last_user_text(messages))}]

        calls = [
            ToolCall(b["id"], b["name"], b["input"])
            for b in content
            if b["type"] == "tool_use"
        ]
        text = "".join(b["text"] for b in content if b["type"] == "text")
        return Completion(
            text=text,
            model=f"mock-{tier.model}",
            stop_reason="tool_use" if calls else "end_turn",
            input_tokens=_tokens(prompt) + _tokens(system or ""),
            output_tokens=_tokens(text) + 20 * len(calls),
            content=content,
            tool_calls=calls,
        )

    # -- plain chat ---------------------------------------------------------
    def _answer(self, tier: ModelTier, query: str) -> str:
        for key, answer in _CANNED.items():
            if key in query.lower():
                return answer
        return (
            f"[mock {tier.name} model] Here is a {tier.label} answer to: "
            f"\"{query[:120]}\". Set ANTHROPIC_API_KEY to get real answers."
        )

    # -- agent loop ---------------------------------------------------------
    def _agent_step(self, messages, tool_names: set[str]) -> list[dict[str, Any]]:
        results = _last_tool_results(messages)
        if results:
            result = results[-1]
            if result.get("is_error"):
                prev = _previous_tool_call(messages) or {}
                fixed = dict(prev.get("input", {}))
                if "expression" in fixed:
                    fixed["expression"] = re.sub(r"\s*[x×]\s*", "*", fixed["expression"])
                return [
                    {"type": "text", "text": "That call failed, retrying with a fix."},
                    self._tool_use(prev.get("name", "calculator"), fixed),
                ]
            return [{"type": "text", "text": f"Final answer: {result['content']}"}]

        task = _last_user_text(messages)
        low = task.lower()
        if "weather" in low and "get_weather" in tool_names:
            m = re.search(r"\bin ([A-Za-z ]+?)(?:\?| right| today|$)", task)
            city = m.group(1).strip() if m else "unknown"
            return [self._tool_use("get_weather", {"city": city})]
        if any(k in low for k in ("policy", "refund", "docs", "shipping")) and "search_docs" in tool_names:
            return [self._tool_use("search_docs", {"query": task})]
        expr = re.search(r"[\d(][\d\s.+\-*/()x×]*[\d)]", task)
        if expr and "calculator" in tool_names and re.search(r"[+\-*/x×]", expr.group(0)):
            # Deliberately pass "17 x 23" through as-is the first time.
            return [self._tool_use("calculator", {"expression": expr.group(0).strip()})]
        return [{"type": "text", "text": self._answer_from_canned(task)}]

    def _answer_from_canned(self, task: str) -> str:
        for key, answer in _CANNED.items():
            if key in task.lower():
                return answer
        return "I don't know."

    @staticmethod
    def _tool_use(name: str, tool_input: dict[str, Any]) -> dict[str, Any]:
        return {
            "type": "tool_use",
            "id": f"toolu_mock_{uuid.uuid4().hex[:12]}",
            "name": name,
            "input": tool_input,
        }


def build_provider(settings: Settings) -> Provider:
    if settings.resolved_provider() == "anthropic":
        return AnthropicProvider()
    return MockProvider(settings)
