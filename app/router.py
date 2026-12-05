"""Auto-routing: choose the cheapest model tier that can handle a query.

A transparent rule-based scorer: every point it adds is recorded as a
reason, so the dashboard can show *why* a query went to a given model.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .config import TIERS, ModelTier

# Signals that a query needs deep reasoning.
LARGE_HINTS = (
    "architect", "design", "plan", "strategy", "prove",
    "refactor", "debug", "root cause", "trade-off", "tradeoff", "optimi",
    "step by step", "multi-step", "migrat", "system",
)
# Signals of moderate work: writing, code, explanation.
MEDIUM_HINTS = (
    "explain", "compare", "summar", "write", "code", "function", "translate",
    "review", "why", "how does", "difference",
)

LARGE_THRESHOLD = 3
MEDIUM_THRESHOLD = 1


@dataclass
class RouteDecision:
    tier: ModelTier
    score: int
    reasons: list[str] = field(default_factory=list)
    overridden: bool = False

    @property
    def reason(self) -> str:
        return "; ".join(self.reasons) or "short, simple query"


def _hits(hints: tuple[str, ...], text: str) -> list[str]:
    # Match at a word start, so "plan" hits "planning" but not "explanation".
    return [h for h in hints if re.search(r"\b" + re.escape(h), text)]


def score_query(query: str) -> tuple[int, list[str]]:
    q = query.lower()
    score, reasons = 0, []

    large = _hits(LARGE_HINTS, q)
    if large:
        pts = min(4, 2 * len(large))
        score += pts
        reasons.append(f"+{pts} reasoning keywords: {', '.join(large)}")

    medium = _hits(MEDIUM_HINTS, q)
    if medium:
        pts = min(2, len(medium))
        score += pts
        reasons.append(f"+{pts} task keywords: {', '.join(medium)}")

    words = len(query.split())
    if words > 200:
        score += 2
        reasons.append(f"+2 long prompt ({words} words)")
    elif words > 60:
        score += 1
        reasons.append(f"+1 medium-length prompt ({words} words)")

    if "```" in query or re.search(r"\bdef |\bclass |=>|;\s*$", query, re.M):
        score += 1
        reasons.append("+1 contains code")

    if query.count("?") > 1:
        score += 1
        reasons.append("+1 several questions")

    return score, reasons


def route(query: str, override: str | None = None) -> RouteDecision:
    """Pick a tier. `override` ('small' | 'medium' | 'large') skips scoring."""
    if override and override != "auto":
        if override not in TIERS:
            raise ValueError(f"unknown tier {override!r}")
        return RouteDecision(TIERS[override], 0, [f"forced to {override}"], overridden=True)

    score, reasons = score_query(query)
    if score >= LARGE_THRESHOLD:
        name = "large"
    elif score >= MEDIUM_THRESHOLD:
        name = "medium"
    else:
        name = "small"
    return RouteDecision(TIERS[name], score, reasons)
