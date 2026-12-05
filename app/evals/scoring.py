"""Score an agent trace against an eval case.

Score = weighted sum of four checks, each in [0, 1]:
  tool_selection 0.30  - used exactly the expected tools (no missing, no extra)
  tool_success   0.20  - every expected tool eventually ran without error
  answer         0.40  - final answer contains every expected string
  efficiency     0.10  - finished within the case's turn budget
A case passes when score >= 0.8 and the answer check passed.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .agent import AgentTrace

WEIGHTS = {"tool_selection": 0.30, "tool_success": 0.20, "answer": 0.40, "efficiency": 0.10}
PASS_SCORE = 0.8


@dataclass
class EvalScore:
    score: float
    passed: bool
    checks: dict[str, float]


def score_trace(trace: AgentTrace, case: dict[str, Any]) -> EvalScore:
    expected_tools = set(case.get("expected_tools", []))
    used = {c["name"] for c in trace.tool_calls}
    succeeded = {c["name"] for c in trace.tool_calls if c["ok"]}

    if expected_tools or used:
        union = expected_tools | used
        tool_selection = len(expected_tools & used) / len(union)
    else:
        tool_selection = 1.0  # correctly used no tools

    tool_success = (
        len(expected_tools & succeeded) / len(expected_tools) if expected_tools else 1.0
    )

    answer = trace.final_answer.lower()
    needles = [s.lower() for s in case.get("answer_contains", [])]
    answer_ok = 1.0 if needles and all(n in answer for n in needles) else 0.0

    efficiency = 1.0 if trace.turns <= case.get("max_turns", 4) else 0.0

    checks = {
        "tool_selection": round(tool_selection, 3),
        "tool_success": round(tool_success, 3),
        "answer": answer_ok,
        "efficiency": efficiency,
    }
    score = round(sum(WEIGHTS[k] * v for k, v in checks.items()), 3)
    return EvalScore(score=score, passed=score >= PASS_SCORE and answer_ok == 1.0, checks=checks)
