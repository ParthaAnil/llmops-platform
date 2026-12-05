"""A small tool-using agent whose every step is recorded for evaluation.

The loop is written by hand on the Messages API (not a hosted agent) so the
harness can see and score each step: read task -> choose tool -> call tool
-> retry with fix -> final answer.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from ..config import ModelTier
from ..gateway import Gateway
from .tools import TOOL_SCHEMAS, ToolError, run_tool

SYSTEM = (
    "You are a precise assistant. Use the provided tools when a task needs "
    "calculation, weather or company policy; answer directly otherwise. "
    "If a tool returns an error, fix the input and call it again. "
    "Finish with a short final answer."
)


@dataclass
class Step:
    kind: str        # read_task | choose_tool | call_tool | retry | final_answer
    label: str
    ok: bool
    detail: str = ""


@dataclass
class AgentTrace:
    task: str
    tier: str
    steps: list[Step] = field(default_factory=list)
    final_answer: str = ""
    turns: int = 0
    tool_calls: list[dict[str, Any]] = field(default_factory=list)  # {name, input, ok}
    stop_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def run_agent(gateway: Gateway, task: str, tier: ModelTier, max_turns: int = 6) -> AgentTrace:
    trace = AgentTrace(task=task, tier=tier.name)
    trace.steps.append(Step("read_task", "read the task", ok=bool(task.strip()), detail=task[:120]))

    messages: list[dict[str, Any]] = [{"role": "user", "content": task}]
    failed_tools: set[str] = set()

    for _ in range(max_turns):
        trace.turns += 1
        comp, _, _ = gateway.complete(
            tier, messages, system=SYSTEM, tools=TOOL_SCHEMAS,
            source="agent", route_reason="agent eval",
        )
        trace.stop_reason = comp.stop_reason
        # Replay the assistant turn unchanged (keeps thinking/tool_use blocks valid).
        messages.append({"role": "assistant", "content": comp.content})

        if comp.stop_reason != "tool_use" or not comp.tool_calls:
            ok = comp.stop_reason == "end_turn" and bool(comp.text.strip())
            trace.final_answer = comp.text
            trace.steps.append(Step("final_answer", "final answer", ok=ok,
                                    detail=comp.text[:200] or comp.stop_reason))
            return trace

        results = []
        for call in comp.tool_calls:
            is_retry = call.name in failed_tools
            if not is_retry:
                trace.steps.append(Step("choose_tool", "choose the tool", ok=True,
                                        detail=f"{call.name}({call.input})"))
            try:
                output, ok = run_tool(call.name, call.input), True
            except ToolError as e:
                output, ok = str(e), False
                failed_tools.add(call.name)
            trace.tool_calls.append({"name": call.name, "input": call.input, "ok": ok})
            if is_retry:
                trace.steps.append(Step("retry", "retry with fix", ok=ok,
                                        detail=f"{call.input} -> {output}"))
                if ok:
                    failed_tools.discard(call.name)
            else:
                trace.steps.append(Step("call_tool", "call the tool", ok=ok,
                                        detail=f"{call.input} -> {output}"))
            block: dict[str, Any] = {"type": "tool_result", "tool_use_id": call.id, "content": output}
            if not ok:
                block["is_error"] = True
            results.append(block)
        # All tool results for one assistant turn go back in a single user message.
        messages.append({"role": "user", "content": results})

    trace.steps.append(Step("final_answer", "final answer", ok=False,
                            detail=f"no answer after {max_turns} turns"))
    return trace
