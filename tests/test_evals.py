import pytest

from app.config import TIERS
from app.evals.agent import AgentTrace, run_agent
from app.evals.runner import run_suite
from app.evals.scoring import score_trace
from app.evals.tools import ToolError, calculator


def test_calculator_is_safe():
    assert calculator("(120 + 45) * 2") == "330"
    with pytest.raises(ToolError):
        calculator("__import__('os').system('dir')")
    with pytest.raises(ToolError):
        calculator("17 x 23")


def test_agent_trace_shows_failed_call_then_retry(gateway):
    trace = run_agent(gateway, "What is 17 x 23?", TIERS["small"])
    labels = [(s.label, s.ok) for s in trace.steps]
    assert labels == [
        ("read the task", True),
        ("choose the tool", True),
        ("call the tool", False),
        ("retry with fix", True),
        ("final answer", True),
    ]
    assert "391" in trace.final_answer


def test_suite_runs_and_persists(gateway):
    s = run_suite(gateway, "small")
    assert s["cases"] == 5 and s["pass_rate"] == 1.0
    assert len(gateway.store.recent_eval_runs()) == 5
    agent_logs = [r for r in gateway.store.recent_requests(100) if r["source"] == "agent"]
    assert agent_logs, "agent model calls should be logged by the gateway"


def test_scoring_penalises_wrong_tool_and_answer():
    trace = AgentTrace(task="t", tier="small", final_answer="no idea", turns=1,
                       tool_calls=[{"name": "get_weather", "input": {}, "ok": True}])
    s = score_trace(trace, {"expected_tools": ["calculator"], "answer_contains": ["391"], "max_turns": 3})
    assert not s.passed and s.checks["tool_selection"] == 0 and s.checks["answer"] == 0
