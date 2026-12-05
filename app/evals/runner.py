"""Run the eval suite. CLI: python -m app.evals.runner --tier small"""
from __future__ import annotations

import argparse
import json
import sys
import uuid
from pathlib import Path
from typing import Any

from ..config import TIERS
from ..gateway import Gateway
from .agent import run_agent
from .scoring import score_trace

CASES_PATH = Path(__file__).with_name("cases.json")


def load_cases(path: Path = CASES_PATH) -> list[dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))


def run_suite(gateway: Gateway, tier: str = "small", case_ids: list[str] | None = None) -> dict[str, Any]:
    model_tier = TIERS[tier]
    batch_id = uuid.uuid4().hex[:8]
    results = []
    for case in load_cases():
        if case_ids and case["id"] not in case_ids:
            continue
        try:
            trace = run_agent(gateway, case["task"], model_tier)
        except RuntimeError as e:  # model call failed after all retries
            results.append({"case_id": case["id"], "task": case["task"], "score": 0.0,
                            "passed": False, "checks": {}, "steps": [],
                            "final_answer": "", "error": str(e)})
            continue
        s = score_trace(trace, case)
        steps = [vars(st) for st in trace.steps]
        gateway.store.save_eval_run(batch_id, case["id"], case["task"], tier,
                                    s.score, s.passed, steps, trace.final_answer)
        results.append({"case_id": case["id"], "task": case["task"], "score": s.score,
                        "passed": s.passed, "checks": s.checks, "steps": steps,
                        "final_answer": trace.final_answer, "turns": trace.turns})
    n = len(results) or 1
    return {
        "batch_id": batch_id,
        "tier": tier,
        "model": model_tier.model,
        "cases": len(results),
        "pass_rate": sum(r["passed"] for r in results) / n,
        "avg_score": sum(r["score"] for r in results) / n,
        "results": results,
    }


def main() -> None:
    from ..main import build_gateway

    p = argparse.ArgumentParser(description="Run agent evals")
    p.add_argument("--tier", default="small", choices=list(TIERS))
    p.add_argument("--case", action="append", help="run only this case id (repeatable)")
    args = p.parse_args()
    sys.stdout.reconfigure(errors="replace")  # e.g. "₹" on a cp1252 console

    summary = run_suite(build_gateway(), args.tier, args.case)
    for r in summary["results"]:
        mark = "PASS" if r["passed"] else "FAIL"
        print(f"[{mark}] {r['case_id']:<20} score={r['score']:.2f}")
        for st in r["steps"]:
            # ASCII marks: the Windows console may not encode check-mark glyphs.
            print(f"    [{'ok' if st['ok'] else 'X '}] {st['label']:<16} {st['detail'][:70]}")
    print(f"\n{summary['model']}: pass rate {summary['pass_rate']:.0%}, "
          f"avg score {summary['avg_score']:.0%}")


if __name__ == "__main__":
    main()
