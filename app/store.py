"""SQLite storage for request logs and eval runs (the observability backbone)."""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from dataclasses import asdict, dataclass
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS requests (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    ts            REAL    NOT NULL,
    source        TEXT    NOT NULL,   -- chat | agent | eval
    tier          TEXT    NOT NULL,
    model         TEXT    NOT NULL,
    status        TEXT    NOT NULL,   -- ok | retry_ok | cache_hit | error
    attempts      INTEGER NOT NULL,
    latency_ms    REAL    NOT NULL,
    input_tokens  INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL,
    cost_usd      REAL    NOT NULL,
    route_reason  TEXT,
    prompt        TEXT,
    error         TEXT
);
CREATE INDEX IF NOT EXISTS idx_requests_ts ON requests(ts);

CREATE TABLE IF NOT EXISTS eval_runs (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    ts           REAL    NOT NULL,
    batch_id     TEXT    NOT NULL,
    case_id      TEXT    NOT NULL,
    task         TEXT    NOT NULL,
    tier         TEXT    NOT NULL,
    score        REAL    NOT NULL,
    passed       INTEGER NOT NULL,
    steps        TEXT    NOT NULL,   -- JSON list of trace steps
    final_answer TEXT
);
CREATE INDEX IF NOT EXISTS idx_eval_batch ON eval_runs(batch_id);
"""


@dataclass
class RequestLog:
    source: str
    tier: str
    model: str
    status: str
    attempts: int
    latency_ms: float
    input_tokens: int
    output_tokens: int
    cost_usd: float
    route_reason: str = ""
    prompt: str = ""
    error: str = ""
    ts: float = 0.0


class Store:
    def __init__(self, path: str) -> None:
        self._lock = threading.Lock()
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.executescript(SCHEMA)

    # -- requests -----------------------------------------------------------
    def log_request(self, log: RequestLog) -> None:
        row = asdict(log)
        row["ts"] = log.ts or time.time()
        row["prompt"] = (log.prompt or "")[:200]
        cols = ", ".join(row)
        marks = ", ".join(f":{k}" for k in row)
        with self._lock:
            self._db.execute(f"INSERT INTO requests ({cols}) VALUES ({marks})", row)
            self._db.commit()

    def recent_requests(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._db.execute(
                "SELECT * FROM requests ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(r) for r in rows]

    def metrics(self, minutes: int = 60) -> dict[str, Any]:
        since = time.time() - minutes * 60
        with self._lock:
            total = self._db.execute(
                """SELECT COUNT(*) n, COALESCE(SUM(cost_usd),0) cost,
                          COALESCE(AVG(CASE WHEN status!='cache_hit' THEN latency_ms END),0) avg_ms,
                          COALESCE(SUM(input_tokens),0) tin, COALESCE(SUM(output_tokens),0) tout,
                          SUM(status='error') errors, SUM(status='cache_hit') hits,
                          SUM(status='retry_ok') retries
                   FROM requests WHERE ts >= ?""",
                (since,),
            ).fetchone()
            by_tier = self._db.execute(
                """SELECT tier, COUNT(*) n, COALESCE(SUM(cost_usd),0) cost,
                          COALESCE(AVG(latency_ms),0) avg_ms
                   FROM requests WHERE ts >= ? GROUP BY tier""",
                (since,),
            ).fetchall()
            series = self._db.execute(
                """SELECT ts, latency_ms, cost_usd, tier, status FROM requests
                   WHERE ts >= ? ORDER BY ts DESC LIMIT 100""",
                (since,),
            ).fetchall()
            # p95 latency over successful calls
            lat = [
                r[0]
                for r in self._db.execute(
                    "SELECT latency_ms FROM requests WHERE ts >= ? AND status IN ('ok','retry_ok') ORDER BY latency_ms",
                    (since,),
                ).fetchall()
            ]
        p95 = lat[min(len(lat) - 1, int(len(lat) * 0.95))] if lat else 0.0
        n = total["n"] or 0
        return {
            "window_minutes": minutes,
            "requests": n,
            "cost_usd": total["cost"],
            "avg_latency_ms": total["avg_ms"],
            "p95_latency_ms": p95,
            "input_tokens": total["tin"],
            "output_tokens": total["tout"],
            "error_rate": (total["errors"] or 0) / n if n else 0.0,
            "cache_hit_rate": (total["hits"] or 0) / n if n else 0.0,
            "retries": total["retries"] or 0,
            "by_tier": {r["tier"]: dict(r) for r in by_tier},
            "series": [dict(r) for r in reversed(series)],
        }

    # -- evals --------------------------------------------------------------
    def save_eval_run(self, batch_id: str, case_id: str, task: str, tier: str,
                      score: float, passed: bool, steps: list[dict], final_answer: str) -> None:
        with self._lock:
            self._db.execute(
                """INSERT INTO eval_runs (ts, batch_id, case_id, task, tier, score, passed, steps, final_answer)
                   VALUES (?,?,?,?,?,?,?,?,?)""",
                (time.time(), batch_id, case_id, task, tier, score, int(passed),
                 json.dumps(steps), final_answer),
            )
            self._db.commit()

    def recent_eval_runs(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._db.execute(
                "SELECT * FROM eval_runs ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["steps"] = json.loads(d["steps"])
            d["passed"] = bool(d["passed"])
            out.append(d)
        return out
