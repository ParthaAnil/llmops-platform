"""FastAPI app: REST API plus the dashboard at http://localhost:8000"""
from __future__ import annotations

from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .config import TIERS, load_settings
from .gateway import Gateway
from .providers import build_provider
from .router import route
from .store import Store

STATIC = Path(__file__).with_name("static")
TierName = Literal["auto", "small", "medium", "large"]


@lru_cache
def build_gateway() -> Gateway:
    settings = load_settings()
    return Gateway(build_provider(settings), Store(settings.db_path), settings)


app = FastAPI(title="LLMOps Platform", version="0.1.0")


class ChatIn(BaseModel):
    query: str = Field(min_length=1, max_length=20_000)
    tier: TierName = "auto"
    system: str | None = None


class RouteIn(BaseModel):
    query: str = Field(min_length=1)


class EvalIn(BaseModel):
    tier: Literal["small", "medium", "large"] = "small"
    case_ids: list[str] | None = None


@app.get("/", include_in_schema=False)
def dashboard() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/api/health")
def health() -> dict:
    gw = build_gateway()
    return {
        "status": "ok",
        "provider": gw.provider.name,
        "tiers": {name: {"model": t.model, "label": t.label} for name, t in TIERS.items()},
        "usd_to_inr": gw.settings.usd_to_inr,
    }


@app.post("/api/chat")
def chat(body: ChatIn) -> dict:
    try:
        result = build_gateway().chat(body.query, body.tier, body.system)
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    return asdict(result)


@app.post("/api/route")
def preview_route(body: RouteIn) -> dict:
    d = route(body.query)
    return {"tier": d.tier.name, "model": d.tier.model, "score": d.score, "reasons": d.reasons}


@app.get("/api/metrics")
def metrics(minutes: int = 60) -> dict:
    gw = build_gateway()
    m = gw.store.metrics(minutes)
    m["cost_inr"] = m["cost_usd"] * gw.settings.usd_to_inr
    return m


@app.get("/api/logs")
def logs(limit: int = 50) -> list[dict]:
    return build_gateway().store.recent_requests(min(limit, 500))


@app.post("/api/evals/run")
def run_evals(body: EvalIn) -> dict:
    from .evals.runner import run_suite

    return run_suite(build_gateway(), body.tier, body.case_ids)


@app.get("/api/evals")
def eval_history(limit: int = 50) -> list[dict]:
    return build_gateway().store.recent_eval_runs(min(limit, 500))
