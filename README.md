# LLMOps Platform

A portfolio project for AI-engineer roles. It combines three ideas:

1. **LLMOps**: live monitoring, cost tracking in ₹, and request logging
2. **Agent evals**: score each step of a tool-using agent's run
3. **Auto-routing**: send each query to a small, medium or large Claude model

See [ARCHITECTURE.md](ARCHITECTURE.md) for the design.

## Run it

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m uvicorn app.main:app --port 8000
```

Open http://localhost:8000.

With no API key it runs on the **offline mock provider**, so the dashboard,
routing and evals all work for free. To use real Claude models, set your key
before you start the server:

```powershell
$env:ANTHROPIC_API_KEY = "sk-ant-..."
```

The tiers are Claude Haiku 5.5 (small), Claude Sonnet 5.5 (medium) and
Claude Opus 5.5 (large). You can change them with environment variables (see `.env.example`).

## Run the evals from the command line

```powershell
.venv\Scripts\python -m app.evals.runner --tier small
```

## Tests

```powershell
.venv\Scripts\python -m pytest -q
```

## API

| Method | Path | What it does |
|--------|------|--------------|
| POST | `/api/chat` | `{query, tier: auto\|small\|medium\|large}` → answer, tier, cost |
| POST | `/api/route` | preview the routing decision with its reasons |
| GET  | `/api/metrics?minutes=60` | totals, p95 latency, error and cache rates, cost by tier |
| GET  | `/api/logs?limit=50` | recent request log |
| POST | `/api/evals/run` | `{tier, case_ids?}` → run the agent eval suite |
| GET  | `/api/evals` | stored eval runs with step traces |
