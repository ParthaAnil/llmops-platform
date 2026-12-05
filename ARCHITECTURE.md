# Architecture

One platform built from the three project ideas in the reference images:

| # | Idea from the images | Where it lives |
|---|----------------------|----------------|
| 1 | **LLMOps**: monitoring, cost tracking (₹), logging | `gateway.py`, `store.py`, dashboard |
| 2 | **Agent evals**: "does the agent work correctly?" | `evals/` |
| 3 | **Auto-routing**: send each query to the small, medium or large model | `router.py` |

## Request flow

```
                 ┌──────────────────────────── Dashboard (static/index.html) ───────────────────────────┐
                 │ monitoring · cost tracking · logging · auto-routing playground · agent evals         │
                 └──────────────┬───────────────────────────────┬───────────────────────────────────────┘
                                │ REST (polls every 3s)         │
                         ┌──────▼───────────────────────────────▼──────┐
                         │            FastAPI  (main.py)               │
                         │ /api/chat /api/route /api/metrics /api/logs │
                         │ /api/evals/run /api/evals /api/health       │
                         └──────┬───────────────────────────┬──────────┘
                                │                           │
                     ┌──────────▼─────────┐      ┌──────────▼──────────┐
                     │ Router (router.py) │      │ Eval runner          │
                     │ score query →      │      │ evals/runner.py      │
                     │ small|medium|large │      │  ├ agent.py  (loop)  │
                     └──────────┬─────────┘      │  ├ tools.py  (tools) │
                                │                │  └ scoring.py        │
                                │                └──────────┬───────────┘
                     ┌──────────▼───────────────────────────▼──────────┐
                     │              Gateway  (gateway.py)              │
                     │  cache lookup → provider call → retry w/ backoff│
                     │  → token cost (USD→INR) → log every attempt     │
                     └──────────┬───────────────────────────┬──────────┘
                                │                           │
                  ┌─────────────▼────────────┐   ┌──────────▼──────────┐
                  │ Provider (providers.py)  │   │ Store (store.py)     │
                  │ AnthropicProvider ─────► │   │ SQLite               │
                  │   Claude Haiku 5.5 small │   │  requests  (logs)    │
                  │   Claude Sonnet 5.5 med. │   │  eval_runs (traces)  │
                  │   Claude Opus 5.5  large │   └──────────────────────┘
                  │ MockProvider (offline)   │
                  └──────────────────────────┘
```

## Components

**Router (`app/router.py`)**: rule-based scorer. Reasoning keywords (plan,
architect, design, debug…) add 2 points each, task keywords (explain, write,
code…) add 1, and long prompts, code and several questions add more. A score
of 3 or more goes to **large**, 1 or more to **medium**, anything else to
**small**. Every point is recorded as a reason, so the dashboard can show why.
A caller can force a tier.

**Gateway (`app/gateway.py`)**: the only path to a model. For each call it:
1. checks the TTL response cache (identical single-turn chats);
2. calls the provider, retrying transient errors (429, 5xx, network) with exponential backoff;
3. prices the tokens with the tier's per-million rates, converted to ₹ with `USD_TO_INR`;
4. writes one log row per call: `ok`, `retry_ok`, `cache_hit` or `error`.

**Providers (`app/providers.py`)**
- `AnthropicProvider` calls Claude through the official `anthropic` SDK, with
  `output_config.effort` set per tier (low/medium/high). The medium and large
  tiers turn on server-side refusal fallbacks (`fallbacks: "default"`).
- `MockProvider` runs offline with deterministic answers. On purpose, it sends
  one bad tool call so the eval trace shows a retry.

**Store (`app/store.py`)**: SQLite with two tables. `requests` holds every
model call (latency, tokens, cost, status, route reason). `eval_runs` holds
each case's score and its step-by-step trace as JSON. `metrics()` computes the
request count, average and p95 latency, error rate, cache hit rate, and cost
per tier.

**Agent evals (`app/evals/`)**
- `agent.py`: a hand-written tool-use loop on the Messages API, so every step
  can be recorded: *read the task → choose the tool → call the tool → retry
  with fix → final answer*.
- `tools.py`: deterministic tools (a safe AST calculator, weather, a docs
  search) with strict JSON schemas.
- `scoring.py`: weighted score. Tool selection 30%, tool success 20%, answer
  correctness 40%, efficiency 10%. A case passes at ≥ 80% with a correct answer.
- `cases.json`: the eval set. Add a case to grow coverage.

## Data model

```
requests(id, ts, source[chat|agent], tier, model, status, attempts,
         latency_ms, input_tokens, output_tokens, cost_usd,
         route_reason, prompt, error)

eval_runs(id, ts, batch_id, case_id, task, tier, score, passed,
          steps JSON, final_answer)
```

## Folder layout

```
llmops-platform/
├── app/
│   ├── main.py          FastAPI app + REST endpoints
│   ├── config.py        model tiers, prices, settings (env vars)
│   ├── router.py        auto-routing
│   ├── gateway.py       cache, retries, cost, logging
│   ├── providers.py     Claude + offline mock
│   ├── store.py         SQLite logs, metrics, eval runs
│   ├── evals/
│   │   ├── agent.py     traced tool-use agent loop
│   │   ├── tools.py     calculator, weather, docs search
│   │   ├── scoring.py   weighted step scoring
│   │   ├── runner.py    suite runner + CLI
│   │   └── cases.json   eval cases
│   └── static/index.html  dashboard
└── tests/               router, gateway, evals, API tests
```

## Ideas for extending it

- Replace the keyword router with a classifier call to the small model, then
  measure routing accuracy with its own eval set.
- Use an LLM judge in `scoring.py` for open-ended answers.
- Export logs to OpenTelemetry, or move from SQLite to Postgres.
- Add budget alerts when spend in ₹ passes a daily limit.
