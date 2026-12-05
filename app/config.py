"""Central configuration: model tiers, prices and runtime settings.

Every value can be overridden with an environment variable (see .env.example).
"""
from __future__ import annotations

import os
from dataclasses import dataclass


def _env(name: str, default: str) -> str:
    return os.getenv(name, default)


@dataclass(frozen=True)
class ModelTier:
    """One rung of the auto-routing ladder (small -> medium -> large)."""

    name: str
    model: str
    effort: str                 # output_config.effort sent to the API
    input_usd_per_mtok: float   # price per 1M input tokens
    output_usd_per_mtok: float  # price per 1M output tokens
    refusal_fallback: bool      # use server-side refusal fallbacks for this model
    label: str

    def cost_usd(self, input_tokens: int, output_tokens: int) -> float:
        return (
            input_tokens * self.input_usd_per_mtok
            + output_tokens * self.output_usd_per_mtok
        ) / 1_000_000


# Prices are Anthropic first-party list prices per 1M tokens.
# Haiku 5.5's price applies to prompts up to 100K tokens.
TIERS: dict[str, ModelTier] = {
    "small": ModelTier(
        name="small",
        model=_env("SMALL_MODEL", "claude-haiku-5-5"),
        effort="low",
        input_usd_per_mtok=0.10,
        output_usd_per_mtok=0.50,
        refusal_fallback=False,  # Haiku has no server-side fallback
        label="cheap · fast",
    ),
    "medium": ModelTier(
        name="medium",
        model=_env("MEDIUM_MODEL", "claude-sonnet-5-5"),
        effort="medium",
        input_usd_per_mtok=2.00,
        output_usd_per_mtok=10.00,
        refusal_fallback=True,
        label="balanced",
    ),
    "large": ModelTier(
        name="large",
        model=_env("LARGE_MODEL", "claude-opus-5-5"),
        effort="high",
        input_usd_per_mtok=4.00,
        output_usd_per_mtok=20.00,
        refusal_fallback=True,
        label="powerful",
    ),
}


@dataclass(frozen=True)
class Settings:
    # "anthropic" calls the real API, "mock" runs fully offline,
    # "auto" picks anthropic when ANTHROPIC_API_KEY is set.
    provider: str = _env("LLM_PROVIDER", "auto")
    db_path: str = _env("DB_PATH", "llmops.db")
    usd_to_inr: float = float(_env("USD_TO_INR", "88.0"))  # set to today's rate
    cache_ttl_seconds: int = int(_env("CACHE_TTL_SECONDS", "300"))
    max_retries: int = int(_env("MAX_RETRIES", "2"))
    max_tokens: int = int(_env("MAX_TOKENS", "16000"))
    mock_latency_scale: float = float(_env("MOCK_LATENCY_SCALE", "1.0"))
    mock_failure_rate: float = float(_env("MOCK_FAILURE_RATE", "0.05"))

    def resolved_provider(self) -> str:
        if self.provider != "auto":
            return self.provider
        return "anthropic" if os.getenv("ANTHROPIC_API_KEY") else "mock"


def load_settings() -> Settings:
    return Settings()
