"""Settings read from the environment (and app/.env if present)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

APP_DIR = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Prices:
    """Estimated USD per 1M tokens."""

    input_per_m: float
    cached_input_per_m: float
    output_per_m: float


@dataclass(frozen=True)
class Settings:
    tokenrouter_api_key: str
    tokenrouter_base_url: str
    model: str
    sentry_dsn: str
    sentry_environment: str
    sentry_release: str
    prices: Prices


def _float(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    return float(raw) if raw else default


def load_settings() -> Settings:
    load_dotenv(APP_DIR / ".env")
    return Settings(
        tokenrouter_api_key=os.getenv("TOKENROUTER_API_KEY", "").strip(),
        tokenrouter_base_url=os.getenv(
            "TOKENROUTER_BASE_URL", "https://api.tokenrouter.com/v1"
        ).strip(),
        model=os.getenv(
            "AGENT_MODEL", "deepseek/deepseek-v4.1-flash-1017-free"
        ).strip(),
        sentry_dsn=os.getenv("SENTRY_DSN", "").strip(),
        sentry_environment=os.getenv("SENTRY_ENVIRONMENT", "dev").strip(),
        sentry_release=os.getenv("SENTRY_RELEASE", "trace-agent@v1").strip(),
        prices=Prices(
            input_per_m=_float("PRICE_INPUT_PER_M", 0.075),
            cached_input_per_m=_float("PRICE_CACHED_INPUT_PER_M", 0.0015),
            output_per_m=_float("PRICE_OUTPUT_PER_M", 0.30),
        ),
    )
