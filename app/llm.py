"""Gemini wrapper: structured (JSON-schema) outputs + per-request cost/latency accounting."""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from datetime import date
from typing import TypeVar

from google import genai
from google.genai import types
from pydantic import BaseModel


def _load_dotenv(path: str = os.path.join(os.path.dirname(__file__), "..", ".env")) -> None:
    """Minimal .env loader (utf-8-sig tolerates a BOM). Real env vars win over the file."""
    if not os.path.exists(path):
        return
    for line in open(path, encoding="utf-8-sig"):
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip("'\""))


_load_dotenv()

MODEL = os.getenv("MATCHER_MODEL", "gemini-3.5-flash")
THINKING = os.getenv("MATCHER_THINKING", "low")  # minimal/low/medium/high; low is plenty for extraction / criteria checks

# Gemini API paid-tier list prices, USD per 1M tokens (input, output incl. thinking), text, standard (non-batch).
# Source: https://aistudio.google.com/docs/pricing (checked 2026-12-13). Keyed by the model that *served* the
# call (response.model_version): e.g. "gemini-3.5-flash" is served by gemini-3.6-flash.
# The free tier is not billed, so on a free key this is what the request *would* cost on paid.
_FLASH_PROMO_ENDS = date(2027, 1, 1)
PRICES: dict[str, tuple[float, float]] = {
    "gemini-3.8-flash": (0.75, 3.75) if date.today() < _FLASH_PROMO_ENDS else (1.50, 7.50),
    "gemini-3.6-flash": (0.75, 3.75) if date.today() < _FLASH_PROMO_ENDS else (1.50, 7.50),
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-3.1-flash-lite": (0.25, 1.50),
    "gemini-3-flash-preview": (0.50, 3.00),
    "gemini-2.5-flash-lite": (0.10, 0.40),
}


def price_for(model: str) -> tuple[float, float] | None:
    """(input, output) USD per 1M tokens; LLM_PRICE_INPUT/OUTPUT override the table."""
    if os.getenv("LLM_PRICE_INPUT") and os.getenv("LLM_PRICE_OUTPUT"):
        return float(os.environ["LLM_PRICE_INPUT"]), float(os.environ["LLM_PRICE_OUTPUT"])
    model = model.removeprefix("models/")
    # Exact id, else the longest table key the served version starts with (e.g. dated "-001" suffixes).
    return PRICES.get(model) or next((PRICES[k] for k in sorted(PRICES, key=len, reverse=True)
                                      if model.startswith(k)), None)

T = TypeVar("T", bound=BaseModel)
_client: genai.Client | None = None


def client() -> genai.Client:
    """One client serves both sync calls (client().models) and async calls (client().aio.models)."""
    global _client
    if _client is None:
        key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not key:
            raise RuntimeError("GEMINI_API_KEY is not set (put it in .env or the environment)")
        # Retry rate limits (429) and overload (503) with exponential backoff instead of failing the request.
        retry = types.HttpRetryOptions(attempts=int(os.getenv("LLM_RETRY_ATTEMPTS", "6")), initial_delay=4,
                                       max_delay=60, exp_base=2, http_status_codes=[429, 500, 503, 504])
        _client = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=120_000, retry_options=retry))
    return _client


def config(system: str, schema: type[BaseModel], max_tokens: int, thinking: str = THINKING) -> types.GenerateContentConfig:
    """JSON output constrained to the Pydantic model's schema."""
    return types.GenerateContentConfig(
        system_instruction=system,
        response_mime_type="application/json",
        response_json_schema=schema.model_json_schema(),
        max_output_tokens=max_tokens,
        thinking_config=types.ThinkingConfig(thinking_level=thinking),
    )


class RefusalError(RuntimeError):
    pass


@dataclass
class Usage:
    """Accumulates tokens, cost and timings across all LLM calls in one request."""
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    timings_ms: dict[str, float] = field(default_factory=dict)
    served_by: set[str] = field(default_factory=set)
    _cost: float = 0.0
    _unpriced: set[str] = field(default_factory=set)

    def add(self, resp: types.GenerateContentResponse) -> None:
        """Count one call's tokens and price them by the model that actually served it."""
        u = resp.usage_metadata
        served = resp.model_version or MODEL
        self.calls += 1
        self.served_by.add(served)
        if not u:
            return
        tin = u.prompt_token_count or 0
        tout = (u.candidates_token_count or 0) + (u.thoughts_token_count or 0)  # thinking is billed as output
        self.input_tokens += tin
        self.output_tokens += tout
        price = price_for(served)
        if price is None:
            self._unpriced.add(served)
        else:
            self._cost += (tin * price[0] + tout * price[1]) / 1_000_000

    @property
    def cost_usd(self) -> float | None:
        """Estimated cost at paid-tier list prices, or None if any call ran on a model with no known price."""
        return None if self._unpriced else round(self._cost, 6)

    def time(self, step: str):
        return _Timer(self, step)

    def as_dict(self) -> dict:
        return {
            "model": MODEL,
            "served_by": sorted(self.served_by),
            "llm_calls": self.calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cost_usd": self.cost_usd,
            "cost_note": (f"price unknown for {sorted(self._unpriced)}; set LLM_PRICE_INPUT/LLM_PRICE_OUTPUT (USD per 1M tokens)"
                          if self._unpriced else "estimate at Gemini paid-tier list prices; free-tier keys are not billed"),
            # Wall-clock response time of the whole request, plus per-stage breakdown.
            "response_time_ms": round(self.timings_ms.get("total", 0)),
            "timings_ms": {k: round(v) for k, v in self.timings_ms.items()},
        }


class _Timer:
    def __init__(self, usage: Usage, step: str):
        self.usage, self.step = usage, step

    def __enter__(self):
        self.t0 = time.perf_counter()

    def __exit__(self, *exc):
        self.usage.timings_ms[self.step] = self.usage.timings_ms.get(self.step, 0) + (time.perf_counter() - self.t0) * 1000


async def structured(system: str, user: str, schema: type[T], usage: Usage) -> T:
    """One Gemini call whose output is validated against a Pydantic schema."""
    resp = await client().aio.models.generate_content(
        model=MODEL, contents=user, config=config(system, schema, max_tokens=16000))
    usage.add(resp)
    if not resp.text:
        reason = resp.candidates[0].finish_reason if resp.candidates else resp.prompt_feedback
        raise RefusalError(f"model returned no output ({reason})")
    try:
        return schema.model_validate_json(resp.text)
    except ValueError as e:
        raise RefusalError(f"model output did not match the schema: {e}") from e
