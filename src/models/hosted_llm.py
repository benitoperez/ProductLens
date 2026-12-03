"""Pipeline C backend: Claude Sonnet via the Anthropic Messages API.

- Model id comes from PRODUCTLENS_CLAUDE_MODEL (default verified 2026-12-03: claude-sonnet-5-5).
- Structured output via output_config.format (JSON schema).
- Thinking: Sonnet 5.5 rejects {"type": "disabled"}; {"type": "between_tools"} turns reasoning
  off for tool-free calls, which is what a classification task needs. Effort "low".
- Every call goes through a SpendGuard that estimates cost BEFORE sending and records
  the actual billed usage AFTER. This is an application-level guardrail, not a provider cap.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field

from src.config import CLAUDE_MODEL, CLAUDE_PRICING, API_SPEND_LIMIT
from src.models.llm_base import BudgetExceeded, LLMResult, parse_json_loose


def price_for(model: str, pricing: dict | None = None) -> dict:
    pricing = pricing or CLAUDE_PRICING
    if model in pricing:
        return pricing[model]
    raise KeyError(f"No pricing configured for {model}; add it in Research Studio or src/config.py")


def cost_usd(model: str, input_tokens: int, output_tokens: int, cache_read: int = 0, cache_write: int = 0,
             pricing: dict | None = None) -> float:
    p = price_for(model, pricing)
    return (input_tokens * p["input"] + output_tokens * p["output"] + cache_read * p.get("cache_read", 0)
            + cache_write * p.get("cache_write", 0)) / 1_000_000


def estimate_tokens(text: str) -> int:
    """Conservative pre-call estimate (~3.5 chars/token for English)."""
    return int(len(text) / 3.5) + 20


@dataclass
class SpendGuard:
    limit_usd: float = API_SPEND_LIMIT
    spent_usd: float = 0.0
    blocked_calls: int = 0
    history: list = field(default_factory=list)

    def check(self, est_cost: float) -> None:
        if self.spent_usd + est_cost > self.limit_usd:
            self.blocked_calls += 1
            raise BudgetExceeded(
                f"Hosted spend limit ${self.limit_usd:.2f} would be exceeded "
                f"(spent ${self.spent_usd:.4f} + next call est. ${est_cost:.4f}).")

    def record(self, actual: float) -> None:
        self.spent_usd += actual
        self.history.append(actual)


class ClaudeLLM:
    backend = "anthropic"

    def __init__(self, model: str = CLAUDE_MODEL, api_key: str | None = None, guard: SpendGuard | None = None,
                 effort: str = "low", pricing: dict | None = None, authorized: bool = False):
        self.model = model
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        self.guard = guard or SpendGuard()
        self.effort = effort
        self.pricing = pricing
        self.authorized = authorized  # user must explicitly authorize sending feedback to the provider
        self._client = None

    def available(self) -> tuple[bool, str]:
        if not self.api_key:
            return False, "ANTHROPIC_API_KEY not set (enter it in Research Studio or .env)."
        if not self.authorized:
            return False, "Hosted inference not yet authorized for this session."
        return True, "ok"

    @property
    def client(self):
        if self._client is None:
            import anthropic

            self._client = anthropic.Anthropic(api_key=self.api_key, max_retries=3, timeout=300.0)
        return self._client

    def settings(self) -> dict:
        return {"backend": "anthropic", "model": self.model, "thinking": "between_tools (off)",
                "effort": self.effort, "structured_output": "json_schema", "temperature": "provider default"}

    def model_info(self) -> dict:
        return {"model": self.model, "quantization": "n/a (provider-hosted)", "pricing": price_for(self.model,
                                                                                                    self.pricing)}

    def load(self) -> float:
        return 0.0  # nothing to load locally

    def unload(self) -> None:
        pass

    def complete_json(self, system: str, user: str, schema: dict, max_tokens: int = 4096) -> LLMResult:
        import anthropic

        ok, why = self.available()
        if not ok:
            return LLMResult(None, error=why, attempts=0)
        est = cost_usd(self.model, estimate_tokens(system + user), max_tokens // 2, pricing=self.pricing)
        self.guard.check(est)
        t0 = time.perf_counter()
        attempts, last_err = 0, None
        tot_in = tot_out = tot_cr = tot_cw = 0
        text = ""
        for attempt in range(1, 3):  # one extra attempt for invalid JSON; SDK already retries transport errors
            attempts = attempt
            try:
                resp = self.client.messages.create(
                    model=self.model, max_tokens=max_tokens,
                    system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
                    messages=[{"role": "user", "content": user}],
                    thinking={"type": "between_tools"},
                    output_config={"effort": self.effort, "format": {"type": "json_schema", "schema": schema}},
                )
                u = resp.usage
                i, o = u.input_tokens or 0, u.output_tokens or 0
                cr = getattr(u, "cache_read_input_tokens", 0) or 0
                cw = getattr(u, "cache_creation_input_tokens", 0) or 0
                tot_in, tot_out, tot_cr, tot_cw = tot_in + i, tot_out + o, tot_cr + cr, tot_cw + cw
                self.guard.record(cost_usd(self.model, i, o, cr, cw, self.pricing))
                if resp.stop_reason == "refusal":
                    last_err = "refusal"
                    break
                text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
                data = parse_json_loose(text)
                if data is not None and resp.stop_reason != "max_tokens":
                    return LLMResult(data, text, tot_in, tot_out, tot_cr, tot_cw, time.perf_counter() - t0,
                                     attempts=attempts, meta={"request_id": getattr(resp, "_request_id", None)})
                last_err = "invalid_json" if data is None else "max_tokens"
            except anthropic.RateLimitError as exc:
                last_err = f"rate_limited: {exc.message}"
                time.sleep(10)
            except anthropic.APIStatusError as exc:
                last_err = f"api_error {exc.status_code}: {exc.message}"
                break
            except anthropic.APIConnectionError as exc:
                last_err = f"connection_error: {exc}"
        return LLMResult(None, text, tot_in, tot_out, tot_cr, tot_cw, time.perf_counter() - t0, error=last_err,
                         attempts=attempts)

    def call_cost(self, r: LLMResult) -> float:
        return cost_usd(self.model, r.input_tokens, r.output_tokens, r.cache_read_tokens, r.cache_write_tokens,
                        self.pricing)
