"""Shared interface for generative LLM backends (local Ollama and hosted Claude)."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field


@dataclass
class LLMResult:
    data: dict | None
    raw_text: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    latency_s: float = 0.0
    error: str | None = None
    attempts: int = 1
    meta: dict = field(default_factory=dict)


@dataclass
class UsageLedger:
    """Accumulates calls, tokens, failures, retries across a pipeline run."""
    calls: int = 0
    failed_calls: int = 0
    retries: int = 0
    invalid_outputs: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cost_usd: float = 0.0

    def add(self, r: LLMResult, cost: float = 0.0) -> None:
        self.calls += 1
        self.retries += max(0, r.attempts - 1)
        self.input_tokens += r.input_tokens
        self.output_tokens += r.output_tokens
        self.cache_read_tokens += r.cache_read_tokens
        self.cache_write_tokens += r.cache_write_tokens
        self.cost_usd += cost
        if r.data is None:
            self.failed_calls += 1

    def as_dict(self) -> dict:
        return dict(self.__dict__)


class BudgetExceeded(RuntimeError):
    pass


def parse_json_loose(text: str) -> dict | None:
    """Parse JSON; tolerate code fences or leading prose (local models occasionally add them)."""
    if not text:
        return None
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.M).strip()
    start, end = text.find("{"), text.rfind("}")
    if start >= 0 and end > start:
        try:
            return json.loads(text[start:end + 1])
        except json.JSONDecodeError:
            return None
    return None


SENTIMENT_SCHEMA = {
    "type": "object",
    "properties": {
        "results": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "sentiment_label": {"type": "string", "enum": ["positive", "neutral", "negative"]},
                },
                "required": ["id", "sentiment_label"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["results"],
    "additionalProperties": False,
}

THEME_SCHEMA = {
    "type": "object",
    "properties": {
        "themes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "theme_key": {"type": "string"},
                    "theme_name": {"type": "string"},
                    "theme_description": {"type": "string"},
                    "keywords": {"type": "array", "items": {"type": "string"}},
                    "representative_ids": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["theme_key", "theme_name", "theme_description", "keywords", "representative_ids"],
                "additionalProperties": False,
            },
        },
        "assignments": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"id": {"type": "string"}, "theme_key": {"type": "string"}},
                "required": ["id", "theme_key"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["themes", "assignments"],
    "additionalProperties": False,
}

CONSOLIDATION_SCHEMA = {
    "type": "object",
    "properties": {
        "themes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "theme_id": {"type": "string"},
                    "theme_name": {"type": "string"},
                    "theme_description": {"type": "string"},
                    "keywords": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["theme_id", "theme_name", "theme_description", "keywords"],
                "additionalProperties": False,
            },
        },
        "mapping": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"input_key": {"type": "string"}, "theme_id": {"type": "string"}},
                "required": ["input_key", "theme_id"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["themes", "mapping"],
    "additionalProperties": False,
}

OPPORTUNITY_SCHEMA = {
    "type": "object",
    "properties": {
        "observed_evidence": {"type": "string"},
        "inferred_problem": {"type": "string"},
        "proposed_improvement": {"type": "string"},
        "assumptions": {"type": "array", "items": {"type": "string"}},
        "validation_steps": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["observed_evidence", "inferred_problem", "proposed_improvement", "assumptions",
                 "validation_steps"],
    "additionalProperties": False,
}
