"""Pipeline B backend: Qwen3 4B served locally by Ollama (HTTP API, JSON-schema constrained output)."""
from __future__ import annotations

import time

import httpx

from src.config import OLLAMA_HOST, OLLAMA_MODEL
from src.models.llm_base import LLMResult, parse_json_loose

DEFAULT_OPTIONS = {"temperature": 0.0, "seed": 42, "num_ctx": 16384, "top_p": 0.95, "top_k": 20}


class OllamaLLM:
    backend = "ollama"

    def __init__(self, model: str = OLLAMA_MODEL, host: str = OLLAMA_HOST, options: dict | None = None,
                 think: bool = False, timeout_s: float = 600.0, max_retries: int = 2):
        self.model = model
        self.host = host.rstrip("/")
        self.options = {**DEFAULT_OPTIONS, **(options or {})}
        self.think = think  # extended reasoning disabled: classification/grouping does not need it
        self.timeout_s = timeout_s
        self.max_retries = max_retries

    # ---- availability / metadata ----
    def available(self) -> tuple[bool, str]:
        try:
            r = httpx.get(f"{self.host}/api/tags", timeout=5)
            r.raise_for_status()
            names = [m["name"] for m in r.json().get("models", [])]
            if self.model not in names:
                return False, f"Ollama is running but `{self.model}` is not pulled (have: {names})."
            return True, "ok"
        except Exception as exc:
            return False, f"Ollama not reachable at {self.host}: {exc}"

    def model_info(self) -> dict:
        try:
            r = httpx.get(f"{self.host}/api/tags", timeout=5).json()
            for m in r.get("models", []):
                if m["name"] == self.model:
                    d = m.get("details", {})
                    return {"model": self.model, "digest": m.get("digest", "")[:12], "size_bytes": m.get("size"),
                            "parameter_size": d.get("parameter_size"), "quantization": d.get("quantization_level"),
                            "format": d.get("format")}
        except Exception:
            pass
        return {"model": self.model}

    def settings(self) -> dict:
        return {"backend": "ollama", "model": self.model, "think": self.think, **self.options}

    def load(self) -> float:
        """Force the model into memory; returns load seconds (separate from inference timing)."""
        t0 = time.perf_counter()
        httpx.post(f"{self.host}/api/generate", json={"model": self.model, "prompt": "", "keep_alive": "30m",
                                                      "options": {"num_ctx": self.options["num_ctx"]}},
                   timeout=self.timeout_s)
        return time.perf_counter() - t0

    def unload(self) -> None:
        try:
            httpx.post(f"{self.host}/api/generate", json={"model": self.model, "keep_alive": 0}, timeout=30)
        except Exception:
            pass

    # ---- inference ----
    def complete_json(self, system: str, user: str, schema: dict, max_tokens: int = 4096) -> LLMResult:
        payload = {
            "model": self.model, "stream": False, "think": self.think, "format": schema, "keep_alive": "30m",
            "options": {**self.options, "num_predict": max_tokens},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }
        last_err, attempts, t0 = None, 0, time.perf_counter()
        in_tok = out_tok = 0
        text = ""
        for attempt in range(1, self.max_retries + 2):
            attempts = attempt
            try:
                r = httpx.post(f"{self.host}/api/chat", json=payload, timeout=self.timeout_s)
                r.raise_for_status()
                body = r.json()
                text = body.get("message", {}).get("content", "")
                in_tok += body.get("prompt_eval_count", 0) or 0
                out_tok += body.get("eval_count", 0) or 0
                data = parse_json_loose(text)
                if data is not None:
                    return LLMResult(data, text, in_tok, out_tok, latency_s=time.perf_counter() - t0,
                                     attempts=attempts, meta={"done_reason": body.get("done_reason")})
                last_err = "invalid_json"
            except Exception as exc:
                last_err = f"{type(exc).__name__}: {exc}"
            time.sleep(min(2 * attempt, 6))
        return LLMResult(None, text, in_tok, out_tok, latency_s=time.perf_counter() - t0, error=last_err,
                         attempts=attempts)
