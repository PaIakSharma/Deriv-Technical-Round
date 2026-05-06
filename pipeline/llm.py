"""Thin OpenRouter chat client + structured call logger."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import requests

from .utils import append_jsonl, env, env_float, now_iso, sha256_text


OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"


@dataclass
class LLMResponse:
    text: str
    model: str
    provider: str
    input_tokens: int
    output_tokens: int
    raw: dict
    error: Optional[str] = None


@dataclass
class LLMCallLog:
    stage: str
    page_url: Optional[str]
    language_code: Optional[str]
    timestamp: str
    provider: str
    model: str
    prompt_hash: str
    input_artifacts: list[str]
    output_artifact: str
    estimated_input_tokens: int
    estimated_output_tokens: int

    def to_record(self) -> dict:
        return {
            "stage": self.stage,
            "page_url": self.page_url,
            "language_code": self.language_code,
            "timestamp": self.timestamp,
            "provider": self.provider,
            "model": self.model,
            "prompt_hash": self.prompt_hash,
            "input_artifacts": self.input_artifacts,
            "output_artifact": self.output_artifact,
            "estimated_input_tokens": self.estimated_input_tokens,
            "estimated_output_tokens": self.estimated_output_tokens,
        }


class OpenRouterClient:
    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        site_url: Optional[str] = None,
        site_name: Optional[str] = None,
        log_path: str | Path = "llm_calls.jsonl",
        timeout: int = 90,
    ):
        self.api_key = api_key or env("OPENROUTER_API_KEY")
        self.model = model or env("OPENROUTER_MODEL", "google/gemini-3-flash-preview")
        self.site_url = site_url or env("OPENROUTER_SITE_URL", "https://example.com")
        self.site_name = site_name or env("OPENROUTER_SITE_NAME", "DerivTranslationPipeline")
        self.log_path = Path(log_path)
        self.timeout = timeout
        self.provider = "openrouter"
        self.price_in = env_float("OPENROUTER_PRICE_INPUT_PER_MTOK", 0.30)
        self.price_out = env_float("OPENROUTER_PRICE_OUTPUT_PER_MTOK", 2.50)

    @property
    def configured(self) -> bool:
        return bool(self.api_key)

    def _estimate_tokens(self, text: str) -> int:
        # Cheap, deterministic char-count heuristic (~4 chars/token).
        return max(1, len(text) // 4)

    def chat(
        self,
        messages: list[dict],
        *,
        stage: str,
        page_url: Optional[str] = None,
        language_code: Optional[str] = None,
        input_artifacts: Optional[list[str]] = None,
        output_artifact: str = "",
        temperature: float = 0.2,
        max_tokens: Optional[int] = None,
        response_format: Optional[dict] = None,
    ) -> LLMResponse:
        prompt_text = json.dumps(messages, ensure_ascii=False)
        prompt_hash = sha256_text(prompt_text)
        est_in = self._estimate_tokens(prompt_text)

        if not self.configured:
            err = "OPENROUTER_API_KEY not set"
            self._log(
                stage=stage,
                page_url=page_url,
                language_code=language_code,
                prompt_hash=prompt_hash,
                input_artifacts=input_artifacts or [],
                output_artifact=output_artifact,
                est_in=est_in,
                est_out=0,
            )
            return LLMResponse(text="", model=self.model, provider=self.provider,
                               input_tokens=est_in, output_tokens=0, raw={}, error=err)

        payload: dict = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
        }
        if max_tokens:
            payload["max_tokens"] = max_tokens
        if response_format:
            payload["response_format"] = response_format

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": self.site_url,
            "X-Title": self.site_name,
        }

        text = ""
        in_tok = est_in
        out_tok = 0
        raw: dict = {}
        err: Optional[str] = None

        for attempt in range(3):
            try:
                resp = requests.post(
                    OPENROUTER_URL, headers=headers,
                    data=json.dumps(payload), timeout=self.timeout,
                )
                if resp.status_code >= 500 or resp.status_code == 429:
                    err = f"http {resp.status_code}: {resp.text[:200]}"
                    time.sleep(1 + attempt * 2)
                    continue
                resp.raise_for_status()
                raw = resp.json()
                choice = (raw.get("choices") or [{}])[0]
                msg = choice.get("message") or {}
                text = msg.get("content") or ""
                usage = raw.get("usage") or {}
                in_tok = int(usage.get("prompt_tokens") or est_in)
                out_tok = int(usage.get("completion_tokens") or self._estimate_tokens(text))
                err = None
                break
            except requests.RequestException as exc:
                err = f"{exc.__class__.__name__}: {exc}"
                time.sleep(1 + attempt * 2)
                continue

        self._log(
            stage=stage,
            page_url=page_url,
            language_code=language_code,
            prompt_hash=prompt_hash,
            input_artifacts=input_artifacts or [],
            output_artifact=output_artifact,
            est_in=in_tok,
            est_out=out_tok,
        )

        return LLMResponse(
            text=text,
            model=self.model,
            provider=self.provider,
            input_tokens=in_tok,
            output_tokens=out_tok,
            raw=raw,
            error=err,
        )

    def _log(
        self,
        *,
        stage: str,
        page_url: Optional[str],
        language_code: Optional[str],
        prompt_hash: str,
        input_artifacts: list[str],
        output_artifact: str,
        est_in: int,
        est_out: int,
    ) -> None:
        record = LLMCallLog(
            stage=stage,
            page_url=page_url,
            language_code=language_code,
            timestamp=now_iso(),
            provider=self.provider,
            model=self.model,
            prompt_hash=prompt_hash,
            input_artifacts=input_artifacts,
            output_artifact=output_artifact,
            estimated_input_tokens=est_in,
            estimated_output_tokens=est_out,
        ).to_record()
        append_jsonl(self.log_path, record)

    def estimate_cost_usd(self, input_tokens: int, output_tokens: int) -> float:
        return (input_tokens / 1_000_000.0) * self.price_in + (output_tokens / 1_000_000.0) * self.price_out
