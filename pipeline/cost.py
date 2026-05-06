"""Cost tracking and reporting."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

from .llm import OpenRouterClient
from .utils import write_json


@dataclass
class TokenSpend:
    input_tokens: int = 0
    output_tokens: int = 0

    def add(self, i: int, o: int) -> None:
        self.input_tokens += i
        self.output_tokens += o

    def to_dict(self, client: OpenRouterClient) -> dict:
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.input_tokens + self.output_tokens,
            "estimated_cost_usd": round(
                client.estimate_cost_usd(self.input_tokens, self.output_tokens), 6
            ),
        }


def build_cost_report(
    *,
    client: OpenRouterClient,
    segments_by_id: dict[str, dict],
    translations_per_lang: dict[str, list[dict]],
    cache_hits: int,
    cache_misses: int,
    cache_writes: int,
    cache_strategy: str,
    output_path: str | Path = "cost_report.json",
) -> dict:
    per_page: dict[str, TokenSpend] = defaultdict(TokenSpend)
    per_lang: dict[str, TokenSpend] = defaultdict(TokenSpend)
    per_page_lang: dict[str, dict[str, TokenSpend]] = defaultdict(lambda: defaultdict(TokenSpend))
    total = TokenSpend()

    skipped_by_cache = 0
    fresh_calls = 0

    for lang_code, items in translations_per_lang.items():
        for tr in items:
            seg = segments_by_id.get(tr["segment_id"])
            if seg is None:
                continue
            i = int(tr.get("input_tokens", 0))
            o = int(tr.get("output_tokens", 0))
            page_url = seg.get("page_url", "unknown")
            if tr.get("cached"):
                skipped_by_cache += 1
                # cached entries: zero net cost this run
                continue
            fresh_calls += 1
            per_page[page_url].add(i, o)
            per_lang[lang_code].add(i, o)
            per_page_lang[page_url][lang_code].add(i, o)
            total.add(i, o)

    payload = {
        "model": client.model,
        "provider": client.provider,
        "pricing_usd_per_mtok": {
            "input": client.price_in,
            "output": client.price_out,
        },
        "totals": total.to_dict(client),
        "per_language": {k: v.to_dict(client) for k, v in per_lang.items()},
        "per_page": {k: v.to_dict(client) for k, v in per_page.items()},
        "per_page_per_language": {
            page: {lang: spend.to_dict(client) for lang, spend in langs.items()}
            for page, langs in per_page_lang.items()
        },
        "efficiency": {
            "cache_strategy": cache_strategy,
            "cache_hits_this_run": cache_hits,
            "cache_misses_this_run": cache_misses,
            "cache_total_writes_lifetime": cache_writes,
            "fresh_translation_calls": fresh_calls,
            "segments_skipped_by_cache_this_run": skipped_by_cache,
            "explanation": (
                "Translations are cached by sha256(language_code|term_version_hash|source_text). "
                "On repeat runs (or repeated segments within a run) cached results are reused, "
                "skipping the LLM call entirely. We additionally dedupe identical segments before "
                "translation so a string appearing on multiple pages is translated once per language."
            ),
        },
    }
    write_json(output_path, payload)
    return payload
