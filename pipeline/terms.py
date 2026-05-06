"""Identify protected terms (brand, product, market, platform names).

Strategy: rule-based seed set + frequency analysis + LLM-assisted refinement.
The output is a deterministic list with versioned hash, so the cache key for
translations changes when the protected list changes.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable, Optional

from .llm import OpenRouterClient
from .utils import sha256_text, write_json


# Seed list — likely protected for any Deriv-style trading site.
SEED_TERMS: list[str] = [
    "Deriv",
    "Deriv Bot",
    "Deriv MT5",
    "Deriv X",
    "DTrader",
    "DBot",
    "SmartTrader",
    "MetaTrader 5",
    "MetaTrader",
    "MT5",
    "Forex",
    "FX",
    "Synthetic Indices",
    "Synthetics",
    "Crash",
    "Boom",
    "Multipliers",
    "Accumulators",
    "Vanilla Options",
    "Turbo Options",
    "CFDs",
    "CFD",
    "ETFs",
    "Cryptocurrencies",
    "Bitcoin",
    "Ethereum",
    "USD",
    "EUR",
    "GBP",
    "JPY",
    "EUR/USD",
    "GBP/USD",
    "USD/JPY",
]


@dataclass
class ProtectedTerm:
    term: str
    category: str       # 'brand' | 'product' | 'market' | 'platform' | 'symbol' | 'other'
    confidence: float   # 0..1
    source: str         # 'seed' | 'frequency' | 'llm'

    def to_dict(self) -> dict:
        return asdict(self)


_CAP_PHRASE_RE = re.compile(r"\b([A-Z][A-Za-z0-9]+(?:[ -][A-Z][A-Za-z0-9]+){0,3})\b")
_SYMBOL_RE = re.compile(r"\b[A-Z]{3}/[A-Z]{3}\b|\b[A-Z]{2,5}\b")


def _frequency_candidates(corpus: str, min_count: int = 2) -> list[str]:
    """Pick title-cased multiword phrases that appear at least `min_count` times."""
    counts: dict[str, int] = {}
    for m in _CAP_PHRASE_RE.findall(corpus):
        if len(m) < 3:
            continue
        # skip start-of-sentence single words (too noisy)
        if " " not in m and len(m) < 4:
            continue
        counts[m] = counts.get(m, 0) + 1
    return [t for t, c in sorted(counts.items(), key=lambda x: -x[1]) if c >= min_count]


def _llm_refine(
    candidates: list[str],
    sample_text: str,
    client: OpenRouterClient,
    output_artifact: str,
) -> list[ProtectedTerm]:
    """Ask the model to label which candidates should be left untranslated."""
    if not client.configured or not candidates:
        return []

    prompt = (
        "You are a localisation engineer for the Deriv online-trading site.\n"
        "From the candidate list, pick ONLY terms that must NOT be translated "
        "across languages because they are brand names, product names, trading "
        "platform names, financial-market names, or trading-symbol names.\n"
        "Return strict JSON: an array of objects with fields "
        "{term, category, confidence}. category ∈ "
        "{brand, product, platform, market, symbol, other}. confidence ∈ 0..1.\n"
        "Do NOT invent terms outside the candidate list. Do NOT include common "
        "English words. Output JSON only."
    )
    user = (
        "Sample page text (truncated):\n```\n"
        + sample_text[:2500]
        + "\n```\n\nCandidate terms:\n"
        + "\n".join(f"- {c}" for c in candidates[:120])
    )

    resp = client.chat(
        messages=[
            {"role": "system", "content": prompt},
            {"role": "user", "content": user},
        ],
        stage="protected_terms_identification",
        page_url=None,
        language_code=None,
        input_artifacts=["extracted_segments.json"],
        output_artifact=output_artifact,
        temperature=0.0,
        response_format={"type": "json_object"},
    )

    if resp.error or not resp.text:
        return []
    out: list[ProtectedTerm] = []
    raw = resp.text.strip()
    # Some models wrap JSON in fenced blocks
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.S)
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return []
    items = parsed if isinstance(parsed, list) else parsed.get("terms") or parsed.get("items") or []
    for item in items:
        if not isinstance(item, dict):
            continue
        term = str(item.get("term", "")).strip()
        if not term or len(term) < 2:
            continue
        category = str(item.get("category", "other")).strip().lower() or "other"
        try:
            confidence = float(item.get("confidence", 0.6))
        except (TypeError, ValueError):
            confidence = 0.6
        confidence = max(0.0, min(1.0, confidence))
        out.append(ProtectedTerm(term=term, category=category, confidence=confidence, source="llm"))
    return out


def identify_protected_terms(
    extracted_segments: list[dict],
    client: Optional[OpenRouterClient] = None,
    output_path: str | Path = "protected_terms.json",
) -> dict:
    """Assemble the canonical protected_terms.json artifact."""
    corpus = "\n".join(s.get("source_text", "") for s in extracted_segments)
    seen: dict[str, ProtectedTerm] = {}

    for term in SEED_TERMS:
        if re.search(rf"\b{re.escape(term)}\b", corpus, flags=re.I):
            cat = (
                "platform" if any(k in term for k in ("MT5", "Bot", "Trader", "MetaTrader")) else
                "market" if term in {"Forex", "FX", "Synthetic Indices", "Synthetics", "Crash", "Boom",
                                     "CFDs", "CFD", "ETFs", "Cryptocurrencies"} else
                "product" if term in {"Multipliers", "Accumulators", "Vanilla Options", "Turbo Options"} else
                "brand" if term.startswith("Deriv") or term in {"SmartTrader"} else
                "symbol"
            )
            seen[term] = ProtectedTerm(term=term, category=cat, confidence=0.95, source="seed")

    freq_candidates = _frequency_candidates(corpus, min_count=2)
    # Add high-confidence frequency hits that weren't already covered
    for term in freq_candidates:
        if term in seen:
            continue
        if any(t.lower() == term.lower() for t in seen):
            continue
        # Heuristic: brand/product if it contains known root words
        if re.search(r"Deriv|MT5|Bot|Trader|MetaTrader|SmartTrader", term):
            seen[term] = ProtectedTerm(term=term, category="brand", confidence=0.8, source="frequency")

    llm_added: list[ProtectedTerm] = []
    if client is not None and client.configured:
        candidate_pool = freq_candidates + [t for t in SEED_TERMS if t not in seen]
        candidate_pool = list(dict.fromkeys(candidate_pool))  # dedupe, preserve order
        if candidate_pool:
            llm_added = _llm_refine(
                candidate_pool, corpus, client, output_artifact=str(output_path)
            )
            for t in llm_added:
                key = t.term
                if key not in seen:
                    seen[key] = t

    terms_sorted = sorted(seen.values(), key=lambda t: (-len(t.term), t.term.lower()))
    payload = {
        "version": 1,
        "term_count": len(terms_sorted),
        "terms": [t.to_dict() for t in terms_sorted],
        "version_hash": sha256_text("|".join(t.term for t in terms_sorted))[:16],
    }
    write_json(output_path, payload)
    return payload


# ---- protection / restoration helpers --------------------------------------

_PROTECTED_TOKEN_RE = re.compile(r"⟦PT\d+⟧")


def protect_text(text: str, terms: list[str]) -> tuple[str, dict[str, str]]:
    """Replace protected-term occurrences with stable tokens.

    Longest terms are matched first so multi-word terms aren't clobbered
    by single-word substrings.
    """
    if not text or not terms:
        return text, {}
    sorted_terms = sorted(set(terms), key=lambda t: (-len(t), t))
    mapping: dict[str, str] = {}
    counter = {"n": 0}

    def repl_for(match_str: str) -> str:
        counter["n"] += 1
        token = f"⟦PT{counter['n']}⟧"
        mapping[token] = match_str
        return token

    out = text
    for term in sorted_terms:
        if not term.strip():
            continue
        pattern = re.compile(rf"(?<![A-Za-z]){re.escape(term)}(?![A-Za-z])")
        out = pattern.sub(lambda m: repl_for(m.group(0)), out)
    return out, mapping


def restore_text(text: str, mapping: dict[str, str]) -> str:
    if not mapping:
        return text
    out = text
    for token, original in mapping.items():
        out = out.replace(token, original)
    # Belt-and-braces: if model produced a translated form of a protected
    # term anyway, we accept the restoration via mapping. Any leftover tokens
    # would mean the model dropped them — caller should QA.
    return out


def stripped_orphan_tokens(text: str) -> list[str]:
    return _PROTECTED_TOKEN_RE.findall(text)
