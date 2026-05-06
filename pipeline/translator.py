"""Translate prepared segments into target languages."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from .cache import TranslationCache
from .config import Language
from .llm import OpenRouterClient
from .terms import protect_text, restore_text, stripped_orphan_tokens
from .utils import ensure_dir, now_iso, write_json


@dataclass
class TranslationResult:
    segment_id: str
    language_code: str
    source_text: str
    translated_text: str
    protected_terms_restored: bool
    qa_status: str
    cached: bool
    input_tokens: int
    output_tokens: int
    error: Optional[str] = None


_SYSTEM_PROMPT_TEMPLATE = """You are a senior localisation translator working on the Deriv online-trading website.

Translate the user's text into __LANG_NAME__ (__LANG_CODE__). Direction: __DIRECTION__.

ABSOLUTE RULES:
1. Preserve every inline placeholder verbatim, including <g1>, </g1>, <g2>, </g2>, <x1/>, etc.
   The text inside <gN>...</gN> MUST be translated, but the tags themselves must stay exactly the same.
2. Preserve every protected-term token verbatim, e.g. ⟦PT1⟧, ⟦PT2⟧, ⟦PT3⟧. These tokens are OPAQUE
   IDENTIFIERS — they are NOT words and have NO meaning you can translate. Treat them like
   immutable opcodes. Copy each ⟦PT_n⟧ token character-for-character into the output, in the same
   relative position. Do not translate, drop, reorder, expand, replace, summarise, infer the
   meaning of, or change the punctuation around a protected token.
3. If the entire input is just one ⟦PT_n⟧ token (with optional surrounding HTML/inline tags),
   output the exact same string unchanged.
4. Preserve placeholder syntax exactly: {{var}}, {0}, %s, %(name)s, ${var}, $VAR.
5. Preserve URLs and any href values inside the inline tags exactly.
6. Keep the original tone — concise, professional, retail-finance focused.
7. Return ONLY the translated text, no preamble, no explanation, no surrounding quotes.
8. If the input is just a single brand/product name with no other words, output it unchanged.
9. For Arabic, write natural right-to-left Arabic. Do NOT add explicit RTL control characters; the
   wrapping HTML container already declares dir="rtl".
"""


def _build_system_prompt(language: Language) -> str:
    return (
        _SYSTEM_PROMPT_TEMPLATE
        .replace("__LANG_NAME__", language.name)
        .replace("__LANG_CODE__", language.code)
        .replace("__DIRECTION__", language.direction)
    )


@dataclass
class _PreparedSegment:
    segment_id: str
    source_text: str
    protected_text: str
    pt_mapping: dict[str, str]


def prepare_segment(segment: dict, terms: list[str]) -> _PreparedSegment:
    source = segment["source_text"]
    protected, mapping = protect_text(source, terms)
    return _PreparedSegment(
        segment_id=segment["segment_id"],
        source_text=source,
        protected_text=protected,
        pt_mapping=mapping,
    )


def translate_segment(
    prep: _PreparedSegment,
    language: Language,
    client: OpenRouterClient,
    cache: TranslationCache,
    term_version_hash: str,
    page_url: Optional[str],
    output_artifact: str,
) -> TranslationResult:
    cache_key = cache.make_key(prep.source_text, language.code, term_version_hash)
    cached = cache.get(cache_key)
    if cached is not None:
        return TranslationResult(
            segment_id=prep.segment_id,
            language_code=language.code,
            source_text=prep.source_text,
            translated_text=cached["translated_text"],
            protected_terms_restored=True,
            qa_status="pending",
            cached=True,
            input_tokens=int(cached.get("input_tokens", 0)),
            output_tokens=int(cached.get("output_tokens", 0)),
        )

    system = _build_system_prompt(language)
    resp = client.chat(
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": prep.protected_text},
        ],
        stage="translation",
        page_url=page_url,
        language_code=language.code,
        input_artifacts=["extracted_segments.json", "protected_terms.json"],
        output_artifact=output_artifact,
        temperature=0.2,
    )

    translated_protected = (resp.text or "").strip()
    # Some models like to wrap in code fences or quotes
    translated_protected = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", translated_protected, flags=re.S)
    translated_protected = translated_protected.strip().strip('"').strip("'")

    if resp.error and not translated_protected:
        return TranslationResult(
            segment_id=prep.segment_id,
            language_code=language.code,
            source_text=prep.source_text,
            translated_text="",
            protected_terms_restored=False,
            qa_status="failed",
            cached=False,
            input_tokens=resp.input_tokens,
            output_tokens=resp.output_tokens,
            error=resp.error,
        )

    restored = restore_text(translated_protected, prep.pt_mapping)
    orphans = stripped_orphan_tokens(restored)
    protected_terms_restored = len(orphans) == 0

    cache.put(
        cache_key,
        source_text=prep.source_text,
        language_code=language.code,
        translated_text=restored,
        term_version_hash=term_version_hash,
        input_tokens=resp.input_tokens,
        output_tokens=resp.output_tokens,
    )

    return TranslationResult(
        segment_id=prep.segment_id,
        language_code=language.code,
        source_text=prep.source_text,
        translated_text=restored,
        protected_terms_restored=protected_terms_restored,
        qa_status="pending",
        cached=False,
        input_tokens=resp.input_tokens,
        output_tokens=resp.output_tokens,
        error=None if protected_terms_restored else "orphan_protected_tokens",
    )


def write_language_translations(
    language: Language,
    results: list[TranslationResult],
    out_dir: str | Path = "translations",
) -> str:
    target = ensure_dir(Path(out_dir) / language.code)
    payload = {
        "language_code": language.code,
        "language_name": language.name,
        "direction": language.direction,
        "generated_at": now_iso(),
        "segments": [
            {
                "segment_id": r.segment_id,
                "language_code": r.language_code,
                "source_text": r.source_text,
                "translated_text": r.translated_text,
                "protected_terms_restored": r.protected_terms_restored,
                "qa_status": r.qa_status,
                "cached": r.cached,
                "input_tokens": r.input_tokens,
                "output_tokens": r.output_tokens,
                "error": r.error,
            }
            for r in results
        ],
    }
    path = target / "translations.json"
    write_json(path, payload)
    return str(path)
