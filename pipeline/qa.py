"""Deterministic and LLM-assisted QA checks."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

from bs4 import BeautifulSoup

from .config import Language
from .llm import OpenRouterClient
from .terms import stripped_orphan_tokens
from .utils import find_placeholders, find_urls, write_json


CRITICAL = "critical"
WARNING = "warning"
INFO = "info"


@dataclass
class QAIssue:
    segment_id: str
    language_code: str
    severity: str
    issue_type: str
    source_text: str
    translated_text: str
    details: str

    def to_dict(self) -> dict:
        return {
            "segment_id": self.segment_id,
            "language_code": self.language_code,
            "severity": self.severity,
            "issue_type": self.issue_type,
            "source_text": self.source_text,
            "translated_text": self.translated_text,
            "details": self.details,
        }


_GTAG_RE = re.compile(r"<g(\d+)>|</g(\d+)>|<x(\d+)/>")


def _inline_tag_set(text: str) -> set[str]:
    out: set[str] = set()
    for m in _GTAG_RE.finditer(text):
        if m.group(1):
            out.add(f"<g{m.group(1)}>")
        if m.group(2):
            out.add(f"</g{m.group(2)}>")
        if m.group(3):
            out.add(f"<x{m.group(3)}/>")
    return out


def _is_arabic(s: str) -> bool:
    return bool(re.search(r"[؀-ۿݐ-ݿ]", s))


def _looks_translated_for_lang(source: str, translated: str, lang_code: str) -> bool:
    """Best-effort check: did the model actually produce target-language text?"""
    if not translated.strip():
        return False
    if translated.strip() == source.strip():
        return False
    if lang_code == "ar":
        # require at least one Arabic codepoint when source has letters
        if re.search(r"[A-Za-z]", source) and not _is_arabic(translated):
            return False
    return True


def _placeholder_set(s: str) -> set[str]:
    return set(find_placeholders(s))


def _url_set(s: str) -> set[str]:
    return set(find_urls(s))


def run_deterministic_qa(
    segments_by_id: dict[str, dict],
    translations_per_lang: dict[str, list[dict]],
    languages: list[Language],
    output_html_paths: dict[str, list[str]],
) -> list[QAIssue]:
    issues: list[QAIssue] = []
    lang_dir: dict[str, str] = {l.code: l.direction for l in languages}

    for lang_code, items in translations_per_lang.items():
        for tr in items:
            seg_id = tr["segment_id"]
            seg = segments_by_id.get(seg_id)
            if seg is None:
                issues.append(QAIssue(
                    segment_id=seg_id, language_code=lang_code,
                    severity=CRITICAL, issue_type="missing_segment",
                    source_text="", translated_text=tr.get("translated_text", ""),
                    details="Translation refers to a segment_id not in extracted_segments.json",
                ))
                continue

            source = seg["source_text"]
            translated = tr.get("translated_text", "")

            # 1) Empty translation
            if not translated.strip():
                issues.append(QAIssue(
                    segment_id=seg_id, language_code=lang_code,
                    severity=CRITICAL, issue_type="empty_translation",
                    source_text=source, translated_text=translated,
                    details="Translation is empty or whitespace only.",
                ))
                continue

            # 2) Untranslated (translated == source) — except very short brand-only segments
            if translated.strip() == source.strip():
                # If segment is just protected terms, it's allowed
                stripped = source
                for t in seg.get("source_text_protected_terms", []):
                    stripped = stripped.replace(t, "")
                if re.search(r"[A-Za-z]{3,}", source):
                    issues.append(QAIssue(
                        segment_id=seg_id, language_code=lang_code,
                        severity=WARNING, issue_type="untranslated",
                        source_text=source, translated_text=translated,
                        details="Translated text is identical to source.",
                    ))

            # 3) Per-language language check
            if not _looks_translated_for_lang(source, translated, lang_code):
                issues.append(QAIssue(
                    segment_id=seg_id, language_code=lang_code,
                    severity=WARNING, issue_type="wrong_language",
                    source_text=source, translated_text=translated,
                    details=f"Output does not appear to be in '{lang_code}'.",
                ))

            # 4) Placeholder corruption
            src_ph = _placeholder_set(source)
            tr_ph = _placeholder_set(translated)
            if src_ph != tr_ph:
                issues.append(QAIssue(
                    segment_id=seg_id, language_code=lang_code,
                    severity=CRITICAL, issue_type="placeholder_mismatch",
                    source_text=source, translated_text=translated,
                    details=f"Source placeholders {sorted(src_ph)} != translated {sorted(tr_ph)}.",
                ))

            # 5) Inline tag corruption (tokens in protected text vs final translated)
            # We compare expected inline tokens (g/x) by looking at inline_tags map
            inline_map = seg.get("inline_tags") or {}
            if inline_map:
                expected_open: set[str] = set()
                expected_close: set[str] = set()
                expected_self: set[str] = set()
                for tok, meta in inline_map.items():
                    if meta.get("self_closing"):
                        expected_self.add(f"<{tok}/>")
                    else:
                        expected_open.add(f"<{tok}>")
                        expected_close.add(f"</{tok}>")
                # Note: at this stage `translated` has already had inline tokens
                # restored to real HTML by translator.py; tokens aren't expected
                # in the final translated_text. But the qa-status info: count
                # inline tags by name.
                final_tags_open = set(re.findall(r"<([a-z]+)\b", translated))
                src_tags_open = {meta["tag"] for meta in inline_map.values()}
                missing = src_tags_open - final_tags_open
                if missing and any(t not in {"br", "wbr"} for t in missing):
                    issues.append(QAIssue(
                        segment_id=seg_id, language_code=lang_code,
                        severity=WARNING, issue_type="inline_tag_missing",
                        source_text=source, translated_text=translated,
                        details=f"Expected inline tags missing: {sorted(missing)}",
                    ))

            # 6) URL preservation. Only check URLs that appear free-form in the
            # body text. URLs inside inline anchor tags (`<a href="...">`) are
            # stored in `inline_tags[*].open` and restored verbatim by the
            # reconstructor — checking them at this stage is a false positive
            # because the translated_text still has `<gN>` tokens, not the
            # final href attribute.
            inline_hrefs = {
                href
                for meta in inline_map.values()
                for href in re.findall(r'href="([^"]*)"', meta.get("open", ""))
            }
            src_urls = _url_set(source) - inline_hrefs
            tr_urls = _url_set(translated) | set(re.findall(r'href="([^"]*)"', translated))
            missing_urls = {u for u in src_urls if u and u not in tr_urls}
            if missing_urls:
                issues.append(QAIssue(
                    segment_id=seg_id, language_code=lang_code,
                    severity=CRITICAL, issue_type="url_missing",
                    source_text=source, translated_text=translated,
                    details=f"URLs missing in translation: {sorted(missing_urls)}",
                ))

            # 7) Orphan protected tokens
            orphans = stripped_orphan_tokens(translated)
            if orphans:
                issues.append(QAIssue(
                    segment_id=seg_id, language_code=lang_code,
                    severity=CRITICAL, issue_type="protected_token_unrestored",
                    source_text=source, translated_text=translated,
                    details=f"Orphan protected-term tokens in output: {orphans}",
                ))

            # 8) Protected terms changed/missing — checked via translation flag
            if tr.get("protected_terms_restored") is False:
                issues.append(QAIssue(
                    segment_id=seg_id, language_code=lang_code,
                    severity=CRITICAL, issue_type="protected_term_corrupted",
                    source_text=source, translated_text=translated,
                    details="Translator flagged protected terms as not fully restored.",
                ))

    # 9) RTL / lang attribute checks on output HTML
    for lang_code, paths in output_html_paths.items():
        direction = lang_dir.get(lang_code, "ltr")
        for path in paths:
            try:
                html = Path(path).read_text(encoding="utf-8")
            except OSError as exc:
                issues.append(QAIssue(
                    segment_id="(file)", language_code=lang_code,
                    severity=CRITICAL, issue_type="output_unreadable",
                    source_text="", translated_text="",
                    details=f"Could not read {path}: {exc}",
                ))
                continue
            soup = BeautifulSoup(html, "lxml")
            html_tag = soup.find("html")
            if html_tag is None:
                issues.append(QAIssue(
                    segment_id="(file)", language_code=lang_code,
                    severity=CRITICAL, issue_type="missing_html_tag",
                    source_text="", translated_text="",
                    details=f"Output {path} has no <html> tag.",
                ))
                continue
            actual_dir = (html_tag.get("dir") or "").lower()
            actual_lang = (html_tag.get("lang") or "").lower()
            if direction == "rtl" and actual_dir != "rtl":
                issues.append(QAIssue(
                    segment_id="(file)", language_code=lang_code,
                    severity=CRITICAL, issue_type="rtl_missing",
                    source_text="", translated_text="",
                    details=f"Arabic output requires <html dir=\"rtl\">; got dir='{actual_dir}' in {path}.",
                ))
            if actual_lang != lang_code:
                issues.append(QAIssue(
                    segment_id="(file)", language_code=lang_code,
                    severity=WARNING, issue_type="lang_mismatch",
                    source_text="", translated_text="",
                    details=f"<html lang='{actual_lang}'> expected '{lang_code}' in {path}.",
                ))
            # Cheap broken-HTML probe — count opens vs closes for common tags
            for tag_name in ("p", "ul", "li", "h1", "h2", "h3", "main", "header", "footer"):
                opens = len(re.findall(rf"<{tag_name}\b[^>]*>", html, flags=re.I))
                closes = len(re.findall(rf"</{tag_name}>", html, flags=re.I))
                if opens and abs(opens - closes) > opens // 2 + 1:
                    issues.append(QAIssue(
                        segment_id="(file)", language_code=lang_code,
                        severity=WARNING, issue_type="possible_broken_markup",
                        source_text="", translated_text="",
                        details=f"<{tag_name}> open/close mismatch in {path}: {opens} opens, {closes} closes.",
                    ))

    return issues


def write_qa_report(issues: list[QAIssue], path: str | Path = "qa_report.json") -> None:
    by_severity = {CRITICAL: 0, WARNING: 0, INFO: 0}
    for i in issues:
        by_severity[i.severity] = by_severity.get(i.severity, 0) + 1
    write_json(path, {
        "summary": {
            "total_issues": len(issues),
            "critical": by_severity.get(CRITICAL, 0),
            "warning": by_severity.get(WARNING, 0),
            "info": by_severity.get(INFO, 0),
        },
        "issues": [i.to_dict() for i in issues],
    })


def print_critical_issues(issues: list[QAIssue], limit: int = 25) -> None:
    crits = [i for i in issues if i.severity == CRITICAL]
    if not crits:
        print("[qa] no critical issues found")
        return
    print(f"[qa] CRITICAL issues: {len(crits)}")
    for i in crits[:limit]:
        line = (
            f"  - [{i.language_code}] {i.issue_type} ({i.segment_id}): {i.details}"
        )
        print(line)
    if len(crits) > limit:
        print(f"  ... and {len(crits) - limit} more (see qa_report.json)")


# ---- LLM-assisted QA (stretch) --------------------------------------------

LLM_QA_SYSTEM = """You review localised marketing copy for the Deriv online-trading site.

For the given source and translation in {language_name} ({language_code}), check:
- grammar
- fluency
- tone (concise, professional, retail-finance)
- cultural appropriateness
- meaning preservation

Return strict JSON:
{{
  "issues": [
    {{"severity":"critical|warning|info","issue_type":"string",
      "details":"string","suggested_correction":"string"}}
  ]
}}
If perfect, return {{"issues":[]}}. Output ONLY JSON.
"""


def run_llm_qa(
    segments_by_id: dict[str, dict],
    translations_per_lang: dict[str, list[dict]],
    languages: list[Language],
    client: OpenRouterClient,
    sample_per_lang: int = 8,
    output_path: str | Path = "llm_qa_report.json",
) -> dict:
    issues: list[dict] = []
    if not client.configured:
        write_json(output_path, {"summary": {"total_issues": 0, "skipped": "client not configured"}, "issues": []})
        return {"summary": {"total_issues": 0, "skipped": "client not configured"}, "issues": []}

    for lang in languages:
        items = translations_per_lang.get(lang.code, [])
        # Sample up to N segments — pick the longest, where errors are most likely
        sampled = sorted(items, key=lambda x: -len(x.get("source_text", "")))[:sample_per_lang]
        for tr in sampled:
            seg = segments_by_id.get(tr["segment_id"])
            if seg is None or not tr.get("translated_text"):
                continue
            system = LLM_QA_SYSTEM.format(language_name=lang.name, language_code=lang.code)
            user = (
                f"SOURCE:\n{seg['source_text']}\n\n"
                f"TRANSLATION:\n{tr['translated_text']}"
            )
            resp = client.chat(
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                stage="llm_qa",
                page_url=seg.get("page_url"),
                language_code=lang.code,
                input_artifacts=["extracted_segments.json", f"translations/{lang.code}/translations.json"],
                output_artifact=str(output_path),
                temperature=0.0,
                response_format={"type": "json_object"},
            )
            if resp.error or not resp.text:
                continue
            raw = resp.text.strip()
            raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.S)
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError:
                continue
            for it in parsed.get("issues") or []:
                if not isinstance(it, dict):
                    continue
                issues.append({
                    "segment_id": tr["segment_id"],
                    "language_code": lang.code,
                    "severity": str(it.get("severity", "info")).lower(),
                    "issue_type": str(it.get("issue_type", "llm_review")),
                    "source_text": seg["source_text"],
                    "translated_text": tr["translated_text"],
                    "details": str(it.get("details", "")),
                    "suggested_correction": str(it.get("suggested_correction", "")),
                })

    summary = {
        "total_issues": len(issues),
        "critical": sum(1 for i in issues if i["severity"] == "critical"),
        "warning": sum(1 for i in issues if i["severity"] == "warning"),
        "info": sum(1 for i in issues if i["severity"] == "info"),
    }
    payload = {"summary": summary, "issues": issues}
    write_json(output_path, payload)
    return payload
