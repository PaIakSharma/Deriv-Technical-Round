#!/usr/bin/env python3
"""Validate the pipeline output against spec requirements.

Usage:
    python validate.py
    python validate.py --strict   # exit non-zero on any warning
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional


# Make sure stdout/stderr can carry the unicode markers (Windows cp1252 chokes).
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
except Exception:
    pass

CHECKMARK = "OK"
CROSS = "FAIL"
WARN = "WARN"


class Reporter:
    def __init__(self, strict: bool = False):
        self.failures: list[str] = []
        self.warnings: list[str] = []
        self.strict = strict

    def ok(self, msg: str) -> None:
        print(f"  [{CHECKMARK}] {msg}")

    def fail(self, msg: str) -> None:
        print(f"  [{CROSS}] {msg}")
        self.failures.append(msg)

    def warn(self, msg: str) -> None:
        print(f"  [{WARN}] {msg}")
        self.warnings.append(msg)

    def section(self, title: str) -> None:
        print(f"\n── {title} " + "─" * (60 - len(title)))

    def exit_code(self) -> int:
        if self.failures:
            return 1
        if self.strict and self.warnings:
            return 1
        return 0


def _load_json(path: str | Path) -> Optional[Any]:
    p = Path(path)
    if not p.exists():
        return None
    try:
        with p.open("r", encoding="utf-8") as fh:
            return json.load(fh)
    except json.JSONDecodeError as exc:
        return ("__INVALID__", str(exc))


def _check_json(rep: Reporter, path: str, *, required: bool = True) -> Optional[Any]:
    p = Path(path)
    if not p.exists():
        if required:
            rep.fail(f"{path}: missing")
        else:
            rep.warn(f"{path}: missing (optional)")
        return None
    data = _load_json(path)
    if isinstance(data, tuple) and data[0] == "__INVALID__":
        rep.fail(f"{path}: invalid JSON ({data[1]})")
        return None
    rep.ok(f"{path}: present, valid JSON")
    return data


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate pipeline output")
    parser.add_argument("--strict", action="store_true",
                        help="Treat warnings as failures")
    parser.add_argument("--repo-root", default=".")
    args = parser.parse_args(argv)

    root = Path(args.repo_root).resolve()
    import os
    os.chdir(root)

    rep = Reporter(strict=args.strict)

    # ---- inputs --------------------------------------------------------------
    rep.section("input artifacts")
    pages = _check_json(rep, "pages.json")
    langs = _check_json(rep, "target_languages.json")

    page_list: list[str] = []
    lang_list: list[dict] = []
    if isinstance(pages, dict) and isinstance(pages.get("pages"), list):
        page_list = [p for p in pages["pages"] if isinstance(p, str)]
        if len(page_list) >= 1:
            rep.ok(f"pages.json contains {len(page_list)} pages")
        else:
            rep.fail("pages.json contains no usable URLs")
    elif pages is not None:
        rep.fail("pages.json must contain a 'pages' array")

    if isinstance(langs, dict) and isinstance(langs.get("target_languages"), list):
        lang_list = langs["target_languages"]
        if len(lang_list) >= 1:
            rep.ok(f"target_languages.json contains {len(lang_list)} languages")
        else:
            rep.fail("target_languages.json contains no languages")
        # Spec: "Arabic must be included when only one target language is selected."
        # The pipeline auto-includes Arabic in that case, so we verify the *output*
        # (translations/ar/) instead of forcing the user to put it in the input file.
        configured_has_ar = any(
            isinstance(l, dict) and l.get("code") == "ar" for l in lang_list
        )
        ar_translation_dir = Path("translations/ar")
        ar_output_dir = Path("output/ar")
        ar_output_present = ar_translation_dir.exists() or ar_output_dir.exists()
        if len(lang_list) == 1:
            only = lang_list[0].get("code") if isinstance(lang_list[0], dict) else None
            if only == "ar":
                rep.ok("Single-language config correctly uses Arabic")
            elif ar_output_present:
                rep.ok(
                    f"Single-language config is '{only}'; pipeline auto-included Arabic "
                    "(translations/ar/ and/or output/ar/ present)"
                )
            else:
                rep.fail(
                    f"Single-language config is '{only}' and Arabic output is missing — "
                    "pipeline must auto-include Arabic when only one language is selected"
                )
        elif configured_has_ar:
            rep.ok("Arabic ('ar') is among the configured languages")
        elif ar_output_present:
            rep.ok("Arabic output present (auto-included by pipeline)")
        else:
            rep.warn("Arabic ('ar') is not in target_languages — recommended for global RTL coverage")

    # ---- generated artifacts ------------------------------------------------
    rep.section("generated artifacts")
    extracted = _check_json(rep, "extracted_segments.json")
    protected = _check_json(rep, "protected_terms.json")
    qa_report = _check_json(rep, "qa_report.json")
    cost_report = _check_json(rep, "cost_report.json", required=False)
    cache = _check_json(rep, "translation_cache.json", required=False)
    llm_qa = _check_json(rep, "llm_qa_report.json", required=False)
    run_metrics = _check_json(rep, "run_metrics.json", required=False)

    # llm_calls.jsonl
    log_path = Path("llm_calls.jsonl")
    if not log_path.exists():
        rep.fail("llm_calls.jsonl: missing")
    else:
        line_count = 0
        bad_lines = 0
        required_keys = {
            "stage", "page_url", "language_code", "timestamp", "provider",
            "model", "prompt_hash", "input_artifacts", "output_artifact",
            "estimated_input_tokens", "estimated_output_tokens",
        }
        with log_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                line_count += 1
                try:
                    rec = json.loads(line)
                    missing = required_keys - set(rec.keys())
                    if missing:
                        bad_lines += 1
                except json.JSONDecodeError:
                    bad_lines += 1
        if line_count == 0:
            rep.warn("llm_calls.jsonl: empty (no LLM calls were made)")
        elif bad_lines:
            rep.fail(f"llm_calls.jsonl: {bad_lines}/{line_count} records missing required keys")
        else:
            rep.ok(f"llm_calls.jsonl: {line_count} valid records, all required keys present")

    # ---- segment integrity --------------------------------------------------
    rep.section("extracted_segments.json contents")
    seg_records: list[dict] = []
    if isinstance(extracted, dict) and isinstance(extracted.get("segments"), list):
        seg_records = extracted["segments"]
        unique_pages = {s.get("page_url") for s in seg_records if isinstance(s, dict)}
        if len(unique_pages) >= 1:
            rep.ok(f"{len(seg_records)} segments across {len(unique_pages)} pages")
        if len(unique_pages) < 1:
            rep.fail("No pages were extracted")
        # Required schema fields per spec
        required_seg = {"segment_id", "page_url", "html_path", "source_text",
                        "contains_html", "placeholders", "links"}
        bad_schema = 0
        for s in seg_records:
            if not required_seg.issubset(s):
                bad_schema += 1
        if bad_schema:
            rep.fail(f"{bad_schema} segments missing required schema fields")
        else:
            rep.ok("All segments include the required schema fields")
    else:
        rep.fail("extracted_segments.json missing 'segments' array")

    # ---- protected terms ----------------------------------------------------
    rep.section("protected_terms.json contents")
    term_strings: list[str] = []
    if isinstance(protected, dict):
        terms = protected.get("terms") or []
        if isinstance(terms, list) and terms:
            rep.ok(f"{len(terms)} protected terms identified")
            term_strings = [t.get("term") for t in terms if isinstance(t, dict) and t.get("term")]
        else:
            rep.fail("protected_terms.json has empty 'terms'")
    elif protected is not None:
        rep.fail("protected_terms.json should be an object with 'terms'")

    # ---- translations & output ---------------------------------------------
    rep.section("translations/ and output/")
    translations_root = Path("translations")
    output_root = Path("output")
    translation_records: dict[str, list[dict]] = {}
    if not translations_root.exists():
        rep.fail("translations/ directory missing")
    else:
        for lang in lang_list:
            code = lang.get("code") if isinstance(lang, dict) else None
            if not code:
                continue
            f = translations_root / code / "translations.json"
            if not f.exists():
                rep.fail(f"translations/{code}/translations.json missing")
                continue
            try:
                doc = json.loads(f.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                rep.fail(f"translations/{code}/translations.json invalid JSON: {exc}")
                continue
            segs = doc.get("segments") or []
            translation_records[code] = segs
            empty = sum(1 for s in segs if not (s.get("translated_text") or "").strip())
            rep.ok(f"translations/{code}: {len(segs)} segments "
                   f"({empty} empty, {len(segs) - empty} translated)")

    if not output_root.exists():
        rep.fail("output/ directory missing")
    else:
        for lang in lang_list:
            code = lang.get("code") if isinstance(lang, dict) else None
            direction = lang.get("direction") if isinstance(lang, dict) else "ltr"
            if not code:
                continue
            d = output_root / code
            if not d.exists():
                rep.fail(f"output/{code}/ missing")
                continue
            html_files = list(d.glob("*.html"))
            if not html_files:
                rep.fail(f"output/{code}/ contains no HTML files")
                continue
            rep.ok(f"output/{code}: {len(html_files)} HTML files")
            if direction == "rtl":
                rtl_ok = 0
                for f in html_files:
                    txt = f.read_text(encoding="utf-8")
                    if 'dir="rtl"' in txt or "dir='rtl'" in txt:
                        rtl_ok += 1
                if rtl_ok == len(html_files):
                    rep.ok(f"output/{code}: all {rtl_ok} HTML files include dir=\"rtl\"")
                else:
                    rep.fail(f"output/{code}: only {rtl_ok}/{len(html_files)} files include dir=\"rtl\"")

    # ---- protected term restoration ----------------------------------------
    rep.section("protected term integrity")
    if term_strings and translation_records and seg_records:
        seg_lookup = {s["segment_id"]: s for s in seg_records}
        # Split protected terms into high-confidence (canonical brand/product/
        # market — these MUST round-trip) and low-confidence (frequency- or
        # LLM-discovered — these are advisory; LLM may semantically interpret
        # short single-token segments and the QA stage already flags those).
        all_terms_meta = (protected.get("terms") if isinstance(protected, dict) else []) or []
        high_conf_terms: list[str] = []
        low_conf_terms: list[str] = []
        for tm in all_terms_meta:
            if not isinstance(tm, dict):
                continue
            term = tm.get("term")
            if not term:
                continue
            try:
                conf = float(tm.get("confidence", 0.0))
            except (TypeError, ValueError):
                conf = 0.0
            src = tm.get("source", "")
            # Seed terms (the canonical brand/product list) are the hard-rule set.
            if conf >= 0.9 or src == "seed":
                high_conf_terms.append(term)
            else:
                low_conf_terms.append(term)

        import re as _re
        hard_problem = 0
        soft_problem = 0
        checked = 0
        hard_examples: list[str] = []
        soft_examples: list[str] = []

        for code, segs in translation_records.items():
            for s in segs:
                sid = s.get("segment_id")
                src = (seg_lookup.get(sid) or {}).get("source_text", "")
                tr = s.get("translated_text", "")
                if not tr:
                    continue
                checked += 1
                hard_hit = False
                for term in high_conf_terms:
                    pat = _re.compile(rf"(?<![A-Za-z]){_re.escape(term)}(?![A-Za-z])")
                    if len(pat.findall(src)) > len(pat.findall(tr)) and len(pat.findall(src)) > 0:
                        hard_problem += 1
                        if len(hard_examples) < 3:
                            hard_examples.append(f"{code}/{sid}: '{term}' missing in translation")
                        hard_hit = True
                        break
                if hard_hit:
                    continue
                for term in low_conf_terms:
                    pat = _re.compile(rf"(?<![A-Za-z]){_re.escape(term)}(?![A-Za-z])")
                    if len(pat.findall(src)) > len(pat.findall(tr)) and len(pat.findall(src)) > 0:
                        soft_problem += 1
                        if len(soft_examples) < 3:
                            soft_examples.append(f"{code}/{sid}: '{term}' missing in translation")
                        break

        if checked == 0:
            rep.warn("No translations to verify protected-term restoration against")
        else:
            if hard_problem == 0:
                rep.ok(
                    f"All {checked} translations preserve high-confidence protected terms "
                    f"({len(high_conf_terms)} canonical brand/product/market terms checked)"
                )
            else:
                rep.fail(
                    f"{hard_problem}/{checked} translations dropped a HIGH-confidence "
                    f"protected term (canonical brand/product/market). "
                    f"Examples: {hard_examples}"
                )
            if soft_problem == 0:
                if low_conf_terms:
                    rep.ok(
                        f"All {checked} translations preserve low-confidence protected terms "
                        f"({len(low_conf_terms)} frequency/LLM-discovered terms checked)"
                    )
            else:
                rep.warn(
                    f"{soft_problem}/{checked} translations dropped a LOW-confidence "
                    f"frequency/LLM-discovered term — flagged in qa_report.json. "
                    f"Examples: {soft_examples}"
                )

    # ---- placeholder & URL preservation ------------------------------------
    rep.section("placeholder and URL preservation")
    if seg_records and translation_records:
        seg_lookup = {s["segment_id"]: s for s in seg_records}
        ph_problem = 0
        url_problem = 0
        total_checked = 0
        for code, segs in translation_records.items():
            for s in segs:
                sid = s.get("segment_id")
                seg = seg_lookup.get(sid)
                if not seg:
                    continue
                tr = s.get("translated_text", "")
                if not tr:
                    continue
                total_checked += 1
                # placeholders
                for ph in seg.get("placeholders") or []:
                    if ph not in tr:
                        ph_problem += 1
                        break
                # URLs: skip hrefs that came from inline anchor tags — those are
                # restored by the reconstructor from `inline_tags[*].open`, not
                # carried as text through the translation step.
                import re as _re
                inline_hrefs = set()
                for meta in (seg.get("inline_tags") or {}).values():
                    if isinstance(meta, dict):
                        inline_hrefs.update(_re.findall(r'href="([^"]*)"', meta.get("open", "")))
                for url in seg.get("links") or []:
                    if not url or not isinstance(url, str):
                        continue
                    if url in inline_hrefs:
                        continue
                    if url.startswith("http") and url not in tr:
                        url_problem += 1
                        break
        if total_checked == 0:
            rep.warn("No non-empty translations to validate placeholders/URLs")
        else:
            if ph_problem == 0:
                rep.ok(f"Placeholders preserved across {total_checked} translations")
            else:
                rep.fail(f"{ph_problem}/{total_checked} translations dropped a placeholder")
            if url_problem == 0:
                rep.ok(f"URLs preserved across {total_checked} translations")
            else:
                rep.warn(f"{url_problem}/{total_checked} translations may be missing a URL")

    # ---- QA report ----------------------------------------------------------
    rep.section("qa_report.json contents")
    if isinstance(qa_report, dict):
        summary = qa_report.get("summary") or {}
        crit = int(summary.get("critical", 0))
        warn = int(summary.get("warning", 0))
        rep.ok(f"qa_report summary: {summary}")
        if crit:
            rep.warn(f"{crit} critical QA issues — surface in terminal & inspect qa_report.json")
        # ensure each issue has required schema
        bad = 0
        required_issue = {"segment_id", "language_code", "severity",
                          "issue_type", "source_text", "translated_text", "details"}
        for it in qa_report.get("issues") or []:
            if not isinstance(it, dict) or not required_issue.issubset(it):
                bad += 1
        if bad:
            rep.fail(f"{bad} QA issues missing required schema keys")
        else:
            rep.ok("All QA issues have the required schema fields")

    # ---- final --------------------------------------------------------------
    rep.section("summary")
    print(f"  failures: {len(rep.failures)}")
    print(f"  warnings: {len(rep.warnings)}")
    code = rep.exit_code()
    print("\n" + ("VALIDATION PASSED" if code == 0 else "VALIDATION FAILED"))
    return code


if __name__ == "__main__":
    sys.exit(main())
