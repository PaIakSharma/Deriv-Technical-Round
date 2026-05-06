#!/usr/bin/env python3
"""Run the full multilingual translation pipeline.

Stages
------
INIT -> CONFIG_LOADED -> PAGES_FETCHED -> CONTENT_EXTRACTED
     -> PROTECTED_TERMS_IDENTIFIED -> SEGMENTS_PREPARED
     -> SEGMENTS_DEDUPED_OR_CACHE_CHECKED -> TRANSLATION_COMPLETE
     -> HTML_RECONSTRUCTED -> QA_COMPLETE -> COST_REPORT_GENERATED
     -> RESULTS_FINALISED

Each stage advances the state machine in pipeline_state.json. The state machine
refuses out-of-order transitions, so a partial / replayed run still respects
the spec's ordering.

Usage
-----
    python run.py
    python run.py --max-pages 2 --no-llm-qa
    python run.py --reset           # fresh state
    python run.py --pages pages.json --languages target_languages.json

Environment
-----------
    OPENROUTER_API_KEY (required for live translation)
    OPENROUTER_MODEL (defaults to google/gemini-3-flash-preview)
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Optional

# Make sure stdout/stderr can carry the unicode characters we use for banners
# and the ⟦PT⟧ protected-term tokens (Windows console defaults to cp1252).
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
except Exception:
    pass

try:
    from dotenv import load_dotenv  # type: ignore
    load_dotenv()
except ImportError:
    pass

from pipeline.cache import TranslationCache
from pipeline.config import PipelineConfig, load_config
from pipeline.cost import build_cost_report
from pipeline.extractor import extract_segments
from pipeline.fetcher import fetch_pages
from pipeline.llm import OpenRouterClient
from pipeline.metrics import RunMetrics
from pipeline.qa import (print_critical_issues, run_deterministic_qa,
                         run_llm_qa, write_qa_report)
from pipeline.reconstructor import reconstruct_page
from pipeline.stages import StageMachine
from pipeline.terms import identify_protected_terms
from pipeline.translator import prepare_segment, translate_segment
from pipeline.utils import now_iso, read_json, write_json, ensure_dir


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Deriv multilingual translation pipeline")
    p.add_argument("--repo-root", default=".", help="Repo root containing pages.json")
    p.add_argument("--max-pages", type=int, default=None,
                   help="Process only the first N pages (overrides pages.json count)")
    p.add_argument("--max-segments-per-page", type=int, default=None,
                   help="Cap segments per page (default: env MAX_SEGMENTS_PER_PAGE or 80)")
    p.add_argument("--no-llm-qa", action="store_true", help="Skip LLM-assisted QA stage")
    p.add_argument("--reset", action="store_true",
                   help="Reset pipeline state, cache, and llm_calls.jsonl before running")
    return p.parse_args(argv)


def banner(title: str) -> None:
    print(f"\n{'═' * 6}  {title}  {'═' * (60 - len(title))}")


def stage_log(stage: str, msg: str = "") -> None:
    print(f"[{stage:<32}] {msg}")


def write_translation_artifact(language, segments: list[dict], status: str = "in_progress") -> str:
    """Write the per-language translation artifact, including partial progress."""
    ensure_dir(f"translations/{language.code}")
    path = f"translations/{language.code}/translations.json"
    write_json(path, {
        "language_code": language.code,
        "language_name": language.name,
        "direction": language.direction,
        "generated_at": now_iso(),
        "status": status,
        "segment_count": len(segments),
        "segments": segments,
    })
    return path


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    root = Path(args.repo_root).resolve()
    os.chdir(root)

    if args.reset:
        for p in ("pipeline_state.json", "llm_calls.jsonl"):
            try:
                Path(p).unlink()
            except FileNotFoundError:
                pass
        print("[init] reset state and llm_calls.jsonl")

    metrics = RunMetrics()
    sm = StageMachine.load_or_init("pipeline_state.json")

    # ---------------- INIT (already set by StageMachine) ---------------------
    banner("INIT")
    stage_log("INIT", f"current state: {sm.current}")
    if sm.current != "INIT":
        sm.reset()
    print(f"[init] timestamp = {now_iso()}")

    # ---------------- CONFIG_LOADED ------------------------------------------
    banner("CONFIG_LOADED")
    config = load_config(root)
    stage_log("CONFIG_LOADED",
              f"{len(config.pages)} pages, {len(config.languages)} languages "
              f"({', '.join(l.code for l in config.languages)})")
    sm.advance_to("CONFIG_LOADED",
                  f"pages={len(config.pages)}, languages={len(config.languages)}")

    pages = config.pages[: args.max_pages] if args.max_pages else config.pages
    metrics.pages_total = len(pages)
    metrics.languages_total = len(config.languages)

    # ---------------- PAGES_FETCHED ------------------------------------------
    banner("PAGES_FETCHED")
    t0 = time.time()
    fetched = fetch_pages(pages)
    fetch_ms = int((time.time() - t0) * 1000)
    metrics.pages_processed = sum(1 for f in fetched if f.html)
    metrics.pages_failed = sum(1 for f in fetched if not f.html)
    metrics.fetch_latency_ms["total"] = fetch_ms
    for f in fetched:
        tag = "(offline-fixture)" if f.used_offline_fixture else f"({f.bytes_len} bytes)"
        stage_log("PAGES_FETCHED", f"{f.url} -> {f.cache_path} {tag}")
    sm.advance_to("PAGES_FETCHED", f"fetched {len(fetched)} pages in {fetch_ms} ms")

    # ---------------- CONTENT_EXTRACTED --------------------------------------
    banner("CONTENT_EXTRACTED")
    all_segments: list[dict] = []
    annotated_paths: dict[str, str] = {}  # url -> annotated html path
    for f in fetched:
        if not f.html:
            continue
        segs, _annot_html, annot_path = extract_segments(
            f.url, f.html,
            annotated_dir="cache/annotated",
            max_segments=args.max_segments_per_page,
        )
        annotated_paths[f.url] = annot_path
        for s in segs:
            all_segments.append(s.to_public_dict())
        stage_log("CONTENT_EXTRACTED", f"{f.url}: {len(segs)} segments")
    metrics.segments_extracted = len(all_segments)
    write_json("extracted_segments.json", {
        "generated_at": now_iso(),
        "page_count": len({s['page_url'] for s in all_segments}),
        "segment_count": len(all_segments),
        "segments": all_segments,
    })
    sm.advance_to("CONTENT_EXTRACTED", f"{len(all_segments)} segments across {len(annotated_paths)} pages")

    if not all_segments:
        print("[error] no translatable segments extracted; aborting")
        metrics.write()
        return 2

    # ---------------- PROTECTED_TERMS_IDENTIFIED -----------------------------
    banner("PROTECTED_TERMS_IDENTIFIED")
    client = OpenRouterClient(log_path="llm_calls.jsonl")
    if not client.configured:
        print("[warn] OPENROUTER_API_KEY not set — translation calls will be skipped, "
              "but the pipeline will still produce all artifacts (with empty translations).")
    pt_payload = identify_protected_terms(
        all_segments, client=client, output_path="protected_terms.json"
    )
    term_strings = [t["term"] for t in pt_payload["terms"]]
    term_version = pt_payload["version_hash"]
    stage_log("PROTECTED_TERMS_IDENTIFIED",
              f"{pt_payload['term_count']} terms (version_hash={term_version})")
    sm.advance_to("PROTECTED_TERMS_IDENTIFIED", f"{pt_payload['term_count']} terms")

    # ---------------- SEGMENTS_PREPARED --------------------------------------
    banner("SEGMENTS_PREPARED")
    prepared = []
    for seg in all_segments:
        prep = prepare_segment(seg, term_strings)
        prepared.append((seg, prep))
    stage_log("SEGMENTS_PREPARED", f"prepared {len(prepared)} segments with PT tokens")
    sm.advance_to("SEGMENTS_PREPARED", f"{len(prepared)} prepared")

    # ---------------- SEGMENTS_DEDUPED_OR_CACHE_CHECKED ----------------------
    banner("SEGMENTS_DEDUPED_OR_CACHE_CHECKED")
    cache = TranslationCache(path="translation_cache.json")
    # Build a per-language unique-source map. We translate each unique source
    # once per language and fan out the result to every segment that shares it.
    unique_sources: dict[str, list[str]] = {}  # source_text -> [segment_ids]
    for seg in all_segments:
        unique_sources.setdefault(seg["source_text"], []).append(seg["segment_id"])
    metrics.segments_unique = len(unique_sources)
    stage_log("SEGMENTS_DEDUPED_OR_CACHE_CHECKED",
              f"{len(all_segments)} segments dedupe to {len(unique_sources)} unique source strings")
    sm.advance_to("SEGMENTS_DEDUPED_OR_CACHE_CHECKED",
                  f"{len(unique_sources)} unique sources for translation")

    # ---------------- TRANSLATION --------------------------------------------
    banner("TRANSLATION")
    translations_per_lang: dict[str, list[dict]] = {}
    segments_by_id = {s["segment_id"]: s for s in all_segments}
    seg_first_id_for_source = {s["source_text"]: s["segment_id"]
                               for s in all_segments}  # any seg id with that source
    seg_by_id_prep = {p[1].segment_id: p[1] for p in prepared}

    t_translate0 = time.time()
    for lang in config.languages:
        lang_results = []
        unique_count = 0
        cached_count = 0
        artifact_path = write_translation_artifact(lang, lang_results)
        stage_log("TRANSLATION",
                  f"{lang.code}: started; writing progress to {artifact_path}")
        for source_text, seg_ids in unique_sources.items():
            # use the first segment that has this source as the canonical prep
            canonical_id = seg_ids[0]
            prep = seg_by_id_prep[canonical_id]
            seg_dict = segments_by_id[canonical_id]
            metrics.translations_attempted += 1
            tr = translate_segment(
                prep, lang, client, cache,
                term_version_hash=term_version,
                page_url=seg_dict.get("page_url"),
                output_artifact=f"translations/{lang.code}/translations.json",
            )
            if tr.cached:
                cached_count += 1
                metrics.translations_from_cache += 1
            elif tr.error:
                metrics.translations_failed += 1
                metrics.error_count += 1
            else:
                metrics.translations_succeeded += 1
            unique_count += 1
            # fan-out to all segment ids that share this source
            for sid in seg_ids:
                lang_results.append({
                    "segment_id": sid,
                    "language_code": lang.code,
                    "source_text": tr.source_text,
                    "translated_text": tr.translated_text,
                    "protected_terms_restored": tr.protected_terms_restored,
                    "qa_status": tr.qa_status,
                    "cached": tr.cached,
                    "input_tokens": tr.input_tokens,
                    "output_tokens": tr.output_tokens,
                    "error": tr.error,
                })
            if unique_count == 1 or unique_count % 10 == 0:
                write_translation_artifact(lang, lang_results)
                cache.save()
                stage_log("TRANSLATION",
                          f"{lang.code}: {unique_count}/{len(unique_sources)} unique sources processed; "
                          f"{len(lang_results)} segment records written")
        translations_per_lang[lang.code] = lang_results
        write_translation_artifact(lang, lang_results, status="complete")
        cache.save()
        stage_log("TRANSLATION",
                  f"{lang.code}: {unique_count} unique sources translated "
                  f"({cached_count} from cache); {len(lang_results)} segment records written")

    metrics.translate_latency_ms_total = int((time.time() - t_translate0) * 1000)
    cache.save()
    metrics.cache_hit_rate = cache.hit_rate
    banner("TRANSLATION_COMPLETE")
    sm.advance_to("TRANSLATION_COMPLETE",
                  f"{sum(len(v) for v in translations_per_lang.values())} translation records")

    # ---------------- HTML_RECONSTRUCTED -------------------------------------
    banner("HTML_RECONSTRUCTED")
    output_html_paths: dict[str, list[str]] = {l.code: [] for l in config.languages}
    for lang in config.languages:
        translations_by_id = {t["segment_id"]: t for t in translations_per_lang[lang.code]}
        for url, annot_path in annotated_paths.items():
            out_path, stats = reconstruct_page(
                annot_path, url, segments_by_id, translations_by_id, lang,
                out_dir="output",
            )
            output_html_paths[lang.code].append(out_path)
            stage_log("HTML_RECONSTRUCTED",
                      f"{lang.code} | {url} -> {out_path} ({stats})")
    sm.advance_to("HTML_RECONSTRUCTED",
                  f"wrote {sum(len(v) for v in output_html_paths.values())} HTML files")

    # ---------------- QA_COMPLETE --------------------------------------------
    banner("QA_COMPLETE")
    issues = run_deterministic_qa(
        segments_by_id, translations_per_lang, config.languages, output_html_paths
    )
    metrics.qa_critical = sum(1 for i in issues if i.severity == "critical")
    metrics.qa_warning = sum(1 for i in issues if i.severity == "warning")
    metrics.qa_info = sum(1 for i in issues if i.severity == "info")
    write_qa_report(issues, "qa_report.json")
    print_critical_issues(issues)
    total_records = sum(len(v) for v in translations_per_lang.values())
    bad = metrics.qa_critical + metrics.qa_warning
    metrics.qa_pass_rate = max(0.0, 1.0 - (bad / total_records)) if total_records else 0.0
    stage_log("QA_COMPLETE", f"{len(issues)} issues "
              f"({metrics.qa_critical} critical, {metrics.qa_warning} warnings)")

    # Optional LLM-assisted QA (stretch)
    if not args.no_llm_qa and client.configured:
        banner("LLM_QA")
        llm_payload = run_llm_qa(
            segments_by_id, translations_per_lang, config.languages,
            client, sample_per_lang=6, output_path="llm_qa_report.json",
        )
        stage_log("LLM_QA",
                  f"{llm_payload['summary']['total_issues']} issues "
                  f"(critical={llm_payload['summary']['critical']}, "
                  f"warning={llm_payload['summary']['warning']})")
    else:
        # still write an empty report so artefact list is consistent
        write_json("llm_qa_report.json", {
            "summary": {
                "total_issues": 0,
                "skipped": "no_llm_qa flag set" if args.no_llm_qa else "client not configured",
            },
            "issues": [],
        })
    sm.advance_to("QA_COMPLETE", f"{len(issues)} deterministic issues")

    # ---------------- COST_REPORT_GENERATED ----------------------------------
    banner("COST_REPORT_GENERATED")
    cost = build_cost_report(
        client=client,
        segments_by_id=segments_by_id,
        translations_per_lang=translations_per_lang,
        cache_hits=cache.metadata["hits"],
        cache_misses=cache.metadata["misses"],
        cache_writes=cache.metadata["writes"],
        cache_strategy="content-hash translation cache + per-run unique-source dedupe",
    )
    stage_log("COST_REPORT_GENERATED",
              f"total tokens={cost['totals']['total_tokens']}, "
              f"estimated cost=${cost['totals']['estimated_cost_usd']}")
    sm.advance_to("COST_REPORT_GENERATED", "cost_report.json written")

    # ---------------- RESULTS_FINALISED --------------------------------------
    banner("RESULTS_FINALISED")
    metrics.write("run_metrics.json")
    sm.advance_to("RESULTS_FINALISED", "all artifacts written")
    print(f"\n[done] state={sm.current}, qa_critical={metrics.qa_critical}, "
          f"qa_warning={metrics.qa_warning}, cache_hit_rate={metrics.cache_hit_rate:.2%}")
    print("[done] artifacts:")
    for p in [
        "pages.json", "target_languages.json", "extracted_segments.json",
        "protected_terms.json", "translations/", "output/", "qa_report.json",
        "cost_report.json", "translation_cache.json", "llm_qa_report.json",
        "run_metrics.json", "llm_calls.jsonl", "pipeline_state.json",
    ]:
        if Path(p).exists():
            print(f"  ✓ {p}")
        else:
            print(f"  ✗ {p}  (missing)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
