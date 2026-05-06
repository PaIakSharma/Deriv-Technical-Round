# Deriv Multilingual Translation Pipeline

A replayable, staged pipeline that fetches Deriv website pages, extracts
translatable content while preserving HTML structure, infers protected
brand/product/market terms, translates into multiple languages via OpenRouter
(default: `google/gemini-3-flash-preview`), reconstructs translated HTML
(with RTL support for Arabic), and runs deterministic + LLM-assisted QA.

The pipeline is auditable: every LLM call is appended to `llm_calls.jsonl`,
intermediate artefacts (raw HTML, annotated HTML, extracted segments,
protected-term version hash, translation cache) are persisted to disk, and a
strict stage state machine refuses out-of-order transitions.

## Pipeline stages

```
INIT
 -> CONFIG_LOADED
 -> PAGES_FETCHED
 -> CONTENT_EXTRACTED
 -> PROTECTED_TERMS_IDENTIFIED
 -> SEGMENTS_PREPARED
 -> SEGMENTS_DEDUPED_OR_CACHE_CHECKED
 -> TRANSLATION_COMPLETE
 -> HTML_RECONSTRUCTED
 -> QA_COMPLETE
 -> COST_REPORT_GENERATED
 -> RESULTS_FINALISED
```

The current stage is persisted to `pipeline_state.json` after each transition.

## Quick start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Configure credentials
cp .env.example .env
# edit .env and set OPENROUTER_API_KEY=sk-or-v1-...

# 3. Run the full pipeline
python run.py

# 4. Validate the output
python validate.py
```

`make run` and `make validate` are also available.

### Useful flags

```bash
python run.py --max-pages 2          # process only the first 2 pages
python run.py --no-llm-qa            # skip the optional LLM QA stage
python run.py --reset                # clear state + llm_calls.jsonl, then run
python run.py --max-segments-per-page 30
python validate.py --strict          # exit non-zero on warnings too
```

The evaluator can replace `pages.json` or `target_languages.json` and re-run
`python run.py` from a clean checkout — there are no static precomputed
outputs.

## Inputs

`pages.json`:

```json
{ "pages": ["https://deriv.com/", "https://deriv.com/markets/forex/"] }
```

`target_languages.json`:

```json
{
  "target_languages": [
    { "code": "ar", "name": "Arabic",          "direction": "rtl" },
    { "code": "ms", "name": "Bahasa Malaysia", "direction": "ltr" }
  ]
}
```

If only one language is configured and it is **not** Arabic, the loader
auto-includes Arabic as the highest-priority language (per spec) and prints a
notice. The original language is still translated alongside Arabic.

## Generated artefacts

| Artifact                     | Stage                              | Description |
| ---------------------------- | ---------------------------------- | ----------- |
| `cache/pages/*.html`         | PAGES_FETCHED                      | Raw HTML responses |
| `cache/annotated/*.html`     | CONTENT_EXTRACTED                  | HTML annotated with `data-seg-id` markers |
| `extracted_segments.json`    | CONTENT_EXTRACTED                  | All translatable segments |
| `protected_terms.json`       | PROTECTED_TERMS_IDENTIFIED         | Protected terms + version hash |
| `translation_cache.json`     | (incremental)                      | Cached translations keyed by `sha256(lang|term_version|source)` |
| `translations/{lang}/...`    | TRANSLATION_COMPLETE               | Per-language translated segments |
| `output/{lang}/*.html`       | HTML_RECONSTRUCTED                 | Reconstructed HTML, with `<html lang dir>` set |
| `qa_report.json`             | QA_COMPLETE                        | Deterministic QA findings |
| `llm_qa_report.json`         | QA_COMPLETE (optional)             | LLM-assisted QA findings |
| `cost_report.json`           | COST_REPORT_GENERATED              | Token usage and estimated $ cost |
| `run_metrics.json`           | RESULTS_FINALISED                  | Run-level observability metrics |
| `llm_calls.jsonl`            | (every LLM call)                   | Audit log of every LLM invocation |
| `pipeline_state.json`        | (every stage transition)           | Stage state machine snapshot |

## How content is extracted while preserving structure

Inline tags (`<a>`, `<strong>`, `<span>`, ...) inside a translatable element
are converted to opaque tokens like `<g1>`, `<x1/>` before being sent to the
model. Each segment carries an `inline_tags` map so the original tag with all
its attributes (including `href`) is restored verbatim after translation.

Protected terms are wrapped with stable Unicode tokens (`⟦PT1⟧`, `⟦PT2⟧`)
which the model is instructed to leave untouched and which we then substitute
back to the canonical brand/product/market spelling.

The annotated HTML (`cache/annotated/*.html`) keeps `data-seg-id` /
`data-seg-attr-*` markers so reconstruction can find the exact element to
replace, regardless of language.

## Protected term inference

`pipeline/terms.py` combines three signals:

1. A **seed list** of canonical Deriv brand/product/market terms.
2. **Frequency analysis** — title-cased multi-word phrases that appear ≥ 2
   times in the extracted corpus.
3. **LLM refinement** — when the API key is present, the model is asked to
   pick which of the candidates must remain untranslated. The call is logged
   in `llm_calls.jsonl` with `stage = "protected_terms_identification"`.

The output is hashed (`version_hash`) and used as part of the translation
cache key, so cache invalidates automatically when the protected list
changes.

## Caching and de-duplication

Two efficiency strategies are stacked:

- **Per-run dedupe**: identical source strings on multiple pages are
  translated once per language and fanned out to every segment.
- **Translation cache**: results are keyed by
  `sha256(language_code | term_version_hash | source_text)`. Re-runs reuse
  cached translations without making any LLM call.

Both are summarised in `cost_report.json` under `efficiency`.

## Arabic / RTL handling

Reconstructed Arabic HTML always sets `<html lang="ar" dir="rtl">` on the
root element. The QA stage flags any Arabic output that is missing
`dir="rtl"` as a critical issue.

## Validation

`python validate.py` checks all the requirements named in the task spec:

- required artifacts exist and contain valid JSON
- ≥ 1 page was processed
- Single-language configurations either are Arabic or auto-include Arabic
  (verified by checking `translations/ar/` and `output/ar/`)
- extracted segments include the required schema fields
- protected terms appear (whole-word) in every translation that contained
  them in the source
- placeholders (`{var}`, `%s`, `{0}`, ...) are not dropped
- URLs from inline anchors are preserved in translated text
- per-language `output/{code}/*.html` exists; Arabic includes `dir="rtl"`
- `qa_report.json` / `llm_calls.jsonl` schemas are correct
- critical QA issues are surfaced

Use `--strict` to fail on warnings too.

## Repository layout

```
pages.json
target_languages.json
requirements.txt
.env.example
Makefile
run.py
validate.py
pipeline/
  __init__.py
  config.py
  stages.py
  fetcher.py
  extractor.py
  terms.py
  cache.py
  llm.py
  translator.py
  reconstructor.py
  qa.py
  cost.py
  metrics.py
  utils.py
```

## Notes on robustness

- **Network failure**: if `deriv.com` is unreachable from the runner, the
  fetcher falls back to a built-in HTML fixture so the pipeline still runs
  end-to-end and the evaluator can inspect every artefact. The fixture is
  flagged in the run output and in `cache/pages/`.
- **Missing API key**: if `OPENROUTER_API_KEY` is unset, the pipeline still
  produces every artefact — translations are empty and QA flags them as
  critical. This makes the failure mode loud, not silent.
- **Replayable**: run, edit `pages.json`, run again — the stage state machine
  resets to `INIT`, the cache is reused, and only new segments hit the API.

## License / disclaimer

Local technical exercise. Uses public Deriv pages for translation testing only;
no user data is processed.
