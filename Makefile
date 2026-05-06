.PHONY: install run validate clean reset

install:
	python -m pip install --upgrade pip
	pip install -r requirements.txt

run:
	python run.py

run-fast:
	python run.py --max-pages 2 --no-llm-qa

validate:
	python validate.py

reset:
	python run.py --reset --max-pages 0 || true
	rm -rf cache translations output extracted_segments.json protected_terms.json \
	       qa_report.json cost_report.json translation_cache.json llm_qa_report.json \
	       run_metrics.json llm_calls.jsonl pipeline_state.json

clean: reset
