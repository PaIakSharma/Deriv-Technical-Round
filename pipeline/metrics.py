"""Run-level observability metrics."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from .utils import now_iso, write_json


@dataclass
class RunMetrics:
    started_at: str = field(default_factory=now_iso)
    finished_at: Optional[str] = None
    pages_total: int = 0
    pages_processed: int = 0
    pages_failed: int = 0
    languages_total: int = 0
    segments_extracted: int = 0
    segments_unique: int = 0
    translations_attempted: int = 0
    translations_succeeded: int = 0
    translations_failed: int = 0
    translations_from_cache: int = 0
    qa_critical: int = 0
    qa_warning: int = 0
    qa_info: int = 0
    qa_pass_rate: float = 0.0
    cache_hit_rate: float = 0.0
    fetch_latency_ms: dict = field(default_factory=dict)
    translate_latency_ms_total: int = 0
    error_count: int = 0
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return self.__dict__.copy()

    def write(self, path: str | Path = "run_metrics.json") -> None:
        self.finished_at = now_iso()
        write_json(path, self.to_dict())
