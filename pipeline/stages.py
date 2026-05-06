"""Stage state machine — enforces strict ordering of pipeline stages."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from .utils import now_iso, read_json, write_json


STAGES: list[str] = [
    "INIT",
    "CONFIG_LOADED",
    "PAGES_FETCHED",
    "CONTENT_EXTRACTED",
    "PROTECTED_TERMS_IDENTIFIED",
    "SEGMENTS_PREPARED",
    "SEGMENTS_DEDUPED_OR_CACHE_CHECKED",
    "TRANSLATION_COMPLETE",
    "HTML_RECONSTRUCTED",
    "QA_COMPLETE",
    "COST_REPORT_GENERATED",
    "RESULTS_FINALISED",
]

_STAGE_INDEX = {s: i for i, s in enumerate(STAGES)}


class StageError(RuntimeError):
    pass


@dataclass
class StageMachine:
    state_path: Path
    current: str = "INIT"
    history: list[dict] = field(default_factory=list)

    @classmethod
    def load_or_init(cls, state_path: str | Path) -> "StageMachine":
        sp = Path(state_path)
        if sp.exists():
            data = read_json(sp)
            return cls(
                state_path=sp,
                current=data.get("current", "INIT"),
                history=data.get("history", []),
            )
        sm = cls(state_path=sp, current="INIT", history=[])
        sm._record("INIT", "pipeline initialised")
        sm._save()
        return sm

    def _record(self, stage: str, detail: str = "") -> None:
        self.history.append({"stage": stage, "at": now_iso(), "detail": detail})

    def _save(self) -> None:
        write_json(
            self.state_path,
            {"current": self.current, "history": self.history, "stages_total": STAGES},
        )

    def reset(self) -> None:
        self.current = "INIT"
        self.history = []
        self._record("INIT", "reset")
        self._save()

    def advance_to(self, stage: str, detail: str = "") -> None:
        if stage not in _STAGE_INDEX:
            raise StageError(f"unknown stage: {stage}")
        cur_idx = _STAGE_INDEX[self.current]
        new_idx = _STAGE_INDEX[stage]
        if new_idx != cur_idx + 1:
            raise StageError(
                f"illegal transition {self.current} -> {stage}; "
                f"must advance to {STAGES[cur_idx + 1] if cur_idx + 1 < len(STAGES) else '<end>'}"
            )
        self.current = stage
        self._record(stage, detail)
        self._save()

    def has_reached(self, stage: str) -> bool:
        if stage not in _STAGE_INDEX:
            return False
        return _STAGE_INDEX[self.current] >= _STAGE_INDEX[stage]

    def require(self, *stages: str) -> None:
        for s in stages:
            if not self.has_reached(s):
                raise StageError(
                    f"stage {s} required before continuing (current: {self.current})"
                )
