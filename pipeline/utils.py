"""Shared helpers: hashing, timestamps, IO."""
from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def short_hash(text: str, length: int = 12) -> str:
    return sha256_text(text)[:length]


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def write_json(path: str | Path, data: Any) -> None:
    p = Path(path)
    ensure_dir(p.parent)
    with p.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=2, sort_keys=False)


def read_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as fh:
        return json.load(fh)


def append_jsonl(path: str | Path, record: dict) -> None:
    p = Path(path)
    ensure_dir(p.parent)
    with p.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


PLACEHOLDER_PATTERNS = [
    re.compile(r"\{\{[^{}]+?\}\}"),       # {{var}}
    re.compile(r"\{[A-Za-z0-9_]+\}"),    # {var}
    re.compile(r"\{\d+\}"),                # {0}
    re.compile(r"%\([A-Za-z0-9_]+\)[sd]"),# %(name)s
    re.compile(r"%[sd]"),                  # %s, %d
    re.compile(r"\$\{[^}]+\}"),           # ${var}
    re.compile(r"\$[A-Z_]{2,}"),          # $VAR
]


def find_placeholders(text: str) -> list[str]:
    found: list[str] = []
    for pat in PLACEHOLDER_PATTERNS:
        found.extend(pat.findall(text))
    seen: set[str] = set()
    out: list[str] = []
    for ph in found:
        if ph not in seen:
            seen.add(ph)
            out.append(ph)
    return out


URL_RE = re.compile(r"https?://[^\s<>\"']+")


def find_urls(text: str) -> list[str]:
    return list({u.rstrip(".,);") for u in URL_RE.findall(text)})


def env(name: str, default: str | None = None) -> str | None:
    val = os.getenv(name)
    if val is None or val == "":
        return default
    return val


def env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def chunked(items: Iterable, size: int) -> Iterable[list]:
    buf: list = []
    for item in items:
        buf.append(item)
        if len(buf) >= size:
            yield buf
            buf = []
    if buf:
        yield buf
