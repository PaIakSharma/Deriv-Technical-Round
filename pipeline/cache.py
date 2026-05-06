"""Translation cache keyed by (source hash, target language, term version)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from .utils import now_iso, read_json, sha256_text, write_json


class TranslationCache:
    def __init__(self, path: str | Path = "translation_cache.json"):
        self.path = Path(path)
        self.entries: dict[str, dict] = {}
        self.metadata: dict = {
            "created_at": now_iso(),
            "updated_at": now_iso(),
            "hits": 0,
            "misses": 0,
            "writes": 0,
            "version": 1,
        }
        self._load()

    def _load(self) -> None:
        if self.path.exists():
            try:
                doc = read_json(self.path)
                self.entries = doc.get("entries", {}) if isinstance(doc, dict) else {}
                meta = doc.get("metadata", {}) if isinstance(doc, dict) else {}
                # Reset run counters but keep historical writes
                self.metadata.update({
                    "created_at": meta.get("created_at", self.metadata["created_at"]),
                    "writes": meta.get("writes", 0),
                    "hits": 0,
                    "misses": 0,
                    "updated_at": now_iso(),
                })
            except Exception:
                self.entries = {}

    @staticmethod
    def make_key(source_text: str, language_code: str, term_version_hash: str) -> str:
        return sha256_text(f"{language_code}|{term_version_hash}|{source_text}")[:32]

    def get(self, key: str) -> Optional[dict]:
        entry = self.entries.get(key)
        if entry is not None:
            self.metadata["hits"] += 1
            return entry
        self.metadata["misses"] += 1
        return None

    def put(self, key: str, *, source_text: str, language_code: str,
            translated_text: str, term_version_hash: str,
            input_tokens: int, output_tokens: int) -> None:
        self.entries[key] = {
            "source_text": source_text,
            "language_code": language_code,
            "translated_text": translated_text,
            "term_version_hash": term_version_hash,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "stored_at": now_iso(),
        }
        self.metadata["writes"] += 1

    def save(self) -> None:
        self.metadata["updated_at"] = now_iso()
        self.metadata["entry_count"] = len(self.entries)
        write_json(
            self.path,
            {"metadata": self.metadata, "entries": self.entries},
        )

    @property
    def hit_rate(self) -> float:
        total = self.metadata["hits"] + self.metadata["misses"]
        return self.metadata["hits"] / total if total else 0.0
