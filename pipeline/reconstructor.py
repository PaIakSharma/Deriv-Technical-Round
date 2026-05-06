"""Re-render the annotated HTML with translated text per language."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable, Optional

from bs4 import BeautifulSoup, Tag

from .config import Language
from .utils import ensure_dir, short_hash


_GTAG_OPEN = re.compile(r"<g(\d+)>")
_GTAG_CLOSE = re.compile(r"</g(\d+)>")
_XTAG = re.compile(r"<x(\d+)/>")


def restore_inline_tags(text: str, inline_map: dict[str, dict]) -> str:
    """Convert <gN>...</gN> / <xN/> tokens back to their original tags."""
    if not inline_map:
        return text

    def open_repl(m: re.Match) -> str:
        token = f"g{m.group(1)}"
        meta = inline_map.get(token)
        return meta["open"] if meta else m.group(0)

    def close_repl(m: re.Match) -> str:
        token = f"g{m.group(1)}"
        meta = inline_map.get(token)
        return meta["close"] if meta else m.group(0)

    def x_repl(m: re.Match) -> str:
        token = f"x{m.group(1)}"
        meta = inline_map.get(token)
        return meta["open"] if meta else m.group(0)

    text = _GTAG_OPEN.sub(open_repl, text)
    text = _GTAG_CLOSE.sub(close_repl, text)
    text = _XTAG.sub(x_repl, text)
    return text


def reconstruct_page(
    annotated_html_path: str | Path,
    page_url: str,
    segments_by_id: dict[str, dict],
    translations_by_id: dict[str, dict],
    language: Language,
    out_dir: str | Path = "output",
) -> tuple[str, dict]:
    """Apply translations to a single annotated page and write language output.

    Returns (output_path, stats).
    """
    html = Path(annotated_html_path).read_text(encoding="utf-8")
    soup = BeautifulSoup(html, "lxml")

    stats = {"text_segments_replaced": 0, "attr_segments_replaced": 0,
            "missing_translations": 0, "missing_anchors": 0}

    # Set <html> dir + lang
    html_tag = soup.find("html")
    if html_tag is not None and isinstance(html_tag, Tag):
        html_tag["lang"] = language.code
        html_tag["dir"] = language.direction
    else:
        # build wrapper if missing
        html_tag = soup.new_tag("html", lang=language.code, dir=language.direction)
        for child in list(soup.children):
            html_tag.append(child.extract())
        soup.append(html_tag)

    # Find every annotated element and replace
    for elem in soup.find_all(attrs={"data-seg-id": True}):
        seg_id = elem.get("data-seg-id")
        seg = segments_by_id.get(seg_id)
        tr = translations_by_id.get(seg_id)
        if seg is None:
            stats["missing_anchors"] += 1
            continue
        if tr is None or not tr.get("translated_text"):
            stats["missing_translations"] += 1
            # leave source text in place; QA will flag this
            continue
        translated = tr["translated_text"]
        # Restore inline tags
        inline_map = seg.get("inline_tags") or {}
        rendered_html = restore_inline_tags(translated, inline_map)
        # Replace contents
        try:
            new_inner = BeautifulSoup(rendered_html, "lxml")
            # lxml wraps in <html><body>; drill into body
            body = new_inner.find("body")
            container = body if body is not None else new_inner
            elem.clear()
            for c in list(container.children):
                elem.append(c.extract())
            stats["text_segments_replaced"] += 1
        except Exception:
            elem.clear()
            elem.append(rendered_html)
            stats["text_segments_replaced"] += 1

    # Attribute segments
    for attr in ("alt", "title", "content"):
        marker = f"data-seg-attr-{attr}"
        for elem in soup.find_all(attrs={marker: True}):
            seg_id = elem.get(marker)
            tr = translations_by_id.get(seg_id)
            if tr is None or not tr.get("translated_text"):
                stats["missing_translations"] += 1
                continue
            elem[attr] = tr["translated_text"]
            stats["attr_segments_replaced"] += 1

    # Write result
    target_dir = ensure_dir(Path(out_dir) / language.code)
    page_short = short_hash(page_url, 12)
    out_path = target_dir / f"{page_short}.html"
    out_path.write_text(str(soup), encoding="utf-8")

    # Also write a small index of url->file
    index_path = target_dir / "_index.json"
    index: dict = {}
    if index_path.exists():
        try:
            import json as _json
            index = _json.loads(index_path.read_text(encoding="utf-8"))
        except Exception:
            index = {}
    index[page_url] = out_path.name
    import json as _json
    index_path.write_text(_json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")

    return str(out_path), stats
