"""Extract translatable segments from HTML.

Strategy
--------
Walk the DOM top-down. Identify "leaf text blocks" (h1-h6, p, li, button, td,
th, dt, dd, summary, figcaption, blockquote, label, caption, title) — elements
whose direct children are only text/inline tags. Each such element becomes one
segment.

Inline tags within a segment (a, strong, em, span, br, code, ...) are
serialised as `<g1>...</g1>` / `<x1/>` tokens. We store a per-segment map so
reconstruction can restore them after translation.

Standalone anchors (a/button) that aren't nested inside another text block are
also captured — these cover navigation labels and CTAs.

Attribute-based segments (img alt, meta description, page title) are tracked
with `data-seg-id` markers so reconstruction can find them again on the same
DOM.

Each segment is annotated on a copy of the source HTML; the annotated HTML is
saved to `cache/annotated/{page_hash}.html` and reloaded by the reconstructor.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Iterable, Optional

from bs4 import BeautifulSoup, Comment, NavigableString, Tag

from .utils import ensure_dir, env_int, find_placeholders, find_urls, short_hash


LEAF_TEXT_TAGS = {
    "h1", "h2", "h3", "h4", "h5", "h6",
    "p", "li", "button", "td", "th",
    "dt", "dd", "summary", "figcaption",
    "blockquote", "label", "caption", "title",
}

INLINE_TAGS = {
    "a", "span", "strong", "em", "b", "i", "u",
    "sub", "sup", "mark", "code", "small", "abbr",
    "time", "cite", "q", "br", "wbr", "kbd", "var", "samp",
}

# Skip wrapper tags that often hold non-translatable noise
SKIP_TAGS = {"script", "style", "noscript", "template", "svg", "math", "code"}

ATTR_SEGMENTS: list[tuple[str, str]] = [
    ("img", "alt"),
    ("a", "title"),
    ("button", "title"),
    ("abbr", "title"),
]


@dataclass
class Segment:
    segment_id: str
    page_url: str
    html_path: str
    source_text: str
    contains_html: bool
    placeholders: list[str]
    links: list[str]
    # extras the spec doesn't mandate but our reconstructor needs
    kind: str = "text"          # "text" | "attr"
    attr_name: Optional[str] = None
    inline_tags: dict[str, dict] = field(default_factory=dict)
    page_cache_path: Optional[str] = None

    def to_public_dict(self) -> dict:
        """The public schema the spec asks for, with the extras we need."""
        return {
            "segment_id": self.segment_id,
            "page_url": self.page_url,
            "html_path": self.html_path,
            "source_text": self.source_text,
            "contains_html": self.contains_html,
            "placeholders": self.placeholders,
            "links": self.links,
            "kind": self.kind,
            "attr_name": self.attr_name,
            "inline_tags": self.inline_tags,
            "page_cache_path": self.page_cache_path,
        }


def _html_path(elem: Tag) -> str:
    parts: list[str] = []
    cur: Optional[Tag] = elem
    while cur is not None and getattr(cur, "name", None):
        # Index among same-tag siblings
        parent = cur.parent
        if parent is None:
            parts.append(cur.name)
            break
        siblings = [c for c in parent.children if isinstance(c, Tag) and c.name == cur.name]
        idx = siblings.index(cur) if cur in siblings else 0
        parts.append(f"{cur.name}[{idx}]")
        cur = parent
    return ">".join(reversed(parts))


def _is_leaf_text_candidate(elem: Tag) -> bool:
    """An element qualifies if every direct child is text or an inline tag."""
    if elem.name not in LEAF_TEXT_TAGS:
        return False
    has_content = False
    for child in elem.children:
        if isinstance(child, Comment):
            continue
        if isinstance(child, NavigableString):
            if str(child).strip():
                has_content = True
            continue
        if isinstance(child, Tag):
            if child.name in SKIP_TAGS:
                return False
            if child.name not in INLINE_TAGS:
                return False
            if child.get_text(strip=True) or child.name in {"br", "wbr"}:
                has_content = True
            continue
    return has_content


def _ancestor_is_leaf_text(elem: Tag) -> bool:
    parent = elem.parent
    while parent is not None and getattr(parent, "name", None):
        if parent.name in LEAF_TEXT_TAGS:
            return True
        parent = parent.parent
    return False


def _serialise_inline(elem: Tag) -> tuple[str, dict[str, dict]]:
    """Convert an element's inner content to <gN>/<xN> tokens.

    Returns (rendered_text, inline_map). inline_map[token] = {
        "tag": "a", "open": "<a href=\"...\">", "close": "</a>",
        "self_closing": False
    }
    """
    inline_map: dict[str, dict] = {}
    counter = {"n": 0}

    def render(node) -> str:
        if isinstance(node, Comment):
            return ""
        if isinstance(node, NavigableString):
            return str(node)
        if not isinstance(node, Tag):
            return ""
        if node.name in SKIP_TAGS:
            return ""
        # inline tag — assign a placeholder
        counter["n"] += 1
        idx = counter["n"]
        is_void = node.name in {"br", "wbr"} or not list(node.children)
        if is_void and node.name in {"br", "wbr"}:
            token = f"x{idx}"
            opening = str(node).strip()
            inline_map[token] = {
                "tag": node.name,
                "open": opening,
                "close": "",
                "self_closing": True,
            }
            return f"<{token}/>"
        token = f"g{idx}"
        # serialise opening tag
        attrs_str = "".join(
            f' {k}="{_escape_attr(_attr_value(v))}"'
            for k, v in node.attrs.items()
        )
        opening = f"<{node.name}{attrs_str}>"
        closing = f"</{node.name}>"
        inner = "".join(render(c) for c in node.children)
        inline_map[token] = {
            "tag": node.name,
            "open": opening,
            "close": closing,
            "self_closing": False,
        }
        return f"<{token}>{inner}</{token}>"

    text = "".join(render(c) for c in elem.children)
    return text, inline_map


def _attr_value(v) -> str:
    if isinstance(v, list):
        return " ".join(v)
    return str(v)


def _escape_attr(v: str) -> str:
    return v.replace("&", "&amp;").replace('"', "&quot;").replace("<", "&lt;").replace(">", "&gt;")


_WHITESPACE_RE = re.compile(r"[ \t\r\n ]+")


def _norm_ws(s: str) -> str:
    return _WHITESPACE_RE.sub(" ", s).strip()


def _is_translatable_text(s: str) -> bool:
    s = s.strip()
    if not s:
        return False
    # require at least one letter
    if not re.search(r"[A-Za-zÀ-ɏͰ-ϿЀ-ӿ֐-׿؀-ۿ]", s):
        return False
    # skip pure URLs / numbers
    if re.fullmatch(r"https?://\S+", s):
        return False
    return True


def extract_segments(
    page_url: str,
    html: str,
    annotated_dir: str | Path = "cache/annotated",
    max_segments: Optional[int] = None,
) -> tuple[list[Segment], str, str]:
    """Parse HTML, return (segments, annotated_html, annotated_path)."""
    annotated = ensure_dir(annotated_dir)
    soup = BeautifulSoup(html, "lxml")

    # Strip noisy tags so we don't traverse into them
    for noisy in soup.find_all(list(SKIP_TAGS)):
        noisy.extract()

    segments: list[Segment] = []
    page_short = short_hash(page_url, 12)
    seg_counter = 0

    cap = max_segments if max_segments is not None else env_int("MAX_SEGMENTS_PER_PAGE", 80)

    def next_id() -> str:
        nonlocal seg_counter
        seg_counter += 1
        return f"seg_{page_short}_{seg_counter:04d}"

    # 1) Leaf text blocks
    for elem in soup.find_all(list(LEAF_TEXT_TAGS)):
        if not isinstance(elem, Tag):
            continue
        if elem.has_attr("data-seg-id"):
            continue
        if _ancestor_is_leaf_text(elem):
            continue
        if not _is_leaf_text_candidate(elem):
            continue

        rendered, inline_map = _serialise_inline(elem)
        normalised = _norm_ws(rendered)
        if not _is_translatable_text(normalised):
            continue
        if cap and len(segments) >= cap:
            break

        seg_id = next_id()
        elem["data-seg-id"] = seg_id
        # Collect URLs from inline anchor opens
        links: list[str] = []
        for tok, meta in inline_map.items():
            if meta["tag"] == "a":
                m = re.search(r'href="([^"]*)"', meta["open"])
                if m:
                    links.append(m.group(1))
        links.extend(find_urls(normalised))
        links = sorted(set(links))
        segments.append(
            Segment(
                segment_id=seg_id,
                page_url=page_url,
                html_path=_html_path(elem),
                source_text=normalised,
                contains_html=bool(inline_map),
                placeholders=find_placeholders(normalised),
                links=links,
                kind="text",
                attr_name=None,
                inline_tags=inline_map,
            )
        )

    # 2) Standalone anchors / buttons (nav, CTAs)
    for elem in soup.find_all(["a", "button"]):
        if cap and len(segments) >= cap:
            break
        if not isinstance(elem, Tag):
            continue
        if elem.has_attr("data-seg-id"):
            continue
        if _ancestor_is_leaf_text(elem):
            continue
        text = _norm_ws(elem.get_text(" "))
        if not _is_translatable_text(text):
            continue
        # treat as text segment — same serialisation logic
        rendered, inline_map = _serialise_inline(elem)
        normalised = _norm_ws(rendered)
        if not _is_translatable_text(normalised):
            continue
        seg_id = next_id()
        elem["data-seg-id"] = seg_id
        links = []
        if elem.name == "a":
            href = elem.get("href")
            if href:
                links.append(_attr_value(href))
        for tok, meta in inline_map.items():
            if meta["tag"] == "a":
                m = re.search(r'href="([^"]*)"', meta["open"])
                if m:
                    links.append(m.group(1))
        links = sorted(set(links))
        segments.append(
            Segment(
                segment_id=seg_id,
                page_url=page_url,
                html_path=_html_path(elem),
                source_text=normalised,
                contains_html=bool(inline_map),
                placeholders=find_placeholders(normalised),
                links=links,
                kind="text",
                attr_name=None,
                inline_tags=inline_map,
            )
        )

    # 3) Attribute segments (alt, title, meta description)
    for tag_name, attr in ATTR_SEGMENTS:
        for elem in soup.find_all(tag_name):
            if cap and len(segments) >= cap:
                break
            if not isinstance(elem, Tag):
                continue
            value = elem.get(attr)
            if value is None:
                continue
            value = _norm_ws(_attr_value(value))
            if not _is_translatable_text(value):
                continue
            seg_id = next_id()
            elem[f"data-seg-attr-{attr}"] = seg_id
            segments.append(
                Segment(
                    segment_id=seg_id,
                    page_url=page_url,
                    html_path=_html_path(elem),
                    source_text=value,
                    contains_html=False,
                    placeholders=find_placeholders(value),
                    links=find_urls(value),
                    kind="attr",
                    attr_name=attr,
                )
            )

    # meta description
    meta = soup.find("meta", attrs={"name": "description"})
    if meta and isinstance(meta, Tag):
        value = meta.get("content")
        if value:
            value = _norm_ws(_attr_value(value))
            if _is_translatable_text(value) and (not cap or len(segments) < cap):
                seg_id = next_id()
                meta["data-seg-attr-content"] = seg_id
                segments.append(
                    Segment(
                        segment_id=seg_id,
                        page_url=page_url,
                        html_path=_html_path(meta),
                        source_text=value,
                        contains_html=False,
                        placeholders=find_placeholders(value),
                        links=find_urls(value),
                        kind="attr",
                        attr_name="content",
                    )
                )

    annotated_path = annotated / f"{page_short}.html"
    annotated_path.write_text(str(soup), encoding="utf-8")

    for seg in segments:
        seg.page_cache_path = str(annotated_path)

    return segments, str(soup), str(annotated_path)
