"""Fetch website pages and persist raw HTML for replay."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import requests

from .utils import ensure_dir, env_int, short_hash


USER_AGENT = (
    "Mozilla/5.0 (compatible; DerivTranslationPipeline/1.0; +https://deriv.com)"
)

OFFLINE_FIXTURE = """<!DOCTYPE html>
<html lang="en">
<head>
  <title>Deriv | Online trading platform — placeholder fixture</title>
  <meta name="description" content="Deriv offers CFDs, Forex, and Synthetic Indices on Deriv MT5, Deriv X, Deriv Bot, and SmartTrader.">
</head>
<body>
  <header><nav><a href="/markets/">Markets</a> <a href="/trading-platforms/">Trading platforms</a></nav></header>
  <main>
    <h1>Trade Forex, Synthetic Indices, and CFDs on Deriv</h1>
    <p>Open an account in minutes. Trade <strong>over 200 instruments</strong> with <a href="/why-deriv/">low spreads</a> and tight execution.</p>
    <p>Use <em>Deriv MT5</em>, <em>Deriv X</em>, or <em>Deriv Bot</em> to automate strategies.</p>
    <a class="cta" href="/signup/">Create free account</a>
    <img src="/img/hero.png" alt="Deriv trading platform on multiple devices" />
    <h2>Why traders choose Deriv</h2>
    <ul>
      <li>Tight spreads on Forex and Synthetic Indices.</li>
      <li>Multipliers let you amplify returns with limited risk.</li>
      <li>Available on web, mobile, and desktop.</li>
    </ul>
  </main>
  <footer><p>Deriv is regulated in multiple jurisdictions.</p></footer>
</body>
</html>
"""


@dataclass
class FetchedPage:
    url: str
    html: str
    status: int
    cache_path: str
    bytes_len: int
    used_offline_fixture: bool = False


def _cache_path(cache_dir: Path, url: str) -> Path:
    return cache_dir / f"{short_hash(url, 16)}.html"


def fetch_pages(
    urls: list[str],
    cache_dir: str | Path = "cache/pages",
    timeout: Optional[int] = None,
    allow_offline_fallback: bool = True,
) -> list[FetchedPage]:
    """Fetch each URL, save raw HTML to cache. Re-uses cached HTML when present."""
    cache = ensure_dir(cache_dir)
    timeout = timeout or env_int("REQUEST_TIMEOUT", 30)
    out: list[FetchedPage] = []
    headers = {
        "User-Agent": USER_AGENT,
        "Accept": "text/html,application/xhtml+xml",
        "Accept-Language": "en-US,en;q=0.9",
    }

    for url in urls:
        target = _cache_path(cache, url)
        if target.exists() and target.stat().st_size > 0:
            html = target.read_text(encoding="utf-8", errors="replace")
            out.append(
                FetchedPage(
                    url=url,
                    html=html,
                    status=200,
                    cache_path=str(target),
                    bytes_len=len(html.encode("utf-8")),
                )
            )
            continue

        try:
            resp = requests.get(url, headers=headers, timeout=timeout)
            resp.raise_for_status()
            html = resp.text
            target.write_text(html, encoding="utf-8")
            out.append(
                FetchedPage(
                    url=url,
                    html=html,
                    status=resp.status_code,
                    cache_path=str(target),
                    bytes_len=len(html.encode("utf-8")),
                )
            )
        except Exception as exc:
            if allow_offline_fallback:
                fallback = OFFLINE_FIXTURE
                target.write_text(fallback, encoding="utf-8")
                print(
                    f"[fetcher] WARN  {url}: network fetch failed ({exc.__class__.__name__}: {exc}). "
                    f"Using offline fixture so the pipeline can still run."
                )
                out.append(
                    FetchedPage(
                        url=url,
                        html=fallback,
                        status=0,
                        cache_path=str(target),
                        bytes_len=len(fallback.encode("utf-8")),
                        used_offline_fixture=True,
                    )
                )
            else:
                raise

    return out
