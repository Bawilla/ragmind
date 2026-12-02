"""DuckDuckGo web search fallback."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class WebResult:
    title: str
    body: str
    url: str


def web_search(query: str, max_results: int = 3) -> list[WebResult]:
    """Search the web; returns [] on any error (the caller treats that as no results)."""
    try:
        from ddgs import DDGS

        rows = list(DDGS().text(query, max_results=max_results))
    except Exception as exc:  # network errors, rate limits, parsing changes
        print(f"  DuckDuckGo error: {exc}")
        return []
    return [
        WebResult(str(r.get("title", "")), str(r.get("body", "")), str(r.get("href", "")))
        for r in rows
    ]


def format_web_context(results: list[WebResult]) -> str:
    return "\n\n".join(f"[Web {i}] {r.title}\n{r.body}" for i, r in enumerate(results, 1))
