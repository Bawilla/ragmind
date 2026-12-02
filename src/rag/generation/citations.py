"""Numbered context, inline [n] citations and the citation objects returned by the API."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from rag.retrieval.base import RetrievedChunk
from rag.retrieval.web import WebResult

SNIPPET_CHARS = 240
_CITE = re.compile(r"\[(\d{1,2}(?:\s*,\s*\d{1,2})*)\]")


@dataclass(frozen=True)
class Citation:
    n: int
    chunk_id: str
    source: str  # paper file name, or "web"
    page: int | None
    snippet: str
    url: str = ""

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class ContextItem:
    """One numbered entry of the prompt context: a paper chunk or a web result."""

    n: int
    text: str
    chunk: RetrievedChunk | None = None
    web: WebResult | None = None

    @property
    def label(self) -> str:
        if self.chunk is not None:
            return f"{self.chunk.source}, page {self.chunk.page + 1}"
        return f"web: {self.web.title if self.web else ''}"


def number_context(chunks: list[RetrievedChunk], web: list[WebResult]) -> list[ContextItem]:
    """Paper chunks first ([1]..[k]), then web results ([k+1]..)."""
    items = [ContextItem(i, c.text.strip(), chunk=c) for i, c in enumerate(chunks, 1)]
    start = len(items) + 1
    items += [ContextItem(start + j, f"{w.title}\n{w.body}", web=w) for j, w in enumerate(web)]
    return items


def format_context(items: list[ContextItem]) -> str:
    """Context block for the prompt. Each entry is delimited so it reads as data."""
    return "\n\n".join(
        f'<source id="{it.n}" origin="{it.label}">\n{it.text}\n</source>' for it in items
    )


def cited_numbers(answer: str) -> list[int]:
    """Citation numbers in order of first use: "[1]", "[2, 3]" -> [1, 2, 3]."""
    seen: list[int] = []
    for group in _CITE.findall(answer):
        for part in group.split(","):
            n = int(part.strip())
            if n not in seen:
                seen.append(n)
    return seen


def build_citations(answer: str, items: list[ContextItem]) -> list[Citation]:
    """Citations for the [n] markers that refer to a real context entry."""
    by_n = {it.n: it for it in items}
    out: list[Citation] = []
    for n in cited_numbers(answer):
        it = by_n.get(n)
        if it is None:
            continue  # the model cited a number that wasn't in the context
        snippet = " ".join(it.text.split())[:SNIPPET_CHARS]
        if it.chunk is not None:
            out.append(Citation(n, it.chunk.chunk_id, it.chunk.source, it.chunk.page, snippet))
        elif it.web is not None:
            out.append(Citation(n, "", "web", None, snippet, url=it.web.url))
    return out
