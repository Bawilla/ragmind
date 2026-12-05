"""Retriever interface shared by dense, BM25, hybrid and reranking retrievers."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Protocol, runtime_checkable


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: str
    text: str
    source: str
    page: int
    score: float  # higher is better; scale depends on the retriever
    retriever: str = "dense"

    def with_score(self, score: float, retriever: str) -> RetrievedChunk:
        return replace(self, score=score, retriever=retriever)


@runtime_checkable
class Retriever(Protocol):
    name: str

    def retrieve(self, query: str, k: int) -> list[RetrievedChunk]:
        """Return up to ``k`` chunks, best first."""
        ...
