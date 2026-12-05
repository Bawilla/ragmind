"""Hybrid retrieval: reciprocal rank fusion of several retrievers."""

from __future__ import annotations

from collections.abc import Sequence

from rag.retrieval.base import RetrievedChunk, Retriever


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[RetrievedChunk]], k: int = 60
) -> list[RetrievedChunk]:
    """Fuse ranked lists: score(d) = sum over lists of 1 / (k + rank_d).

    Ties keep the order in which chunks were first seen (first list first).
    """
    scores: dict[str, float] = {}
    first: dict[str, RetrievedChunk] = {}
    for ranking in rankings:
        for rank, chunk in enumerate(ranking, 1):
            scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + 1.0 / (k + rank)
            first.setdefault(chunk.chunk_id, chunk)
    order = sorted(scores, key=lambda cid: -scores[cid])  # stable for ties
    return [first[cid].with_score(scores[cid], "rrf") for cid in order]


class HybridRetriever:
    """Retrieve ``candidate_k`` from each retriever and fuse them with RRF."""

    name = "hybrid"

    def __init__(
        self, retrievers: Sequence[Retriever], candidate_k: int = 20, rrf_k: int = 60
    ) -> None:
        self.retrievers = list(retrievers)
        self.candidate_k = candidate_k
        self.rrf_k = rrf_k

    def retrieve(self, query: str, k: int) -> list[RetrievedChunk]:
        rankings = [r.retrieve(query, max(k, self.candidate_k)) for r in self.retrievers]
        return reciprocal_rank_fusion(rankings, self.rrf_k)[:k]
