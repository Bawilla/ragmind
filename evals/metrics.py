"""Retrieval metrics over gold (file, page) pairs. No LLM involved."""

from __future__ import annotations

import math
from collections.abc import Sequence

Page = tuple[str, int]


def hits(retrieved: Sequence[Page], gold: set[Page]) -> list[int]:
    """1 if the retrieved chunk comes from a gold page, else 0 (in rank order)."""
    return [1 if p in gold else 0 for p in retrieved]


def recall_at_k(retrieved: Sequence[Page], gold: set[Page], k: int) -> float:
    """Fraction of gold pages covered by at least one of the top-k chunks."""
    if not gold:
        return float("nan")
    return len(set(retrieved[:k]) & gold) / len(gold)


def mrr(retrieved: Sequence[Page], gold: set[Page]) -> float:
    for rank, p in enumerate(retrieved, 1):
        if p in gold:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved: Sequence[Page], gold: set[Page], k: int, n_relevant: int) -> float:
    """Binary-relevance nDCG@k.

    ``n_relevant`` is how many chunks in the whole index come from gold pages,
    so the ideal ranking puts min(k, n_relevant) relevant chunks first.
    """
    rel = hits(retrieved[:k], gold)
    dcg = sum(r / math.log2(i + 2) for i, r in enumerate(rel))
    ideal = min(k, n_relevant)
    idcg = sum(1 / math.log2(i + 2) for i in range(ideal))
    return dcg / idcg if idcg > 0 else 0.0


def precision_at_k(retrieved: Sequence[Page], gold: set[Page], k: int) -> float:
    top = retrieved[:k]
    return sum(hits(top, gold)) / len(top) if top else 0.0
