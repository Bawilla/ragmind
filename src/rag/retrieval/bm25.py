"""BM25 keyword retrieval over the same chunks as the dense index."""

from __future__ import annotations

import re

from rag.ingestion.chunking import Chunk
from rag.retrieval.base import RetrievedChunk

_TOKEN = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*")
_STOP = frozenset(
    "a an and are as at be by can do does for from has have how in is it its of on or that the "
    "their them these this to was we what when where which while who why will with".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


class BM25Retriever:
    """Okapi BM25 (rank_bm25). Built from the index's chunks.jsonl at startup.

    Building over ~600 chunks takes well under a second, so the tokenised
    corpus isn't persisted separately.
    """

    name = "bm25"

    def __init__(self, chunks: list[Chunk]) -> None:
        from rank_bm25 import BM25Okapi

        self.chunks = chunks
        self.bm25 = BM25Okapi([tokenize(c.text) for c in chunks])

    def retrieve(self, query: str, k: int) -> list[RetrievedChunk]:
        scores = self.bm25.get_scores(tokenize(query))
        order = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
        return [
            RetrievedChunk(
                chunk_id=self.chunks[i].chunk_id,
                text=self.chunks[i].text.strip(),
                source=self.chunks[i].source,
                page=self.chunks[i].page,
                score=float(scores[i]),
                retriever=self.name,
            )
            for i in order
        ]
