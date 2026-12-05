"""Dense retrieval over the Chroma index."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

from rag.ingestion.chunking import make_chunk_id
from rag.retrieval.base import RetrievedChunk

if TYPE_CHECKING:
    from langchain_community.vectorstores import Chroma


class DenseRetriever:
    """Cosine similarity search (all-MiniLM-L6-v2 vectors are L2-normalised)."""

    name = "dense"

    def __init__(self, vectorstore: Chroma) -> None:
        self.vectorstore = vectorstore

    def retrieve(self, query: str, k: int) -> list[RetrievedChunk]:
        results = self.vectorstore.similarity_search_with_score(query, k=k)
        out: list[RetrievedChunk] = []
        for doc, distance in results:
            source = os.path.basename(str(doc.metadata.get("source", "unknown")))
            page = int(doc.metadata.get("page", 0))
            cid = str(doc.metadata.get("chunk_id") or make_chunk_id(source, page, doc.page_content))
            # Chroma's default space is squared L2; for unit vectors cos = 1 - d/2.
            out.append(
                RetrievedChunk(
                    chunk_id=cid,
                    text=doc.page_content.strip(),
                    source=source,
                    page=page,
                    score=1.0 - float(distance) / 2.0,
                    retriever=self.name,
                )
            )
        return out
