"""Chunking with deterministic chunk ids."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def make_chunk_id(source: str, page: int, text: str) -> str:
    """Stable id: the same (source, page, text) always maps to the same id."""
    h = hashlib.sha256(f"{source}\x1f{page}\x1f{text}".encode()).hexdigest()
    return h[:32]


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    text: str
    source: str
    page: int
    metadata: dict[str, object] = field(default_factory=dict)

    def to_document(self) -> Document:
        meta: dict[str, object] = {
            **self.metadata,
            "source": self.source,
            "page": self.page,
            "chunk_id": self.chunk_id,
        }
        return Document(page_content=self.text, metadata=meta)


def split_recursive(docs: list[Document], chunk_size: int, chunk_overlap: int) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return splitter.split_documents(docs)


def chunk_documents(
    docs: list[Document],
    strategy: str = "recursive",
    chunk_size: int = 800,
    chunk_overlap: int = 100,
) -> list[Chunk]:
    """Split page Documents into Chunks with deterministic ids.

    Exact duplicates (same source, page and text) collapse to one chunk, so a
    batch never carries the same id twice.
    """
    if strategy == "recursive":
        pieces = split_recursive(docs, chunk_size, chunk_overlap)
    elif strategy == "section":
        from rag.ingestion.sections import split_sections

        pieces = split_sections(docs, chunk_size, chunk_overlap)
    else:
        raise ValueError(f"Unknown chunk strategy: {strategy!r}")

    chunks: dict[str, Chunk] = {}
    for d in pieces:
        source = str(d.metadata.get("source", "unknown"))
        page = int(d.metadata.get("page", 0))
        cid = make_chunk_id(source, page, d.page_content)
        if cid not in chunks:
            extra = {k: v for k, v in d.metadata.items() if k not in ("source", "page")}
            chunks[cid] = Chunk(cid, d.page_content, source, page, extra)
    return list(chunks.values())
