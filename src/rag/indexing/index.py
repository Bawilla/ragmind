"""Chroma index: build, load, version and upsert.

The index directory holds three things:
  * the Chroma store itself,
  * ``chunks.jsonl``  — every chunk (id, text, source, page, metadata), used by
    BM25 and the evaluation harness without touching Chroma,
  * ``index_manifest.json`` — ``index_version`` plus what it was built from.

``index_version`` hashes papers.txt, the chunking settings and the embedding
model. When it changes, the index is rebuilt from scratch on the next load.
Upserts are keyed by deterministic chunk ids, so ingesting the same PDF twice
adds nothing.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rag.config import Settings
from rag.ingestion.chunking import Chunk, chunk_documents
from rag.ingestion.loader import load_papers, load_pdf

if TYPE_CHECKING:
    from langchain_community.vectorstores import Chroma
    from langchain_core.embeddings import Embeddings

MANIFEST_NAME = "index_manifest.json"
CHUNKS_NAME = "chunks.jsonl"
UPSERT_BATCH = 1000


def compute_index_version(settings: Settings) -> str:
    manifest_text = (
        settings.papers_manifest.read_text(encoding="utf-8")
        if settings.papers_manifest.exists()
        else ""
    )
    payload = json.dumps(
        {
            "papers": manifest_text,
            "chunking": settings.chunking_signature(),
            "embed_model": settings.embed_model,
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


@dataclass
class Index:
    vectorstore: Chroma
    chunks: list[Chunk]
    index_version: str
    directory: Path
    by_id: dict[str, Chunk] = field(init=False)

    def __post_init__(self) -> None:
        self.by_id = {c.chunk_id: c for c in self.chunks}

    def add_chunks(self, new: list[Chunk]) -> int:
        """Upsert chunks; return how many were not already in the index."""
        fresh = [c for c in new if c.chunk_id not in self.by_id]
        upsert_chunks(self.vectorstore, new)
        for c in fresh:
            self.chunks.append(c)
            self.by_id[c.chunk_id] = c
        if fresh:
            _write_chunks(self.directory, self.chunks)
        return len(fresh)


def upsert_chunks(vectorstore: Chroma, chunks: list[Chunk]) -> None:
    for i in range(0, len(chunks), UPSERT_BATCH):
        batch = chunks[i : i + UPSERT_BATCH]
        vectorstore.add_documents([c.to_document() for c in batch], ids=[c.chunk_id for c in batch])


def _write_chunks(directory: Path, chunks: list[Chunk]) -> None:
    with open(directory / CHUNKS_NAME, "w", encoding="utf-8") as f:
        for c in chunks:
            row = {
                "chunk_id": c.chunk_id,
                "source": c.source,
                "page": c.page,
                "text": c.text,
                "metadata": c.metadata,
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_chunks(directory: Path) -> list[Chunk]:
    path = directory / CHUNKS_NAME
    if not path.exists():
        return []
    out: list[Chunk] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                out.append(Chunk(r["chunk_id"], r["text"], r["source"], r["page"], r["metadata"]))
    return out


def read_manifest(directory: Path) -> dict[str, Any] | None:
    path = directory / MANIFEST_NAME
    if not path.exists():
        return None
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def _open_store(settings: Settings, embeddings: Embeddings) -> Chroma:
    from langchain_community.vectorstores import Chroma

    return Chroma(
        collection_name=settings.collection_name,
        persist_directory=str(settings.chroma_dir),
        embedding_function=embeddings,
    )


def build_index(settings: Settings, embeddings: Embeddings) -> Index:
    """(Re)build the index from the PDFs in ``settings.papers_dir``."""
    directory = settings.chroma_dir
    directory.mkdir(parents=True, exist_ok=True)
    (directory / MANIFEST_NAME).unlink(missing_ok=True)

    docs = load_papers(settings.papers_dir, settings.papers_manifest, clean=settings.clean_text)
    chunks = chunk_documents(
        docs, settings.chunk_strategy, settings.chunk_size, settings.chunk_overlap
    )
    print(f"[Index] {len(chunks)} chunks from {len({c.source for c in chunks})} PDFs")

    # Start from an empty collection (dropping it, rather than deleting files,
    # also works while another handle to the store is open).
    store = _open_store(settings, embeddings)
    store.delete_collection()
    store = _open_store(settings, embeddings)
    upsert_chunks(store, chunks)
    _write_chunks(directory, chunks)

    version = compute_index_version(settings)
    manifest = {
        "index_version": version,
        "n_chunks": len(chunks),
        "chunking": settings.chunking_signature(),
        "embed_model": settings.embed_model,
        "sources": sorted({c.source for c in chunks}),
    }
    (directory / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[Index] Saved to {directory} (index_version={version})")
    return Index(store, chunks, version, directory)


def load_or_build_index(settings: Settings, embeddings: Embeddings) -> Index:
    """Load the index if its version matches the current settings; else rebuild."""
    expected = compute_index_version(settings)
    manifest = read_manifest(settings.chroma_dir)
    if manifest and manifest.get("index_version") == expected:
        chunks = read_chunks(settings.chroma_dir)
        print(f"[Index] Loading {settings.chroma_dir} ({len(chunks)} chunks, v={expected})")
        return Index(_open_store(settings, embeddings), chunks, expected, settings.chroma_dir)
    if manifest:
        print(f"[Index] index_version changed ({manifest.get('index_version')} -> {expected})")
    return build_index(settings, embeddings)


def ingest_pdf(index: Index, path: Path, source_name: str, settings: Settings) -> int:
    """Add one PDF to a live index. Idempotent: re-ingesting adds 0 chunks."""
    docs = load_pdf(path, source_name=source_name, clean=settings.clean_text)
    chunks = chunk_documents(
        docs, settings.chunk_strategy, settings.chunk_size, settings.chunk_overlap
    )
    return index.add_chunks(chunks)


def main() -> None:
    """CLI: ``python -m rag.indexing.index`` builds (or validates) the index."""
    from rag.config import get_settings
    from rag.indexing.embeddings import OnnxMiniLMEmbeddings

    load_or_build_index(get_settings(), OnnxMiniLMEmbeddings())


if __name__ == "__main__":
    main()
