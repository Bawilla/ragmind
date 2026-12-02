"""Chunk ids, index manifest/versioning and idempotent ingestion (real Chroma, fake PDFs)."""

from __future__ import annotations

from pathlib import Path

import pytest
from langchain_core.documents import Document

from rag.config import Settings
from rag.indexing import index as index_mod
from rag.ingestion.chunking import chunk_documents, make_chunk_id
from rag.ingestion.loader import clean_text
from rag.ingestion.sections import is_heading, split_page_into_sections

PAGES = [
    Document(
        page_content="1 Introduction\nRetrieval augmented generation combines a retriever "
        "with a generator. " * 8,
        metadata={"source": "paper_a.pdf", "page": 0},
    ),
    Document(
        page_content="2 Method\nCorrective RAG grades retrieved documents and falls back to "
        "web search when they are irrelevant. " * 8,
        metadata={"source": "paper_a.pdf", "page": 1},
    ),
]


def test_chunk_ids_are_deterministic():
    a = chunk_documents(PAGES, "recursive", 200, 20)
    b = chunk_documents(PAGES, "recursive", 200, 20)
    assert [c.chunk_id for c in a] == [c.chunk_id for c in b]
    assert len({c.chunk_id for c in a}) == len(a)
    assert a[0].chunk_id == make_chunk_id("paper_a.pdf", 0, a[0].text)


def test_duplicate_pages_collapse_to_one_chunk_set():
    once = chunk_documents(PAGES, "recursive", 200, 20)
    twice = chunk_documents(PAGES + PAGES, "recursive", 200, 20)
    assert [c.chunk_id for c in once] == [c.chunk_id for c in twice]


def test_clean_text():
    assert clean_text("retrie-\nval  is\x00 good \n next") == "retrieval is good\nnext"


def test_section_headings():
    assert is_heading("3 Method")
    assert is_heading("4.2 Results on PopQA")
    assert is_heading("References")
    assert not is_heading("We use 3 retrievers.")
    assert not is_heading("12 34 56 78")
    pieces = split_page_into_sections("intro text\n2 Method\nbody one\n3 Results\nbody two")
    assert [h for h, _ in pieces] == ["", "2 Method", "3 Results"]


def test_section_strategy_keeps_pages_and_headings():
    chunks = chunk_documents(PAGES, "section", 300, 30)
    assert {c.page for c in chunks} == {0, 1}
    assert any(c.metadata.get("section") == "2 Method" for c in chunks)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    manifest = tmp_path / "papers.txt"
    manifest.write_text("0000.00001  paper_a.pdf\n", encoding="utf-8")
    return Settings(
        _env_file=None,
        papers_dir=tmp_path / "papers",
        papers_manifest=manifest,
        chroma_dir=tmp_path / "chroma_db",
        chunk_size=200,
        chunk_overlap=20,
    )


@pytest.fixture
def fake_pdfs(monkeypatch):
    def fake_load_papers(papers_dir, manifest=None, clean=False):
        return list(PAGES)

    def fake_load_pdf(path, source_name=None, clean=False):
        name = source_name or Path(path).name
        return [
            Document(page_content=d.page_content, metadata={**d.metadata, "source": name})
            for d in PAGES
        ]

    monkeypatch.setattr(index_mod, "load_papers", fake_load_papers)
    monkeypatch.setattr(index_mod, "load_pdf", fake_load_pdf)


def test_build_writes_manifest_and_chunks(settings, fake_pdfs, hash_embeddings):
    idx = index_mod.build_index(settings, hash_embeddings)
    manifest = index_mod.read_manifest(settings.chroma_dir)
    assert manifest is not None
    assert manifest["index_version"] == idx.index_version
    assert manifest["n_chunks"] == len(idx.chunks) == idx.vectorstore._collection.count()
    assert len(index_mod.read_chunks(settings.chroma_dir)) == len(idx.chunks)


def test_load_reuses_index_when_version_matches(settings, fake_pdfs, hash_embeddings, monkeypatch):
    first = index_mod.load_or_build_index(settings, hash_embeddings)
    calls = []
    monkeypatch.setattr(index_mod, "build_index", lambda *a: calls.append(1))
    second = index_mod.load_or_build_index(settings, hash_embeddings)
    assert calls == [] and second.index_version == first.index_version
    assert len(second.chunks) == len(first.chunks)


def test_index_rebuilds_when_chunking_changes(settings, fake_pdfs, hash_embeddings):
    first = index_mod.load_or_build_index(settings, hash_embeddings)
    changed = settings.model_copy(update={"chunk_size": 80, "chunk_overlap": 10})
    second = index_mod.load_or_build_index(changed, hash_embeddings)
    assert second.index_version != first.index_version
    assert len(second.chunks) > len(first.chunks)
    # the old chunks are gone: the collection holds exactly the new set
    assert second.vectorstore._collection.count() == len(second.chunks)
    stored = set(second.vectorstore._collection.get()["ids"])
    assert stored == {c.chunk_id for c in second.chunks}


def test_index_version_tracks_papers_manifest(settings):
    v1 = index_mod.compute_index_version(settings)
    settings.papers_manifest.write_text("0000.00002  paper_b.pdf\n", encoding="utf-8")
    assert index_mod.compute_index_version(settings) != v1


def test_ingesting_same_pdf_twice_adds_no_duplicates(settings, fake_pdfs, hash_embeddings):
    idx = index_mod.build_index(settings, hash_embeddings)
    before = idx.vectorstore._collection.count()

    added_first = index_mod.ingest_pdf(idx, Path("x.pdf"), "upload.pdf", settings)
    after_first = idx.vectorstore._collection.count()
    added_again = index_mod.ingest_pdf(idx, Path("x.pdf"), "upload.pdf", settings)

    assert added_first > 0 and after_first == before + added_first
    assert added_again == 0
    assert idx.vectorstore._collection.count() == after_first
    assert len(idx.chunks) == after_first


def test_dense_retriever_returns_chunk_ids(settings, fake_pdfs, hash_embeddings):
    from rag.retrieval.dense import DenseRetriever

    idx = index_mod.build_index(settings, hash_embeddings)
    hits = DenseRetriever(idx.vectorstore).retrieve("corrective rag web search", 2)
    assert len(hits) == 2
    assert all(h.chunk_id in idx.by_id for h in hits)
    assert hits[0].page == 1 and hits[0].score >= hits[1].score
