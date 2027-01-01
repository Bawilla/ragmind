"""Routing on a small Chroma index with the real all-MiniLM-L6-v2 embeddings.

The LLM and the web search are faked. The ONNX embedding model (~80 MB) lives in
~/.cache/chroma; these tests skip when it isn't there, unless RAG_MODEL_TESTS=1 (CI sets
it and caches the model), in which case chromadb downloads it.

The retriever is dense only, so the gate here is on cosine similarity, not on the shipped
reranker's sigmoid score. 0.30 sits between the in-scope questions' best matches
(0.32-0.61 on these chunks) and the off-topic ones' (at most 0.11).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest

from rag.config import Settings
from rag.generation.llm import LLMClient
from rag.generation.prompts import OFF_TOPIC_ANSWER
from rag.ingestion.chunking import Chunk, make_chunk_id
from rag.pipeline import CragPipeline
from rag.retrieval.dense import DenseRetriever
from rag.retrieval.web import WebResult

MODEL_DIR = Path.home() / ".cache" / "chroma" / "onnx_models" / "all-MiniLM-L6-v2"
pytestmark = pytest.mark.skipif(
    not MODEL_DIR.exists() and os.environ.get("RAG_MODEL_TESTS") != "1",
    reason="ONNX MiniLM not cached (set RAG_MODEL_TESTS=1 to download it)",
)

THRESHOLD = 0.30
TEXTS = {
    "self_rag.pdf": (
        "Self-RAG trains a language model to decide when to retrieve by generating a Retrieve "
        "reflection token; retrieval happens on demand only when the model predicts it is needed."
    ),
    "corrective_rag.pdf": (
        "Corrective RAG (CRAG) uses a lightweight retrieval evaluator to judge whether retrieved "
        "documents are correct, incorrect or ambiguous, and falls back to web search when "
        "retrieval is poor."
    ),
    "lost_in_the_middle.pdf": (
        "Lost in the middle: language models use information at the beginning or end of a long "
        "input context best, and performance degrades when the relevant information is in the "
        "middle."
    ),
    "rag_original.pdf": (
        "Retrieval-augmented generation combines a parametric seq2seq generator with a "
        "non-parametric dense vector index of Wikipedia accessed by a neural retriever."
    ),
}
IN_SCOPE = [
    "How does Self-RAG decide when to retrieve?",
    "What problem does Corrective RAG solve?",
    "What is the lost in the middle effect?",
]
OFF_TOPIC = ["What is wrong today", "best pizza in Berlin"]


@pytest.fixture(scope="module")
def embeddings() -> Any:
    from rag.indexing.embeddings import OnnxMiniLMEmbeddings

    return OnnxMiniLMEmbeddings()


@pytest.fixture(scope="module")
def store(tmp_path_factory: pytest.TempPathFactory, embeddings: Any) -> Any:
    from rag.indexing.index import _open_store, upsert_chunks

    settings = Settings(
        _env_file=None, chroma_dir=tmp_path_factory.mktemp("chroma"), collection_name="test-routing"
    )
    vs = _open_store(settings, embeddings)
    chunks = [Chunk(make_chunk_id(src, 0, t), t, src, 0, {}) for src, t in TEXTS.items()]
    upsert_chunks(vs, chunks)
    return vs


class CountingRetriever(DenseRetriever):
    def __init__(self, vectorstore: Any) -> None:
        super().__init__(vectorstore)
        self.queries: list[str] = []

    def retrieve(self, query: str, k: int) -> Any:
        self.queries.append(query)
        return super().retrieve(query, k)


def make(store: Any, fake_chat_factory: Any, replies: list[Any], **kw: Any) -> Any:
    settings = Settings(
        _env_file=None, enable_tracking=False, refusal_threshold=THRESHOLD, top_k=2, **kw
    )
    chat = fake_chat_factory(replies)
    retriever = CountingRetriever(store)
    return CragPipeline(settings, retriever, LLMClient(chat, "m")), chat, retriever


def test_dense_score_is_the_unclamped_cosine(store: Any, embeddings: Any) -> None:
    import numpy as np

    q = "What is wrong today"
    qv = np.array(embeddings.embed_query(q))
    expected = {
        src: float(qv @ np.array(v))
        for src, v in zip(TEXTS, embeddings.embed_documents(list(TEXTS.values())), strict=True)
    }
    got = {c.source: c.score for c in DenseRetriever(store).retrieve(q, len(TEXTS))}
    for src, cos in expected.items():
        assert got[src] == pytest.approx(cos, abs=1e-4)
    assert min(got.values()) < 0  # a real negative cosine survives, not clamped to 0


@pytest.mark.parametrize("question", IN_SCOPE)
def test_in_scope_question_passes_the_gate_and_is_answered_from_the_papers(
    store: Any, fake_chat_factory: Any, question: str
) -> None:
    p, chat, retriever = make(
        store, fake_chat_factory, ['["relevant", "relevant"]', "Answer [1]."], web_fallback=False
    )
    res = p.run(question)
    assert res.top_score is not None and res.top_score >= THRESHOLD
    assert not res.refused and res.tool_used == "retrieval" and res.citations
    assert len(chat.calls) == 2 and len(retriever.queries) == 1  # grade + answer, no scope call


@pytest.mark.parametrize("question", OFF_TOPIC)
def test_off_topic_question_gets_the_scope_reply_without_rescue_retrieval(
    store: Any, fake_chat_factory: Any, question: str
) -> None:
    p, chat, retriever = make(store, fake_chat_factory, ["off_topic"])
    res = p.run(question)
    assert res.top_score is not None and res.top_score < THRESHOLD
    assert res.off_topic and res.answer == OFF_TOPIC_ANSWER and res.tool_used == "none"
    assert retriever.queries == [question] and len(chat.calls) == 1


def test_in_scope_question_the_papers_dont_cover_reaches_web_search(
    store: Any, fake_chat_factory: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    searched: list[str] = []
    web = [WebResult("MMLU-Pro results", "Self-RAG was not evaluated on MMLU-Pro.", "https://x")]
    monkeypatch.setattr("rag.pipeline.web_search", lambda q, n: searched.append(q) or web)
    p, _, _ = make(
        store,
        fake_chat_factory,
        ['["irrelevant", "irrelevant"]', "According to a web result [1], ..."],
        web_fallback=True,
    )
    q = "How does Self-RAG score on MMLU-Pro?"
    res = p.run(q)
    assert res.top_score is not None and res.top_score >= THRESHOLD  # close to the papers
    assert searched == [q] and res.tool_used == "web_search" and not res.refused
    assert res.citations and res.citations[0].source == "web"


def test_in_scope_low_score_question_is_still_refused_after_rescue(
    store: Any, fake_chat_factory: Any
) -> None:
    p, chat, retriever = make(store, fake_chat_factory, ["in_scope", "GraphRAG knowledge graph"])
    res = p.run("What does GraphRAG do with knowledge graphs?")
    assert res.refused and res.refusal_reason == "low_retrieval_score" and not res.off_topic
    assert len(retriever.queries) == 2 and len(chat.calls) == 2
