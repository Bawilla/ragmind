"""BM25, reciprocal rank fusion, reranking and the retriever factory (no model downloads)."""

from __future__ import annotations

from typing import Any

from rag.ingestion.chunking import Chunk
from rag.retrieval.base import RetrievedChunk
from rag.retrieval.bm25 import BM25Retriever, tokenize
from rag.retrieval.hybrid import HybridRetriever, reciprocal_rank_fusion
from rag.retrieval.rerank import CrossEncoder, RerankingRetriever, sigmoid

CHUNKS = [
    Chunk(
        "a", "Corrective retrieval augmented generation uses a retrieval evaluator.", "crag.pdf", 1
    ),
    Chunk(
        "b", "Self-RAG generates reflection tokens to critique its own output.", "selfrag.pdf", 2
    ),
    Chunk(
        "c",
        "Lost in the middle: models ignore information in the middle of long contexts.",
        "litm.pdf",
        0,
    ),
    Chunk("d", "BM25 is a sparse lexical retriever used as a baseline.", "rag.pdf", 6),
]


def rc(cid: str, score: float = 0.0) -> RetrievedChunk:
    return RetrievedChunk(cid, f"text {cid}", f"{cid}.pdf", 0, score)


class ListRetriever:
    def __init__(self, name: str, ids: list[str]) -> None:
        self.name = name
        self.ids = ids
        self.asked_k: list[int] = []

    def retrieve(self, query: str, k: int) -> list[RetrievedChunk]:
        self.asked_k.append(k)
        return [rc(i) for i in self.ids[:k]]


def test_tokenize_drops_stopwords_and_keeps_hyphenated_terms():
    assert tokenize("What is Self-RAG and the BM25 baseline?") == ["self-rag", "bm25", "baseline"]


def test_bm25_ranks_lexical_match_first():
    hits = BM25Retriever(CHUNKS).retrieve("reflection tokens self-rag", 2)
    assert hits[0].chunk_id == "b" and hits[0].retriever == "bm25"
    assert hits[0].score > hits[1].score


def test_rrf_rewards_agreement():
    fused = reciprocal_rank_fusion([[rc("x"), rc("y"), rc("z")], [rc("y"), rc("z"), rc("x")]], k=60)
    assert [c.chunk_id for c in fused] == ["y", "x", "z"]
    assert fused[0].score == 1 / 61 + 1 / 62
    assert all(c.retriever == "rrf" for c in fused)


def test_rrf_includes_items_from_either_list():
    fused = reciprocal_rank_fusion([[rc("x")], [rc("y")]])
    assert {c.chunk_id for c in fused} == {"x", "y"}


def test_hybrid_pulls_candidate_k_from_each_retriever():
    dense, sparse = ListRetriever("dense", list("abcdef")), ListRetriever("bm25", list("fedcba"))
    hits = HybridRetriever([dense, sparse], candidate_k=4).retrieve("q", 2)
    assert dense.asked_k == [4] and sparse.asked_k == [4]
    assert len(hits) == 2


class FakeEncoder:
    def score(self, query: str, passages: list[str]) -> list[float]:
        return [float(p.endswith("c")) * 5 - 1 for p in passages]  # "text c" wins


class _Enc:
    def __init__(self, ids: list[int]) -> None:
        self.ids = ids
        self.attention_mask = [1] * len(ids)
        self.type_ids = [0] * len(ids)


class _FakeTokenizer:
    def encode_batch(self, pairs: list[tuple[str, str]]) -> list[_Enc]:
        return [_Enc([int(p)]) for _, p in pairs]  # one token: the passage's number


class _FakeSession:
    def __init__(self) -> None:
        self.batch_sizes: list[int] = []

    def run(self, _outputs: object, feeds: dict[str, Any]) -> list[Any]:
        ids = feeds["input_ids"]
        self.batch_sizes.append(len(ids))
        return [ids.astype(float) * 10]  # logit = 10 * the passage's number, shape (n, 1)


def _encoder(batch_size: int) -> tuple[CrossEncoder, _FakeSession]:
    enc = object.__new__(CrossEncoder)  # skip loading a model
    session = _FakeSession()
    enc.tokenizer, enc.session, enc.batch_size = _FakeTokenizer(), session, batch_size  # type: ignore[assignment]
    enc.input_names = {"input_ids", "attention_mask"}
    return enc, session


def test_cross_encoder_scores_in_small_batches_and_keeps_order():
    enc, session = _encoder(batch_size=4)
    passages = [str(i) for i in range(10)]
    assert enc.score("q", passages) == [10.0 * i for i in range(10)]
    assert session.batch_sizes == [4, 4, 2]


def test_cross_encoder_handles_no_passages():
    enc, session = _encoder(batch_size=4)
    assert enc.score("q", []) == [] and session.batch_sizes == []


def test_reranker_reorders_and_scores_with_sigmoid():
    base = ListRetriever("dense", list("abcd"))
    hits = RerankingRetriever(base, FakeEncoder(), candidate_k=4).retrieve("q", 2)  # type: ignore[arg-type]
    assert base.asked_k == [4]
    assert hits[0].chunk_id == "c" and hits[0].retriever == "rerank"
    assert abs(hits[0].score - sigmoid(4.0)) < 1e-9 and len(hits) == 2


def test_build_retriever_stacks_components(monkeypatch):
    from types import SimpleNamespace

    import rag.retrieval.rerank as rr
    from rag.config import Settings
    from rag.runtime import build_retriever

    monkeypatch.setattr(rr, "load_model_dir", lambda repo: "unused")
    monkeypatch.setattr(rr, "CrossEncoder", lambda path: FakeEncoder())
    index = SimpleNamespace(vectorstore=object(), chunks=CHUNKS)
    plain = build_retriever(Settings(_env_file=None, use_bm25=False, use_reranker=False), index)  # type: ignore[arg-type]
    assert plain.name == "dense"
    hybrid = build_retriever(Settings(_env_file=None, use_bm25=True, use_reranker=False), index)  # type: ignore[arg-type]
    assert hybrid.name == "hybrid"
    full = build_retriever(Settings(_env_file=None, use_bm25=True, use_reranker=True), index)  # type: ignore[arg-type]
    assert full.name == "rerank" and full.base.name == "hybrid"  # type: ignore[attr-defined]
