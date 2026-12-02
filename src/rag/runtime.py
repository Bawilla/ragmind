"""Wires settings, index, retriever, LLM and pipeline together."""

from __future__ import annotations

from dataclasses import dataclass

from rag.config import Settings
from rag.generation.llm import LLMClient
from rag.indexing.index import Index, load_or_build_index
from rag.pipeline import CragPipeline
from rag.retrieval.base import Retriever
from rag.retrieval.dense import DenseRetriever


@dataclass
class Runtime:
    settings: Settings
    index: Index | None
    retriever: Retriever
    llm: LLMClient
    pipeline: CragPipeline


def build_retriever(settings: Settings, index: Index) -> Retriever:
    """Dense, optionally fused with BM25 (RRF), optionally reranked by a cross-encoder."""
    retriever: Retriever = DenseRetriever(index.vectorstore)
    if settings.use_bm25:
        from rag.retrieval.bm25 import BM25Retriever
        from rag.retrieval.hybrid import HybridRetriever

        retriever = HybridRetriever(
            [retriever, BM25Retriever(index.chunks)], settings.candidate_k, settings.rrf_k
        )
    if settings.use_reranker:
        from rag.retrieval.rerank import CrossEncoder, RerankingRetriever, load_model_dir

        encoder = CrossEncoder(load_model_dir(settings.reranker_model))
        retriever = RerankingRetriever(retriever, encoder, settings.candidate_k)
    return retriever


def load_index(settings: Settings) -> Index:
    from rag.indexing.embeddings import OnnxMiniLMEmbeddings

    return load_or_build_index(settings, OnnxMiniLMEmbeddings())


def build_runtime(settings: Settings, index: Index | None = None) -> Runtime:
    index = index or load_index(settings)
    retriever = build_retriever(settings, index)
    llm = LLMClient.from_settings(settings)
    return Runtime(settings, index, retriever, llm, CragPipeline(settings, retriever, llm))
