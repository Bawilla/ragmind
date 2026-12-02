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
    return DenseRetriever(index.vectorstore)


def load_index(settings: Settings) -> Index:
    from rag.indexing.embeddings import OnnxMiniLMEmbeddings

    return load_or_build_index(settings, OnnxMiniLMEmbeddings())


def build_runtime(settings: Settings, index: Index | None = None) -> Runtime:
    index = index or load_index(settings)
    retriever = build_retriever(settings, index)
    llm = LLMClient.from_settings(settings)
    return Runtime(settings, index, retriever, llm, CragPipeline(settings, retriever, llm))
