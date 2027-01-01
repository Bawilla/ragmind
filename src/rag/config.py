"""Runtime configuration, read from environment variables (and .env).

Every knob the pipeline or the evaluation harness varies lives here, so a
config is fully described by its environment. Field names map to upper-case
env vars (``top_k`` <- ``TOP_K``, ``use_bm25`` <- ``USE_BM25``, ...).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

# Repository root: src/rag/config.py -> parents[2]
ROOT_DIR = Path(__file__).resolve().parents[2]

ChunkStrategy = Literal["recursive", "section"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(ROOT_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ── LLM ──────────────────────────────────────────────────────────────────
    groq_model: str = "openai/gpt-oss-20b"
    llm_temperature: float = 0.0
    # gpt-oss reasoning models: hide reasoning so streaming yields answer tokens
    reasoning_effort: Literal["low", "medium", "high"] = "low"
    llm_max_retries: int = 4  # attempts on HTTP 429 (exponential backoff)
    llm_min_interval_s: float = 0.0  # throttle between LLM calls (evals set this)
    llm_tpm_limit: int = 0  # client-side tokens-per-minute budget (0 = off; Groq free: 8000)
    # Comma-separated Groq models to use when groq_model hits its daily request cap
    # (Groq's caps are per model). Empty = no fallback; the Docker image sets one, evals don't.
    groq_fallback_models: str = ""

    # ── Retrieval ────────────────────────────────────────────────────────────
    top_k: int = 5
    max_rewrites: int = 2
    # Defaults chosen by the retrieval ablation (evals/RESULTS.md): BM25 + dense fused
    # with RRF, then an ONNX cross-encoder reranks the fused candidates.
    use_bm25: bool = True
    use_reranker: bool = True
    candidate_k: int = 20  # candidates per retriever before fusion / reranking
    rrf_k: int = 60
    reranker_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    web_fallback: bool = True
    # Refuse without generating when the best retrieval score is below this (0 = off).
    # The scale depends on the retriever (reranker: sigmoid of the cross-encoder logit).
    # 0.70 was chosen by evals/sweep_refusal.py on the shipped config (evals/REFUSAL.md).
    refusal_threshold: float = 0.70
    # When the gate would refuse, rewrite the question once into the papers' vocabulary,
    # retrieve again and refuse only if that also scores below the threshold. Casual
    # phrasings otherwise get refused (evals/results/2026-12-05_refusal_paraphrase_probe.md).
    rescue_rewrite: bool = True
    web_max_results: int = 3

    # ── Chunking / indexing ──────────────────────────────────────────────────
    chunk_strategy: ChunkStrategy = "recursive"
    chunk_size: int = 800
    chunk_overlap: int = 100
    clean_text: bool = False  # normalise PDF text (de-hyphenate, collapse spaces)
    embed_model: str = "all-MiniLM-L6-v2"  # ONNX export shipped with chromadb
    collection_name: str = "langchain"

    # ── Paths ────────────────────────────────────────────────────────────────
    papers_dir: Path = ROOT_DIR / "papers"
    papers_manifest: Path = ROOT_DIR / "papers.txt"
    chroma_dir: Path = ROOT_DIR / "chroma_db"
    static_dir: Path = ROOT_DIR / "static"

    # ── Feature flags ────────────────────────────────────────────────────────
    # Off by default so strangers can't add PDFs to the public demo's index.
    enable_upload: bool = False
    enable_tracking: bool = True  # optional MLflow / SageMaker / Evidently hooks
    # In-memory LRU cache for identical (question, config) answers on the demo
    answer_cache_size: int = 256  # 0 disables it
    answer_cache_ttl_s: float = 3600.0

    def chunking_signature(self) -> dict[str, object]:
        """The settings that change chunk boundaries (part of the index version)."""
        return {
            "strategy": self.chunk_strategy,
            "size": self.chunk_size,
            "overlap": self.chunk_overlap,
            "clean": self.clean_text,
        }


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Process-wide settings (cached). Tests build ``Settings(...)`` directly."""
    return Settings()
