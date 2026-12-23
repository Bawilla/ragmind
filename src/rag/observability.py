"""Per-request observability: a JSON log line, optional LangSmith trace, answer cache.

* ``log_request`` prints one JSON object per request to stdout (Render keeps
  stdout as the service log): request_id, latency, tokens, cost, chunks,
  refusal, tool used.
* ``request_trace`` opens a LangSmith trace for the request when tracing is
  configured (``LANGCHAIN_TRACING_V2=true`` and ``LANGCHAIN_API_KEY`` set) and
  is a no-op otherwise. LangChain/LangGraph runs inside it nest under it, and
  the request id, config, tokens and cost are attached as metadata.
* ``AnswerCache`` is a small in-memory LRU with a TTL for identical
  (question, config) pairs, so repeated demo questions don't spend Groq calls.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import sys
import threading
import time
from collections import OrderedDict
from collections.abc import Iterator
from typing import Any

from rag.config import Settings
from rag.pipeline import PipelineResult
from rag.pricing import cost_usd


def tracing_enabled() -> bool:
    flag = os.getenv("LANGCHAIN_TRACING_V2", os.getenv("LANGSMITH_TRACING", "false"))
    key = os.getenv("LANGCHAIN_API_KEY") or os.getenv("LANGSMITH_API_KEY")
    return flag.lower() == "true" and bool(key)


def config_fingerprint(settings: Settings) -> str:
    """Short hash of the settings that change answers (paths and flags excluded)."""
    skip = {
        "papers_dir",
        "papers_manifest",
        "chroma_dir",
        "static_dir",
        "enable_upload",
        "enable_tracking",
        "answer_cache_size",
        "answer_cache_ttl_s",
        "llm_min_interval_s",
        "llm_tpm_limit",
        "llm_max_retries",
        "groq_fallback_models",  # fallback answers aren't cached (see api.app)
    }
    dump = {k: v for k, v in settings.model_dump(mode="json").items() if k not in skip}
    return hashlib.sha256(json.dumps(dump, sort_keys=True).encode()).hexdigest()[:12]


def request_record(
    request_id: str,
    endpoint: str,
    result: PipelineResult,
    settings: Settings,
    cached: bool = False,
) -> dict[str, Any]:
    usage = result.usage
    return {
        "event": "request",
        "request_id": request_id,
        "endpoint": endpoint,
        "latency_ms": result.latency_ms,
        "tokens_in": 0 if cached else usage.input_tokens,
        "tokens_out": 0 if cached else usage.output_tokens,
        "llm_calls": 0 if cached else usage.calls,
        "cost_usd": 0.0 if cached else round(cost_usd(usage.by_model), 8),
        "n_chunks": len(result.retrieved),
        "top_score": result.top_score,
        "refused": result.refused,
        "refusal_reason": result.refusal_reason,
        "error": bool(result.error),
        "fallback_model": result.fallback_model or None,
        "tool_used": result.tool_used,
        "n_citations": len(result.citations),
        "cached": cached,
        "model": settings.groq_model,
        "config": config_fingerprint(settings),
    }


def log_request(record: dict[str, Any]) -> None:
    """One JSON line on stdout per request."""
    sys.stdout.write(json.dumps(record, default=str) + "\n")
    sys.stdout.flush()


@contextlib.contextmanager
def request_trace(
    request_id: str, endpoint: str, question: str, settings: Settings
) -> Iterator[Any]:
    """LangSmith parent run for one request, or a no-op when tracing is off.

    Yields the run tree (or None); call ``finish_trace`` with the result.
    """
    if not tracing_enabled():
        yield None
        return
    try:
        from langsmith import trace
    except ImportError:  # pragma: no cover
        yield None
        return
    metadata = {
        "request_id": request_id,
        "endpoint": endpoint,
        "model": settings.groq_model,
        "config": config_fingerprint(settings),
        "top_k": settings.top_k,
        "use_bm25": settings.use_bm25,
        "use_reranker": settings.use_reranker,
        "chunk_size": settings.chunk_size,
    }
    with trace(
        name=f"ragmind {endpoint}",
        run_type="chain",
        inputs={"question": question},
        metadata=metadata,
        tags=["ragmind", endpoint],
    ) as run:
        yield run


def finish_trace(run: Any, record: dict[str, Any], answer: str) -> None:
    if run is None:
        return
    with contextlib.suppress(Exception):  # tracing must never break a request
        run.add_metadata({k: v for k, v in record.items() if k != "event"})
        run.end(outputs={"answer": answer, "refused": record["refused"]})


class AnswerCache:
    """Thread-safe LRU cache with a time-to-live, keyed by (question, config)."""

    def __init__(self, max_size: int = 256, ttl_s: float = 3600.0) -> None:
        self.max_size = max_size
        self.ttl_s = ttl_s
        self._data: OrderedDict[str, tuple[float, PipelineResult]] = OrderedDict()
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    @staticmethod
    def key(question: str, config: str) -> str:
        norm = " ".join(question.lower().split())
        return hashlib.sha256(f"{config}\x1f{norm}".encode()).hexdigest()

    def get(self, key: str) -> PipelineResult | None:
        if self.max_size <= 0:
            return None
        with self._lock:
            item = self._data.get(key)
            if item is None or time.monotonic() - item[0] > self.ttl_s:
                if item is not None:
                    del self._data[key]
                self.misses += 1
                return None
            self._data.move_to_end(key)
            self.hits += 1
            return item[1]

    def put(self, key: str, value: PipelineResult) -> None:
        if self.max_size <= 0:
            return
        with self._lock:
            self._data[key] = (time.monotonic(), value)
            self._data.move_to_end(key)
            while len(self._data) > self.max_size:
                self._data.popitem(last=False)

    def __len__(self) -> int:
        return len(self._data)
