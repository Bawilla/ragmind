"""FastAPI app: the CRAG pipeline as REST + SSE, plus the demo page.

Endpoints:
  POST   /ask                    — run full CRAG pipeline (blocking)
  POST   /ask/stream             — run CRAG pipeline with SSE token streaming
  GET    /history/{session_id}   — retrieve session exchange history
  DELETE /history/{session_id}   — clear session history
  GET    /health                 — liveness check
  POST   /upload                 — add a PDF to the index (ENABLE_UPLOAD=true only)
  GET    /                       — demo page
"""

from __future__ import annotations

import json
import os
import tempfile
import time
import uuid
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse

from rag.api.schemas import (
    AskRequest,
    AskResponse,
    CitationModel,
    DeleteResponse,
    HealthResponse,
    HistoryResponse,
    UploadResponse,
)
from rag.config import get_settings
from rag.observability import (
    AnswerCache,
    config_fingerprint,
    finish_trace,
    log_request,
    request_record,
    request_trace,
)
from rag.pipeline import PipelineResult
from rag.runtime import Runtime, build_runtime

load_dotenv()

# Set in lifespan (tests assign a fake before the client starts).
RUNTIME: Runtime | None = None
ANSWER_CACHE: AnswerCache | None = None

# In-memory session store: session_id -> list of {"question": ..., "answer": ...}
SESSION_STORE: dict[str, list[dict[str, str]]] = {}


def get_runtime() -> Runtime:
    if RUNTIME is None:
        raise HTTPException(status_code=503, detail="Service is starting up")
    return RUNTIME


def _init_tracking() -> None:
    from rag.tracking import mlflow_tracker, sagemaker_tracker

    mlflow_tracker.init()
    sagemaker_tracker.init()


def _track(question: str, session_id: str, result: PipelineResult, rt: Runtime) -> None:
    """Optional MLflow / Evidently / SageMaker hooks — never break the API."""
    if not rt.settings.enable_tracking:
        return
    try:
        from rag.tracking import mlflow_tracker

        mlflow_tracker.log_ask_run(
            question=question,
            session_id=session_id,
            answer=result.answer,
            sources=result.sources,
            tool_used=result.tool_used,
            chunk_grades=result.chunk_grades,
            latency_ms=result.latency_ms,
        )
    except Exception:
        pass
    try:
        from rag.monitoring import drift_monitor

        drift_monitor.log_query(
            question=question,
            answer=result.answer,
            latency_ms=result.latency_ms,
            tool_used=result.tool_used,
        )
    except Exception:
        pass
    try:
        from rag.tracking import sagemaker_tracker

        sagemaker_tracker.log_trial(
            question=question,
            answer=result.answer,
            tool_used=result.tool_used,
            chunk_grades=result.chunk_grades,
            latency_ms=result.latency_ms,
            model_name=rt.settings.groq_model,
            retrieval_top_k=rt.settings.top_k,
        )
    except Exception:
        pass


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    global RUNTIME
    print("\n[Startup] Initialising RagMIND API …")
    if RUNTIME is None:
        RUNTIME = build_runtime(get_settings())
    if RUNTIME.settings.enable_tracking:
        _init_tracking()
    print("[Startup] Ready.\n")
    yield
    print("[Shutdown] RagMIND API shutting down.")


app = FastAPI(
    title="RagMIND API",
    description="Corrective RAG pipeline exposed as a REST API",
    version="1.0.0",
    lifespan=lifespan,
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


def _answer_cache() -> AnswerCache:
    global ANSWER_CACHE
    if ANSWER_CACHE is None:
        settings = RUNTIME.settings if RUNTIME else get_settings()
        ANSWER_CACHE = AnswerCache(settings.answer_cache_size, settings.answer_cache_ttl_s)
    return ANSWER_CACHE


def _to_response(result: PipelineResult, session_id: str) -> AskResponse:
    return AskResponse(
        answer=result.answer,
        sources=result.sources,
        tool_used=result.tool_used,
        chunk_grades=result.chunk_grades,
        session_id=session_id,
        latency_ms=result.latency_ms,
        citations=[CitationModel.model_validate(c.to_dict()) for c in result.citations],
        refused=result.refused,
        off_topic=result.off_topic,
        graded=result.graded,
        error=result.error or None,
        fallback_model=result.fallback_model or None,
        trace=result.trace,
    )


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest, response: Response) -> AskResponse:
    rt = get_runtime()
    session_id = req.session_id or str(uuid.uuid4())
    request_id = uuid.uuid4().hex[:16]
    response.headers["X-Request-ID"] = request_id
    cache = _answer_cache()
    key = AnswerCache.key(req.question, config_fingerprint(rt.settings))
    t0 = time.perf_counter()

    cached = cache.get(key)
    with request_trace(request_id, "/ask", req.question, rt.settings) as run:
        if cached is not None:
            result = replace(cached, latency_ms=round((time.perf_counter() - t0) * 1000, 1))
        else:
            try:
                # LLM failures come back as a result with ``error`` set, not an exception
                result = rt.pipeline.run(req.question, fail_soft=True)
            except Exception as exc:
                log_request(
                    {
                        "event": "error",
                        "request_id": request_id,
                        "endpoint": "/ask",
                        "error": repr(exc),
                    }
                )
                raise HTTPException(status_code=500, detail=str(exc)) from exc
            if not (result.error or result.fallback_model):  # don't replay degraded answers
                cache.put(key, result)
        record = request_record(request_id, "/ask", result, rt.settings, cached=cached is not None)
        finish_trace(run, record, result.answer)
    log_request(record)

    SESSION_STORE.setdefault(session_id, []).append(
        {"question": req.question, "answer": result.answer}
    )
    if cached is None:
        _track(req.question, session_id, result, rt)
    return _to_response(result, session_id)


def _sse(data: dict[str, Any]) -> str:
    return f"data: {json.dumps(data)}\n\n"


def _done_event(result: PipelineResult, cached: bool) -> dict[str, Any]:
    return {
        "type": "done",
        "sources": result.sources,
        "tool_used": result.tool_used,
        "chunk_grades": result.chunk_grades,
        "latency_ms": result.latency_ms,
        "citations": [c.to_dict() for c in result.citations],
        "refused": result.refused,
        "off_topic": result.off_topic,
        "graded": result.graded,
        "error": result.error or None,
        "fallback_model": result.fallback_model or None,
        "cached": cached,
    }


def _stream_events(rt: Runtime, question: str, session_id: str, request_id: str) -> Iterator[str]:
    cache = _answer_cache()
    key = AnswerCache.key(question, config_fingerprint(rt.settings))
    t0 = time.perf_counter()
    cached = cache.get(key)
    with request_trace(request_id, "/ask/stream", question, rt.settings) as run:
        result: PipelineResult
        if cached is not None:
            result = replace(cached, latency_ms=round((time.perf_counter() - t0) * 1000, 1))
            yield _sse(
                {"type": "status", "message": "Same question asked recently — served from cache"}
            )
            yield _sse({"type": "token", "content": result.answer})
        else:
            final: PipelineResult | None = None
            for event in rt.pipeline.stream(question):
                if event["type"] == "result":
                    final = event["result"]
                else:
                    yield _sse(event)
            if final is None:  # pragma: no cover - the pipeline always ends with a result
                return
            result = final
            if not (result.error or result.fallback_model):  # don't replay degraded answers
                cache.put(key, result)
        record = request_record(
            request_id, "/ask/stream", result, rt.settings, cached=cached is not None
        )
        finish_trace(run, record, result.answer)
    log_request(record)
    SESSION_STORE.setdefault(session_id, []).append({"question": question, "answer": result.answer})
    if cached is None:
        _track(question, session_id, result, rt)
    yield _sse(_done_event(result, cached is not None))


@app.post("/ask/stream")
def ask_stream(req: AskRequest) -> StreamingResponse:
    """Run the CRAG pipeline and stream Server-Sent Events.

    Event types:
      {"type": "status",  "message": "..."}        — pipeline progress
      {"type": "token",   "content": "..."}         — answer token
      {"type": "error",   "message": "..."}         — an LLM call failed; done follows
      {"type": "done",    "sources": [...], "citations": [...], "refused": ...,
                          "off_topic": ..., "graded": ..., "error": ..., "fallback_model": ..., ...}
    """
    rt = get_runtime()
    session_id = req.session_id or str(uuid.uuid4())
    request_id = uuid.uuid4().hex[:16]
    return StreamingResponse(
        _stream_events(rt, req.question, session_id, request_id),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "X-Request-ID": request_id,
        },
    )


@app.get("/history/{session_id}", response_model=HistoryResponse)
def get_history(session_id: str) -> HistoryResponse:
    return HistoryResponse(session_id=session_id, exchanges=SESSION_STORE.get(session_id, []))


@app.delete("/history/{session_id}", response_model=DeleteResponse)
def delete_history(session_id: str) -> DeleteResponse:
    SESSION_STORE.pop(session_id, None)
    return DeleteResponse(status="cleared", session_id=session_id)


@app.get("/", include_in_schema=False)
def demo_page() -> FileResponse:
    return FileResponse(Path(get_settings().static_dir) / "index.html")


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    model = RUNTIME.settings.groq_model if RUNTIME else get_settings().groq_model
    return HealthResponse(status="ok", model=model, vectorstore="chromadb")


@app.post("/upload", response_model=UploadResponse)
async def upload_pdf(file: UploadFile = File(...)) -> UploadResponse:
    settings = RUNTIME.settings if RUNTIME else get_settings()
    if not settings.enable_upload:
        raise HTTPException(status_code=403, detail="Uploads are disabled on this deployment.")
    filename = file.filename or ""
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are accepted.")
    rt = get_runtime()
    if rt.index is None:
        raise HTTPException(status_code=503, detail="Index not loaded")

    from rag.indexing.index import ingest_pdf

    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name
    try:
        added = ingest_pdf(rt.index, Path(tmp_path), filename, settings)
        print(f"[Upload] Added {added} new chunks from {filename}")
    finally:
        os.unlink(tmp_path)
    return UploadResponse(filename=filename, chunks_added=added, status="ok")
