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
import uuid
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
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
from rag.pipeline import PipelineResult
from rag.runtime import Runtime, build_runtime

load_dotenv()

# Set in lifespan (tests assign a fake before the client starts).
RUNTIME: Runtime | None = None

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
    print("\n[Startup] Initialising AgentMind API …")
    if RUNTIME is None:
        RUNTIME = build_runtime(get_settings())
    if RUNTIME.settings.enable_tracking:
        _init_tracking()
    print("[Startup] Ready.\n")
    yield
    print("[Shutdown] AgentMind API shutting down.")


app = FastAPI(
    title="AgentMind API",
    description="Corrective RAG pipeline exposed as a REST API",
    version="1.0.0",
    lifespan=lifespan,
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:
    rt = get_runtime()
    session_id = req.session_id or str(uuid.uuid4())
    try:
        result = rt.pipeline.run(req.question)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    SESSION_STORE.setdefault(session_id, []).append(
        {"question": req.question, "answer": result.answer}
    )
    response = AskResponse(
        answer=result.answer,
        sources=result.sources,
        tool_used=result.tool_used,
        chunk_grades=result.chunk_grades,
        session_id=session_id,
        latency_ms=result.latency_ms,
        citations=[CitationModel.model_validate(c.to_dict()) for c in result.citations],
        refused=result.refused,
    )
    _track(req.question, session_id, result, rt)
    return response


def _sse(data: dict[str, Any]) -> str:
    return f"data: {json.dumps(data)}\n\n"


def _stream_events(rt: Runtime, question: str, session_id: str) -> Iterator[str]:
    for event in rt.pipeline.stream(question):
        if event["type"] != "result":
            yield _sse(event)
            continue
        result: PipelineResult = event["result"]
        SESSION_STORE.setdefault(session_id, []).append(
            {"question": question, "answer": result.answer}
        )
        yield _sse(
            {
                "type": "done",
                "sources": result.sources,
                "tool_used": result.tool_used,
                "chunk_grades": result.chunk_grades,
                "latency_ms": result.latency_ms,
                "citations": [c.to_dict() for c in result.citations],
                "refused": result.refused,
            }
        )


@app.post("/ask/stream")
def ask_stream(req: AskRequest) -> StreamingResponse:
    """Run the CRAG pipeline and stream Server-Sent Events.

    Event types:
      {"type": "status",  "message": "..."}        — pipeline progress
      {"type": "token",   "content": "..."}         — answer token
      {"type": "done",    "sources": [...], ...}    — final metadata
    """
    rt = get_runtime()
    session_id = req.session_id or str(uuid.uuid4())
    return StreamingResponse(
        _stream_events(rt, req.question, session_id),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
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
