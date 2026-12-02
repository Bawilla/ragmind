"""Request / response models."""

from __future__ import annotations

from pydantic import BaseModel


class AskRequest(BaseModel):
    question: str
    session_id: str | None = None


class CitationModel(BaseModel):
    n: int
    chunk_id: str
    source: str  # paper file name, or "web"
    page: int | None  # 0-based page index (None for web results)
    snippet: str
    url: str = ""


class AskResponse(BaseModel):
    answer: str
    sources: list[str]
    tool_used: str
    chunk_grades: dict[str, int]
    session_id: str
    latency_ms: float
    citations: list[CitationModel] = []
    refused: bool = False


class HistoryResponse(BaseModel):
    session_id: str
    exchanges: list[dict[str, str]]


class DeleteResponse(BaseModel):
    status: str
    session_id: str


class HealthResponse(BaseModel):
    status: str
    model: str
    vectorstore: str


class UploadResponse(BaseModel):
    filename: str
    chunks_added: int
    status: str
