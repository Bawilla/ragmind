"""Request / response models."""

from __future__ import annotations

from pydantic import BaseModel, field_validator

from rag.text import normalize_question


class AskRequest(BaseModel):
    question: str
    session_id: str | None = None

    @field_validator("question")
    @classmethod
    def _normalize(cls, v: str) -> str:
        """Strip the ends and collapse inner whitespace; reject blank questions."""
        v = normalize_question(v)
        if not v:
            raise ValueError("question must not be blank")
        return v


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
    # Added later; older clients can ignore them.
    off_topic: bool = False  # refused by the scope check (refusal_reason "off_topic")
    graded: bool = False  # chunk grading ran (chunk_grades is all zeros otherwise)
    error: str | None = None  # an LLM call failed; answer is a short apology
    fallback_model: str | None = None  # primary model hit its daily cap; this one answered
    trace: list[str] = []  # the pipeline trace, as /ask/stream sends it in status events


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
