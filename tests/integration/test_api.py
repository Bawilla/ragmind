"""API tests: real FastAPI app and CRAG pipeline, fake retriever and LLM."""

from __future__ import annotations

import json
import uuid

import pytest
from fastapi.testclient import TestClient

from rag.config import Settings
from rag.generation.llm import LLMClient
from rag.pipeline import CragPipeline
from rag.retrieval.base import RetrievedChunk
from rag.runtime import Runtime

CHUNK = RetrievedChunk(
    "c1", "RAG stands for Retrieval-Augmented Generation.", "rag_original.pdf", 1, 0.9
)
GRADE_OK = '["relevant"]'
ANSWER = "RAG combines retrieval of relevant documents with LLM generation [1]."


class FakeRetriever:
    name = "fake"

    def retrieve(self, query: str, k: int) -> list[RetrievedChunk]:
        return [CHUNK][:k]


def _runtime(fake_chat_factory, replies: list[str], **settings_kw) -> Runtime:
    settings = Settings(_env_file=None, web_fallback=False, enable_tracking=False, **settings_kw)
    llm = LLMClient(fake_chat_factory(replies), "fake-model")
    retriever = FakeRetriever()
    return Runtime(settings, None, retriever, llm, CragPipeline(settings, retriever, llm))


@pytest.fixture
def client_factory(fake_chat_factory, monkeypatch):
    import rag.api.app as app_module

    def make(replies: list[str], **settings_kw) -> TestClient:
        rt = _runtime(fake_chat_factory, replies, **settings_kw)
        monkeypatch.setattr(app_module, "RUNTIME", rt)
        return TestClient(app_module.app, raise_server_exceptions=True)

    return make


def test_health(client_factory):
    r = client_factory([]).get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and "model" in body and body["vectorstore"] == "chromadb"


def test_ask(client_factory):
    r = client_factory([GRADE_OK, ANSWER]).post("/ask", json={"question": "What is RAG?"})
    assert r.status_code == 200
    body = r.json()
    assert body["answer"] == ANSWER
    assert body["sources"] == ["rag_original.pdf:1"]
    assert body["tool_used"] == "retrieval"
    assert body["chunk_grades"] == {"relevant": 1, "irrelevant": 0, "ambiguous": 0}
    assert body["latency_ms"] >= 0 and body["session_id"]
    assert body["refused"] is False
    assert body["citations"] == [
        {
            "n": 1,
            "chunk_id": "c1",
            "source": "rag_original.pdf",
            "page": 1,
            "snippet": "RAG stands for Retrieval-Augmented Generation.",
            "url": "",
        }
    ]


def test_ask_with_session(client_factory):
    sid = str(uuid.uuid4())
    r = client_factory([GRADE_OK, ANSWER]).post("/ask", json={"question": "q", "session_id": sid})
    assert r.status_code == 200 and r.json()["session_id"] == sid


def test_ask_rewrites_when_all_ambiguous(client_factory):
    replies = ['["ambiguous"]', "better question", GRADE_OK, ANSWER]
    r = client_factory(replies).post("/ask", json={"question": "vague"})
    assert r.status_code == 200
    assert r.json()["answer"] == ANSWER


def test_history(client_factory):
    client = client_factory([GRADE_OK, ANSWER])
    sid = str(uuid.uuid4())
    client.post("/ask", json={"question": "What is RAG?", "session_id": sid})
    body = client.get(f"/history/{sid}").json()
    assert body["session_id"] == sid
    assert body["exchanges"] == [{"question": "What is RAG?", "answer": ANSWER}]
    assert client.delete(f"/history/{sid}").json()["status"] == "cleared"
    assert client.get(f"/history/{sid}").json()["exchanges"] == []


def test_history_empty(client_factory):
    r = client_factory([]).get(f"/history/{uuid.uuid4()}")
    assert r.status_code == 200 and r.json()["exchanges"] == []


def test_ask_stream_events(client_factory):
    r = client_factory([GRADE_OK, ANSWER]).post("/ask/stream", json={"question": "What is RAG?"})
    assert r.status_code == 200
    events = [json.loads(line[5:]) for line in r.text.split("\n\n") if line.startswith("data:")]
    types = [e["type"] for e in events]
    assert types[0] == "status" and types[-1] == "done"
    assert "".join(e["content"] for e in events if e["type"] == "token") == ANSWER
    done = events[-1]
    assert done["sources"] == ["rag_original.pdf:1"] and done["tool_used"] == "retrieval"
    assert [c["n"] for c in done["citations"]] == [1] and done["refused"] is False


def test_ask_refuses_below_threshold(client_factory):
    r = client_factory([], refusal_threshold=0.95).post("/ask", json={"question": "GraphRAG?"})
    body = r.json()
    assert r.status_code == 200 and body["refused"] is True and body["citations"] == []
    assert "indexed papers" in body["answer"]


def test_upload_disabled_by_default(client_factory):
    files = {"file": ("x.pdf", b"%PDF-1.4", "application/pdf")}
    assert client_factory([]).post("/upload", files=files).status_code == 403


def test_demo_page(client_factory):
    r = client_factory([]).get("/")
    assert r.status_code == 200 and "AgentMind" in r.text


def test_root_shim_exposes_app():
    import api

    assert api.app.title == "AgentMind API"
