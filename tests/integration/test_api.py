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
        monkeypatch.setattr(app_module, "ANSWER_CACHE", None)  # fresh cache per test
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
    r = client_factory(["in_scope"], refusal_threshold=0.95, rescue_rewrite=False).post(
        "/ask", json={"question": "GraphRAG?"}
    )
    body = r.json()
    assert r.status_code == 200 and body["refused"] is True and body["citations"] == []
    assert "indexed papers" in body["answer"]


def test_upload_disabled_by_default(client_factory):
    files = {"file": ("x.pdf", b"%PDF-1.4", "application/pdf")}
    assert client_factory([]).post("/upload", files=files).status_code == 403


def test_demo_page(client_factory):
    r = client_factory([]).get("/")
    assert r.status_code == 200 and "RagMIND" in r.text


def test_root_shim_exposes_app():
    import api

    assert api.app.title == "RagMIND API"


def test_identical_question_is_served_from_cache(client_factory, capsys):
    client = client_factory([GRADE_OK, ANSWER])  # replies for ONE pipeline run only
    first = client.post("/ask", json={"question": "What is RAG?"})
    second = client.post("/ask", json={"question": "  what is   RAG? "})  # normalised
    assert first.status_code == second.status_code == 200
    assert second.json()["answer"] == ANSWER
    logs = [
        json.loads(line) for line in capsys.readouterr().out.splitlines() if line.startswith("{")
    ]
    reqs = [r for r in logs if r.get("event") == "request"]
    assert [r["cached"] for r in reqs] == [False, True]
    assert reqs[1]["tokens_in"] == 0 and reqs[1]["cost_usd"] == 0.0


def test_request_log_line_and_request_id(client_factory, capsys):
    r = client_factory([GRADE_OK, ANSWER]).post("/ask", json={"question": "What is RAG?"})
    rid = r.headers["X-Request-ID"]
    lines = [json.loads(x) for x in capsys.readouterr().out.splitlines() if x.startswith("{")]
    rec = next(x for x in lines if x.get("event") == "request")
    assert rec["request_id"] == rid and rec["endpoint"] == "/ask"
    for field in (
        "latency_ms",
        "tokens_in",
        "tokens_out",
        "cost_usd",
        "n_chunks",
        "refused",
        "tool_used",
    ):
        assert field in rec
    assert rec["tokens_in"] == 20 and rec["tokens_out"] == 10  # 2 fake LLM calls x (10, 5)
    assert rec["n_chunks"] == 1 and rec["refused"] is False


def test_stream_logs_and_caches(client_factory, capsys):
    client = client_factory([GRADE_OK, ANSWER])
    client.post("/ask/stream", json={"question": "What is RAG?"})
    r = client.post("/ask/stream", json={"question": "What is RAG?"})
    done = [json.loads(x[5:]) for x in r.text.split("\n\n") if x.startswith("data:")][-1]
    assert done["cached"] is True and done["citations"][0]["n"] == 1


# ── input normalisation, scope reply and soft LLM failures ──────────────────
def test_question_whitespace_is_normalised(client_factory):
    client = client_factory([GRADE_OK, ANSWER])
    sid = str(uuid.uuid4())
    r = client.post("/ask", json={"question": "  What   is\tRAG? \n", "session_id": sid})
    assert r.status_code == 200
    assert r.json()["trace"][0] == "Retrieving chunks for: 'What is RAG?'"
    assert client.get(f"/history/{sid}").json()["exchanges"][0]["question"] == "What is RAG?"


def test_blank_question_is_rejected(client_factory):
    assert client_factory([]).post("/ask", json={"question": "   "}).status_code == 422


def test_ask_off_topic(client_factory):
    r = client_factory(["off_topic"], refusal_threshold=0.95).post(
        "/ask", json={"question": "best pizza in Berlin"}
    )
    body = r.json()
    assert r.status_code == 200 and body["refused"] and body["off_topic"]
    assert body["tool_used"] == "none" and body["graded"] is False
    assert "Scope check → off-topic — not searching further" in body["trace"]


def test_ask_returns_error_response_when_llm_fails(client_factory):
    client = client_factory([ValueError("groq down"), GRADE_OK, ANSWER])
    r = client.post("/ask", json={"question": "What is RAG?"})
    body = r.json()
    assert r.status_code == 200
    assert body["error"] and "groq down" in body["error"]
    assert body["refused"] is False and body["citations"] == [] and body["tool_used"] == "none"
    assert body["trace"][-1].startswith("LLM call failed after retries")
    # the failure isn't cached: asking again runs the pipeline and answers
    assert client.post("/ask", json={"question": "What is RAG?"}).json()["answer"] == ANSWER


def test_stream_sends_error_event_then_done(client_factory):
    r = client_factory([GRADE_OK, ValueError("groq down")]).post(
        "/ask/stream", json={"question": "What is RAG?"}
    )
    assert r.status_code == 200
    events = [json.loads(line[5:]) for line in r.text.split("\n\n") if line.startswith("data:")]
    types = [e["type"] for e in events]
    assert "error" in types and types[-1] == "done"
    assert types.index("error") < len(types) - 1
    done = events[-1]
    assert done["error"] and done["refused"] is False and done["graded"] is True
