"""
AgentMind smoke tests.

Uses FastAPI TestClient with all heavy dependencies mocked so no model
downloads or API calls are made in CI.  Mocked globals:
  - api.CRAG_APP   — .invoke() returns a fake AgentState dict
  - api.VECTORSTORE — replaced with MagicMock (never called directly in tests)
  - api.LLM        — replaced with MagicMock
"""

import uuid
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

# ---------------------------------------------------------------------------
# Fake CRAG pipeline response
# ---------------------------------------------------------------------------
FAKE_STATE = {
    "question":          "What is RAG?",
    "original_question": "What is RAG?",
    "rewrite_count":     0,
    "chunks":            ["RAG stands for Retrieval-Augmented Generation."],
    "chunk_sources":     ["rag_original.pdf"],
    "chunk_pages":       ["1"],
    "grades":            ["relevant"],
    "relevant_context":  "RAG stands for Retrieval-Augmented Generation.",
    "web_context":       "",
    "answer":            "RAG (Retrieval-Augmented Generation) is a technique that "
                         "combines retrieval of relevant documents with LLM generation.",
}


# ---------------------------------------------------------------------------
# Fixture — patches everything heavy, returns TestClient
# ---------------------------------------------------------------------------
@pytest.fixture
def mock_client():
    mock_vs  = MagicMock()
    mock_llm = MagicMock()
    mock_app = MagicMock()
    mock_app.invoke.return_value = FAKE_STATE

    with (
        patch("api.VECTORSTORE", mock_vs),
        patch("api.LLM",         mock_llm),
        patch("api.CRAG_APP",    mock_app),
    ):
        # Import app AFTER patching so lifespan sees the mocks
        import api
        client = TestClient(api.app, raise_server_exceptions=True)
        yield client


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
def test_health(mock_client):
    """GET /health → 200, body contains status: ok."""
    r = mock_client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert "model" in body
    assert "vectorstore" in body


def test_ask(mock_client):
    """POST /ask → 200, body contains answer field."""
    r = mock_client.post("/ask", json={"question": "What is RAG?"})
    assert r.status_code == 200
    body = r.json()
    assert "answer" in body
    assert len(body["answer"]) > 0
    assert "session_id" in body
    assert "tool_used" in body
    assert "chunk_grades" in body
    assert "latency_ms" in body


def test_ask_with_session(mock_client):
    """POST /ask with explicit session_id → response echoes same session_id."""
    sid = str(uuid.uuid4())
    r = mock_client.post("/ask", json={"question": "Explain ZNE", "session_id": sid})
    assert r.status_code == 200
    assert r.json()["session_id"] == sid


def test_history(mock_client):
    """GET /history/{session_id} → 200, body contains exchanges list."""
    sid = str(uuid.uuid4())
    # First create a session via /ask
    mock_client.post("/ask", json={"question": "What is RAG?", "session_id": sid})
    # Then fetch history
    r = mock_client.get(f"/history/{sid}")
    assert r.status_code == 200
    body = r.json()
    assert body["session_id"] == sid
    assert isinstance(body["exchanges"], list)
    assert len(body["exchanges"]) == 1
    assert "question" in body["exchanges"][0]
    assert "answer" in body["exchanges"][0]


def test_history_empty(mock_client):
    """GET /history/{unknown_id} → 200, empty exchanges list."""
    r = mock_client.get(f"/history/{uuid.uuid4()}")
    assert r.status_code == 200
    assert r.json()["exchanges"] == []


# ---------------------------------------------------------------------------
# Batched grading parser
# ---------------------------------------------------------------------------
def test_parse_grades_json():
    import api
    raw = 'Here you go: ["relevant", "Irrelevant", "ambiguous"]'
    assert api._parse_grades(raw, 3) == ["relevant", "irrelevant", "ambiguous"]


def test_parse_grades_prose_fallback():
    import api
    raw = "1. relevant\n2. irrelevant\n3. relevant"
    assert api._parse_grades(raw, 3) == ["relevant", "irrelevant", "relevant"]


def test_parse_grades_wrong_count_is_rejected():
    import api
    assert api._parse_grades('["relevant", "relevant"]', 3) is None
    assert api._parse_grades("no labels here", 2) is None


def test_grade_batch_falls_back_to_single_calls():
    """If the batch reply can't be parsed, each chunk is graded on its own."""
    import api
    replies = iter(["garbage", "relevant", "irrelevant"])
    fake_llm = MagicMock()
    fake_llm.invoke.side_effect = lambda _msgs: MagicMock(content=next(replies))
    with patch("api.LLM", fake_llm):
        assert api._grade_batch("q", ["a", "b"]) == ["relevant", "irrelevant"]
    assert fake_llm.invoke.call_count == 3


def test_upload_disabled_by_default(mock_client):
    r = mock_client.post("/upload", files={"file": ("x.pdf", b"%PDF-1.4", "application/pdf")})
    assert r.status_code == 403


def test_demo_page(mock_client):
    r = mock_client.get("/")
    assert r.status_code == 200
    assert "AgentMind" in r.text
