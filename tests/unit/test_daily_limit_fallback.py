"""Falling back to another Groq model when the primary hits its daily request cap."""

from __future__ import annotations

import json
from typing import Any

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import HumanMessage

from rag.config import Settings
from rag.generation.llm import DailyLimitError, LLMClient, UsageMeter
from rag.generation.prompts import DAILY_LIMIT_ANSWER
from rag.pipeline import CragPipeline
from rag.retrieval.base import RetrievedChunk
from rag.runtime import Runtime

MSG = [HumanMessage(content="hi")]
CHUNK = RetrievedChunk("c1", "CRAG uses a retrieval evaluator.", "corrective_rag.pdf", 3, 0.9)
GRADE_OK = '["relevant"]'
ANSWER = "CRAG grades retrieved documents [1]."
FALLBACK_LINE = "primary hit its daily request limit — used backup instead"


class DailyCap(Exception):
    """Looks like Groq's 429 for an exhausted per-day request quota."""

    status_code = 429

    def __init__(self) -> None:
        super().__init__("Rate limit reached for model on requests per day (RPD): Limit 100")


class FakeRetriever:
    name = "fake"

    def retrieve(self, query: str, k: int) -> list[RetrievedChunk]:
        return [CHUNK]


def clients(fake_chat_factory: Any, primary: list[Any], backup: list[Any]) -> Any:
    p_chat, b_chat = fake_chat_factory(primary), fake_chat_factory(backup)
    backup_client = LLMClient(b_chat, "backup")
    return LLMClient(p_chat, "primary", fallbacks=[backup_client]), p_chat, b_chat


def pipeline(llm: LLMClient) -> CragPipeline:
    settings = Settings(_env_file=None, web_fallback=False, enable_tracking=False)
    return CragPipeline(settings, FakeRetriever(), llm)


# ── LLM client ───────────────────────────────────────────────────────────────
def test_invoke_falls_back_and_skips_the_exhausted_model(fake_chat_factory):
    llm, p_chat, b_chat = clients(fake_chat_factory, [DailyCap()], ["one", "two"])
    meter = UsageMeter()
    first = llm.invoke(MSG, meter)
    assert first.text == "one" and first.model == "backup"
    assert llm.invoke(MSG, meter).text == "two"
    assert len(p_chat.calls) == 1  # the primary isn't retried while marked exhausted
    assert list(meter.by_model) == ["backup"]


def test_primary_is_tried_again_after_the_retry_window(fake_chat_factory):
    llm, p_chat, _ = clients(fake_chat_factory, [DailyCap(), "back"], ["one"])
    llm.daily_limit_retry_s = 0.0
    assert llm.invoke(MSG).model == "backup"
    assert llm.invoke(MSG).model == "primary" and len(p_chat.calls) == 2


def test_stream_falls_back(fake_chat_factory):
    llm, _, _ = clients(fake_chat_factory, [DailyCap()], ["streamed answer"])
    meter = UsageMeter()
    assert "".join(llm.stream(MSG, meter)) == "streamed answer"
    assert list(meter.by_model) == ["backup"]


def test_all_models_exhausted_raises_daily_limit(fake_chat_factory):
    llm, _, _ = clients(fake_chat_factory, [DailyCap()], [DailyCap()])
    with pytest.raises(DailyLimitError, match="primary, backup"):
        llm.invoke(MSG)


def test_without_fallbacks_the_daily_limit_propagates(fake_chat_factory):
    llm = LLMClient(fake_chat_factory([DailyCap()]), "primary")
    with pytest.raises(DailyLimitError):
        llm.invoke(MSG)


def test_from_settings_only_the_default_model_gets_fallbacks(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key-not-real")
    s = Settings(_env_file=None, groq_fallback_models=" qwen/qwen3.8-27b, openai/gpt-oss-20b ,")
    app_llm = LLMClient.from_settings(s)
    assert [c.model for c in app_llm.fallbacks] == ["qwen/qwen3.8-27b"]  # primary not repeated
    assert LLMClient.from_settings(s, model="openai/gpt-oss-120b").fallbacks == []  # eval judge
    assert LLMClient.from_settings(Settings(_env_file=None)).fallbacks == []


def test_evals_never_fall_back(monkeypatch):
    import sys
    from pathlib import Path

    monkeypatch.setenv("GROQ_FALLBACK_MODELS", "qwen/qwen3.8-27b")
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "evals"))
    from run_eval import EVAL_LLM_SETTINGS

    s = Settings(_env_file=None, **EVAL_LLM_SETTINGS)
    assert s.groq_fallback_models == ""


# ── pipeline ─────────────────────────────────────────────────────────────────
def test_run_and_stream_note_the_fallback(fake_chat_factory):
    llm, _, _ = clients(fake_chat_factory, [DailyCap()], [GRADE_OK, ANSWER])
    res = pipeline(llm).run("How does CRAG check retrieval?")
    assert res.answer == ANSWER and not res.error
    assert res.fallback_model == "backup" and res.trace[-1] == FALLBACK_LINE

    llm, _, _ = clients(fake_chat_factory, [DailyCap()], [GRADE_OK, ANSWER])
    events = list(pipeline(llm).stream("How does CRAG check retrieval?"))
    final = events[-1]["result"]
    statuses = [e["message"] for e in events if e["type"] == "status"]
    assert final.fallback_model == "backup" and statuses == final.trace == res.trace


def test_no_fallback_line_when_the_primary_answers(fake_chat_factory):
    llm, _, _ = clients(fake_chat_factory, [GRADE_OK, ANSWER], [])
    res = pipeline(llm).run("q")
    assert res.fallback_model == "" and all("daily" not in line for line in res.trace)


@pytest.mark.parametrize("mode", ["run", "stream"])
def test_daily_limit_gets_its_own_answer(fake_chat_factory, mode):
    p = pipeline(LLMClient(fake_chat_factory([DailyCap()]), "primary"))
    res = p.run("q", fail_soft=True) if mode == "run" else list(p.stream("q"))[-1]["result"]
    assert res.answer == DAILY_LIMIT_ANSWER and res.error
    assert res.trace[-1].startswith("Daily LLM request limit reached — stopping")


# ── API ──────────────────────────────────────────────────────────────────────
@pytest.fixture
def client(fake_chat_factory, monkeypatch):
    import rag.api.app as app_module

    llm, _, _ = clients(fake_chat_factory, [DailyCap()], [GRADE_OK, ANSWER] * 2)
    settings = Settings(_env_file=None, web_fallback=False, enable_tracking=False)
    retriever = FakeRetriever()
    rt = Runtime(settings, None, retriever, llm, CragPipeline(settings, retriever, llm))
    monkeypatch.setattr(app_module, "RUNTIME", rt)
    monkeypatch.setattr(app_module, "ANSWER_CACHE", None)
    return TestClient(app_module.app, raise_server_exceptions=True)


def test_api_reports_the_fallback_model_and_does_not_cache_it(client):
    body = client.post("/ask", json={"question": "How does CRAG check retrieval?"}).json()
    assert body["answer"] == ANSWER and body["fallback_model"] == "backup"
    assert body["trace"][-1] == FALLBACK_LINE
    r = client.post("/ask/stream", json={"question": "How does CRAG check retrieval?"})
    events = [json.loads(line[5:]) for line in r.text.split("\n\n") if line.startswith("data:")]
    done = events[-1]
    assert done["type"] == "done" and done["cached"] is False  # not served from the cache
    assert done["fallback_model"] == "backup"
