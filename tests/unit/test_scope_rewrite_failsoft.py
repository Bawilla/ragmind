"""Scope check, rewrite skipping, trace lines and soft LLM failures (fake LLM and retriever)."""

from __future__ import annotations

from typing import Any

import pytest

from rag.config import Settings
from rag.generation.llm import LLMCallError, LLMClient
from rag.generation.prompts import ERROR_ANSWER, OFF_TOPIC_ANSWER, REFUSAL_ANSWER
from rag.generation.scope import check_scope, parse_scope
from rag.pipeline import CragPipeline, PipelineResult, fmt_score
from rag.retrieval.base import RetrievedChunk
from rag.retrieval.rewrite import rescue_query, rewrite_query
from rag.retrieval.web import WebResult
from rag.text import normalize_question, same_query

HIGH = RetrievedChunk(
    "h", "CRAG uses a retrieval evaluator.", "corrective_rag.pdf", 3, 0.9, "rerank"
)
LOW = RetrievedChunk("l", "Unrelated text.", "self_rag.pdf", 5, 0.0008, "rerank")
WEB = WebResult("A page", "Some web text.", "https://example.org")


class ScriptedRetriever:
    """Returns HIGH for queries in ``good``, LOW otherwise; records every query."""

    name = "fake"

    def __init__(self, good: tuple[str, ...] = ()) -> None:
        self.good = good
        self.queries: list[str] = []

    def retrieve(self, query: str, k: int) -> list[RetrievedChunk]:
        self.queries.append(query)
        return [HIGH] if query in self.good else [LOW]


def make(fake_chat_factory, replies: list[Any], good: tuple[str, ...] = (), **kw: Any):
    settings = Settings(
        _env_file=None,
        web_fallback=kw.pop("web_fallback", False),
        enable_tracking=False,
        refusal_threshold=kw.pop("refusal_threshold", 0.7),
        **kw,
    )
    chat = fake_chat_factory(replies)
    retriever = ScriptedRetriever(good)
    return CragPipeline(settings, retriever, LLMClient(chat, "m")), chat, retriever


def streamed(p: CragPipeline, q: str) -> tuple[list[dict[str, Any]], PipelineResult]:
    events = list(p.stream(q))
    return events, events[-1]["result"]


def statuses(events: list[dict[str, Any]]) -> list[str]:
    return [e["message"] for e in events if e["type"] == "status"]


# ── helpers ──────────────────────────────────────────────────────────────────
def test_normalize_question():
    assert normalize_question("  What is\twrong \n today  ") == "What is wrong today"
    assert same_query("What is wrong today ", "what IS wrong   today")
    assert not same_query("What is RAG?", "What is CRAG?")


def test_fmt_score_keeps_small_scores_visible():
    assert fmt_score(0.0007996) == "0.0008"
    assert fmt_score(1.62e-05) == "1.62e-05"
    assert fmt_score(0.99908) == "0.999"


def test_parse_scope():
    assert parse_scope("off_topic") == "off_topic"
    assert parse_scope("Off-topic.") == "off_topic"
    assert parse_scope("in_scope") == "in_scope"
    assert parse_scope("") == "empty"
    assert parse_scope("I think so") == "in_scope"  # unreadable replies never block


def test_scope_check_defaults_to_in_scope(fake_chat_factory):
    llm = LLMClient(fake_chat_factory(["", ValueError("boom")]), "m")
    assert check_scope(llm, "q").status == "empty"
    failed = check_scope(llm, "q")
    assert failed.status == "failed" and not failed.off_topic


def test_rewrite_outcomes(fake_chat_factory):
    llm = LLMClient(
        fake_chat_factory(["", '""', '"what is wrong today"', ValueError("x"), "Better query"]),
        "m",
    )
    assert rescue_query(llm, "What is wrong today").status == "empty"
    assert rescue_query(llm, "What is wrong today").status == "empty"
    assert rescue_query(llm, "What is wrong today").status == "unchanged"
    assert rewrite_query(llm, "o", "c").status == "failed"
    ok = rewrite_query(llm, "o", "c")
    assert ok.status == "ok" and ok.query == "Better query"


# ── gate → scope check ───────────────────────────────────────────────────────
@pytest.mark.parametrize("mode", ["run", "stream"])
def test_off_topic_skips_rescue_and_grading(fake_chat_factory, mode):
    p, chat, retriever = make(fake_chat_factory, ["off_topic"])
    if mode == "run":
        res = p.run("best pizza in Berlin")
    else:
        events, res = streamed(p, "best pizza in Berlin")
        assert any(e["type"] == "token" and e["content"] == OFF_TOPIC_ANSWER for e in events)
    assert res.refused and res.off_topic and res.refusal_reason == "off_topic"
    assert res.answer == OFF_TOPIC_ANSWER and res.tool_used == "none" and not res.graded
    assert retriever.queries == ["best pizza in Berlin"]  # no rescue retrieval
    assert len(chat.calls) == 1  # the scope check only
    assert "Scope check → off-topic — not searching further" in res.trace
    assert "Best match scores 0.0008 (reranker) < 0.7" in res.trace[2]


def test_answered_questions_make_no_scope_call(fake_chat_factory):
    p, chat, _ = make(fake_chat_factory, ['["relevant"]', "CRAG grades [1]."], good=("q",))
    res = p.run("q")
    assert not res.refused and len(chat.calls) == 2  # grading + answer
    assert all("Scope check" not in line for line in res.trace)


@pytest.mark.parametrize(
    "reply,line",
    [
        ("  ", "Rewrite returned nothing — skipping"),
        ("", "Rewrite returned nothing — skipping"),
        (ValueError("down"), "Rewrite failed — skipping"),
        ("what is  GraphRAG?", "Rewrite matches the query — skipping the second retrieval"),
    ],
)
@pytest.mark.parametrize("mode", ["run", "stream"])
def test_rescue_with_nothing_new_skips_second_retrieval(fake_chat_factory, reply, line, mode):
    p, _, retriever = make(fake_chat_factory, ["in_scope", reply])
    res = p.run("What is GraphRAG?") if mode == "run" else streamed(p, "What is GraphRAG?")[1]
    assert retriever.queries == ["What is GraphRAG?"]
    assert res.refused and res.refusal_reason == "low_retrieval_score" and res.rescued
    assert not res.error  # a failed rewrite is skipped, not an error
    assert line in res.trace


@pytest.mark.parametrize("mode", ["run", "stream"])
def test_identical_ambiguous_rewrite_moves_on_to_web_search(fake_chat_factory, monkeypatch, mode):
    calls: list[str] = []
    monkeypatch.setattr("rag.pipeline.web_search", lambda q, n: calls.append(q) or [WEB])
    p, _, retriever = make(
        fake_chat_factory,
        ['["ambiguous"]', "  Q  ", "Answer [1][2]."],
        good=("Q",),
        web_fallback=True,
    )
    res = p.run("Q") if mode == "run" else streamed(p, "Q")[1]
    assert retriever.queries == ["Q"]  # no second retrieval with the same query
    assert calls == ["Q"] and res.tool_used == "both" and res.rewrite_count == 0
    assert "Rewrite matches the query — skipping the second retrieval" in res.trace


@pytest.mark.parametrize(
    "replies,good,question",
    [
        (["off_topic"], (), "pizza"),
        (["in_scope", "formal"], (), "casual"),
        (["in_scope", "formal", '["relevant"]', "A [1]."], ("formal",), "casual"),
        (['["relevant"]', "A [1]."], ("q",), "q"),
        (['["ambiguous"]', "better", '["relevant"]', "A [1]."], ("q", "better"), "q"),
    ],
)
def test_run_and_stream_produce_the_same_trace(fake_chat_factory, replies, good, question):
    p1, _, _ = make(fake_chat_factory, list(replies), good)
    p2, _, _ = make(fake_chat_factory, list(replies), good)
    ran = p1.run(question)
    events, streamed_res = streamed(p2, question)
    assert ran.trace == statuses(events) == streamed_res.trace
    assert ran.refused == streamed_res.refused and ran.off_topic == streamed_res.off_topic


# ── soft failure ─────────────────────────────────────────────────────────────
def test_run_fail_soft_returns_error_result(fake_chat_factory):
    p, _, _ = make(fake_chat_factory, [ValueError("groq down")], good=("q",))
    res = p.run("q", fail_soft=True)
    assert res.error and "groq down" in res.error and res.answer == ERROR_ANSWER
    assert not res.refused and res.tool_used == "none" and res.citations == []
    assert res.trace[-1].startswith("LLM call failed after retries")
    assert res.trace[0] == "Retrieving chunks for: 'q'"  # the partial trace is kept


def test_run_without_fail_soft_raises(fake_chat_factory):
    p, _, _ = make(fake_chat_factory, [ValueError("groq down")], good=("q",))
    with pytest.raises(LLMCallError):
        p.run("q")


def test_stream_sends_error_event_and_ends(fake_chat_factory):
    p, _, _ = make(fake_chat_factory, ['["relevant"]', ValueError("groq down")], good=("q",))
    events, res = streamed(p, "q")
    types = [e["type"] for e in events]
    assert types[-3:] == ["error", "token", "result"]
    assert events[-2]["content"] == ERROR_ANSWER
    assert res.error and res.graded and res.tool_used == "none"
    assert res.trace[-1] == events[-3]["message"]


def test_refusal_answers_are_unchanged(fake_chat_factory):
    p, _, _ = make(fake_chat_factory, ["in_scope", "still casual"])
    assert p.run("x").answer == REFUSAL_ANSWER
