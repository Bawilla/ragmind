"""Citations and refusal (mocked LLM, fake retriever)."""

from __future__ import annotations

from rag.config import Settings
from rag.generation.citations import build_citations, cited_numbers, format_context, number_context
from rag.generation.llm import LLMClient
from rag.generation.prompts import REFUSAL_ANSWER
from rag.pipeline import CragPipeline, should_refuse
from rag.retrieval.base import RetrievedChunk
from rag.retrieval.web import WebResult

C1 = RetrievedChunk(
    "id1", "CRAG uses a lightweight retrieval evaluator.", "corrective_rag.pdf", 3, 0.9
)
C2 = RetrievedChunk("id2", "Self-RAG emits reflection tokens.", "self_rag.pdf", 5, 0.7)
WEB = WebResult("CRAG blog", "A blog post about CRAG.", "https://example.org/crag")


class FakeRetriever:
    name = "fake"

    def __init__(self, chunks: list[RetrievedChunk]) -> None:
        self.chunks = chunks

    def retrieve(self, query: str, k: int) -> list[RetrievedChunk]:
        return self.chunks[:k]


def pipeline(fake_chat_factory, replies, chunks, **kw):
    settings = Settings(_env_file=None, web_fallback=False, enable_tracking=False, **kw)
    chat = fake_chat_factory(replies)
    return CragPipeline(settings, FakeRetriever(chunks), LLMClient(chat, "m")), chat


# ── citation parsing ─────────────────────────────────────────────────────────
def test_cited_numbers_order_and_groups():
    assert cited_numbers("A [2]. B [1, 3]. C [2][4].") == [2, 1, 3, 4]
    assert cited_numbers("no citations") == []


def test_context_is_numbered_papers_first_then_web():
    items = number_context([C1, C2], [WEB])
    assert [i.n for i in items] == [1, 2, 3]
    block = format_context(items)
    assert '<source id="1" origin="corrective_rag.pdf, page 4">' in block
    assert '<source id="3" origin="web: CRAG blog">' in block


def test_build_citations_maps_numbers_and_drops_unknown():
    items = number_context([C1, C2], [WEB])
    cites = build_citations("CRAG grades docs [1]. Web says so [3]. Bogus [9].", items)
    assert [c.n for c in cites] == [1, 3]
    assert cites[0].chunk_id == "id1" and cites[0].source == "corrective_rag.pdf"
    assert cites[0].page == 3 and cites[0].snippet.startswith("CRAG uses")
    assert cites[1].source == "web" and cites[1].page is None and cites[1].url == WEB.url
    assert set(cites[0].to_dict()) == {"n", "chunk_id", "source", "page", "snippet", "url"}


# ── pipeline: citations ──────────────────────────────────────────────────────
def test_answer_prompt_numbers_kept_chunks_and_returns_citations(fake_chat_factory):
    answer = "CRAG adds a retrieval evaluator [1]."
    p, chat = pipeline(fake_chat_factory, ['["relevant", "irrelevant"]', answer], [C1, C2])
    res = p.run("How does CRAG check retrieval?")
    assert res.answer == answer and not res.refused
    assert [c.chunk_id for c in res.citations] == ["id1"]
    prompt = chat.calls[-1][1].content
    assert '<source id="1"' in prompt and "Self-RAG emits" not in prompt  # irrelevant chunk dropped
    assert "[1]" in chat.calls[-1][0].content  # system prompt asks for [n] citations


def test_stream_done_result_carries_citations(fake_chat_factory):
    p, _ = pipeline(fake_chat_factory, ['["relevant"]', "Evaluator [1]."], [C1])
    events = list(p.stream("q"))
    assert events[-1]["type"] == "result"
    res = events[-1]["result"]
    assert [c.n for c in res.citations] == [1] and res.answer == "Evaluator [1]."


# ── pipeline: refusal ────────────────────────────────────────────────────────
def test_should_refuse():
    assert not should_refuse([C1], 0.0)  # gate off
    assert should_refuse([C2], 0.8) and not should_refuse([C1], 0.8)
    assert should_refuse([], 0.5)


def test_low_score_refuses_after_only_the_scope_check(fake_chat_factory):
    p, chat = pipeline(
        fake_chat_factory, ["in_scope"], [C2], refusal_threshold=0.8, rescue_rewrite=False
    )
    res = p.run("What is GraphRAG?")
    assert res.refused and res.refusal_reason == "low_retrieval_score"
    assert res.answer == REFUSAL_ANSWER and res.citations == []
    assert len(chat.calls) == 1 and res.usage.calls == 1  # the scope check, nothing else
    assert res.tool_used == "none" and not res.graded


def test_stream_refusal(fake_chat_factory):
    p, chat = pipeline(
        fake_chat_factory, ["in_scope"], [C2], refusal_threshold=0.8, rescue_rewrite=False
    )
    events = list(p.stream("What is GraphRAG?"))
    assert any(e["type"] == "token" and e["content"] == REFUSAL_ANSWER for e in events)
    assert events[-1]["result"].refused and len(chat.calls) == 1


def test_all_irrelevant_and_no_web_refuses(fake_chat_factory):
    p, chat = pipeline(fake_chat_factory, ['["irrelevant"]'], [C1])
    res = p.run("q")
    assert res.refused and res.refusal_reason == "no_context"
    assert len(chat.calls) == 1  # grading only, no answer call


def test_above_threshold_answers(fake_chat_factory):
    p, _ = pipeline(fake_chat_factory, ['["relevant"]', "Yes [1]."], [C1], refusal_threshold=0.8)
    assert not p.run("q").refused


# ── pipeline: rescue rewrite before refusing ─────────────────────────────────
class QueryRetriever:
    """Returns C1 (score 0.9) only for the formal query, C2 (0.7) otherwise."""

    name = "fake"

    def __init__(self) -> None:
        self.queries: list[str] = []

    def retrieve(self, query: str, k: int) -> list[RetrievedChunk]:
        self.queries.append(query)
        return [C1] if query == "formal query" else [C2]


def rescue_pipeline(fake_chat_factory, replies):
    settings = Settings(
        _env_file=None, web_fallback=False, enable_tracking=False, refusal_threshold=0.8
    )
    chat = fake_chat_factory(replies)
    retriever = QueryRetriever()
    return CragPipeline(settings, retriever, LLMClient(chat, "m")), chat, retriever


def test_rescue_rewrite_answers_when_rephrased_query_scores_high(fake_chat_factory):
    p, chat, retriever = rescue_pipeline(
        fake_chat_factory, ["in_scope", "formal query", '["relevant"]', "CRAG grades docs [1]."]
    )
    res = p.run("how does crag pick docs?")
    assert retriever.queries == ["how does crag pick docs?", "formal query"]
    assert res.rescued and not res.refused and res.rewrite_count == 0
    assert res.question == "how does crag pick docs?"
    assert "how does crag pick docs?" in chat.calls[-1][-1].content  # answers the user's question


def test_rescue_rewrite_runs_once_then_refuses(fake_chat_factory):
    p, chat, retriever = rescue_pipeline(fake_chat_factory, ["in_scope", "still casual"])
    res = p.run("What is GraphRAG?")
    assert res.rescued and res.refused and res.refusal_reason == "low_retrieval_score"
    assert len(retriever.queries) == 2 and len(chat.calls) == 2  # scope check + rescue


def test_rescue_rewrite_skipped_when_first_retrieval_passes(fake_chat_factory):
    p, chat, retriever = rescue_pipeline(fake_chat_factory, ['["relevant"]', "Yes [1]."])
    res = p.run("formal query")
    assert not res.rescued and not res.refused and len(retriever.queries) == 1


def test_stream_rescue_rewrite(fake_chat_factory):
    p, _, retriever = rescue_pipeline(
        fake_chat_factory, ["in_scope", "formal query", '["relevant"]', "CRAG grades docs [1]."]
    )
    events = list(p.stream("how does crag pick docs?"))
    final = events[-1]["result"]
    assert final.rescued and not final.refused and retriever.queries[-1] == "formal query"
    assert any("rephrasing" in e.get("message", "").lower() for e in events)


def test_stream_rescue_then_refuse(fake_chat_factory):
    p, chat, _ = rescue_pipeline(fake_chat_factory, ["in_scope", "still casual"])
    events = list(p.stream("What is GraphRAG?"))
    assert events[-1]["result"].refused and events[-1]["result"].rescued
    assert len(chat.calls) == 2
