from rag.pipeline import build_answer_messages, route, summarize_sources, tool_used
from rag.retrieval.base import RetrievedChunk


def test_route():
    assert route(["relevant", "ambiguous"], 0, 2) == "answer"
    assert route(["relevant", "irrelevant"], 0, 2) == "web_search"
    assert route(["ambiguous", "ambiguous"], 0, 2) == "rewrite_query"
    assert route(["ambiguous", "ambiguous"], 2, 2) == "web_search"


def test_sources_skip_irrelevant_and_dedupe():
    cs = [
        RetrievedChunk("a", "t", "x.pdf", 1, 0.9),
        RetrievedChunk("b", "t", "x.pdf", 1, 0.8),
        RetrievedChunk("c", "t", "y.pdf", 2, 0.7),
    ]
    assert summarize_sources(cs, ["relevant", "ambiguous", "irrelevant"]) == ["x.pdf:1"]


def test_tool_used():
    assert tool_used(["relevant"], "") == "retrieval"
    assert tool_used(["relevant"], "web") == "both"
    assert tool_used(["irrelevant"], "web") == "web_search"


def test_answer_messages_without_context_fall_back_to_general_knowledge():
    msgs = build_answer_messages("q", [], [], "")
    assert "general knowledge" in msgs[0].content and msgs[1].content == "q"
