"""Corrective RAG (CRAG) pipeline.

retrieve -> grade_chunks -> (answer | web_search -> answer | rewrite_query -> retrieve)

``CragPipeline.run`` executes the LangGraph graph (used by ``/ask`` and the
evaluation harness); ``CragPipeline.stream`` runs the same steps as a
generator of SSE-ready events (used by ``/ask/stream``).
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any, TypedDict

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from rag.config import Settings
from rag.generation.grading import grade_batch
from rag.generation.llm import LLMClient, UsageMeter
from rag.generation.prompts import ANSWER_SYSTEM, NO_CONTEXT_SYSTEM
from rag.retrieval.base import RetrievedChunk, Retriever
from rag.retrieval.rewrite import rewrite_query
from rag.retrieval.web import format_web_context, web_search


class CragState(TypedDict):
    question: str
    original_question: str
    rewrite_count: int
    retrieved: list[RetrievedChunk]
    grades: list[str]
    web_context: str
    answer: str
    meter: UsageMeter


@dataclass
class PipelineResult:
    question: str
    answer: str
    retrieved: list[RetrievedChunk]
    grades: list[str]
    web_context: str
    rewrite_count: int
    latency_ms: float
    usage: UsageMeter = field(default_factory=UsageMeter)

    @property
    def sources(self) -> list[str]:
        return summarize_sources(self.retrieved, self.grades)

    @property
    def tool_used(self) -> str:
        return tool_used(self.grades, self.web_context)

    @property
    def chunk_grades(self) -> dict[str, int]:
        return count_grades(self.grades)


# ── Shared helpers ───────────────────────────────────────────────────────────
def route(grades: list[str], rewrite_count: int, max_rewrites: int) -> str:
    """Next step after grading: ``answer``, ``web_search`` or ``rewrite_query``."""
    has_irrelevant = any(g == "irrelevant" for g in grades)
    all_ambiguous = all(g == "ambiguous" for g in grades)
    if all_ambiguous and rewrite_count < max_rewrites:
        return "rewrite_query"
    if has_irrelevant or (all_ambiguous and rewrite_count >= max_rewrites):
        return "web_search"
    return "answer"


def summarize_sources(retrieved: list[RetrievedChunk], grades: list[str]) -> list[str]:
    return list(
        dict.fromkeys(
            f"{c.source}:{c.page}"
            for c, g in zip(retrieved, grades, strict=False)
            if g != "irrelevant"
        )
    )


def tool_used(grades: list[str], web_context: str) -> str:
    has_rag = any(g != "irrelevant" for g in grades)
    has_web = bool(web_context)
    if has_rag and has_web:
        return "both"
    return "web_search" if has_web else "retrieval"


def count_grades(grades: list[str]) -> dict[str, int]:
    return {
        "relevant": grades.count("relevant"),
        "irrelevant": grades.count("irrelevant"),
        "ambiguous": grades.count("ambiguous"),
    }


def build_answer_messages(
    question: str, retrieved: list[RetrievedChunk], grades: list[str], web_context: str
) -> list[BaseMessage]:
    kept = [
        f"[Paper chunk {i} | {c.source}]\n{c.text.strip()}"
        for i, (c, g) in enumerate(zip(retrieved, grades, strict=False), 1)
        if g != "irrelevant"
    ]
    sections = []
    if kept:
        sections.append("=== Retrieved Paper Context ===\n" + "\n\n".join(kept))
    if web_context:
        sections.append("=== Web Search Results ===\n" + web_context)
    combined = "\n\n".join(sections)
    if combined:
        return [
            SystemMessage(content=ANSWER_SYSTEM),
            HumanMessage(content=f"Context:\n{combined}\n\nQuestion: {question}"),
        ]
    return [SystemMessage(content=NO_CONTEXT_SYSTEM), HumanMessage(content=question)]


# ── Pipeline ─────────────────────────────────────────────────────────────────
class CragPipeline:
    def __init__(self, settings: Settings, retriever: Retriever, llm: LLMClient) -> None:
        self.settings = settings
        self.retriever = retriever
        self.llm = llm
        self.graph = self._build_graph()

    # -- graph nodes ---------------------------------------------------------
    def _retrieve(self, state: CragState) -> dict[str, Any]:
        q = state["question"]
        n = state.get("rewrite_count", 0)
        print(f"\n[Node: retrieve] {f'(rewrite #{n})' if n else ''}  query={q!r}")
        retrieved = self.retriever.retrieve(q, self.settings.top_k)
        for i, c in enumerate(retrieved, 1):
            print(f"  Chunk {i} [{c.source} p.{c.page}]")
        return {"retrieved": retrieved, "grades": [], "web_context": ""}

    def _grade(self, state: CragState) -> dict[str, Any]:
        chunks = [c.text for c in state["retrieved"]]
        print(f"\n[Node: grade_chunks]  grading {len(chunks)} chunks in one call")
        grades = grade_batch(self.llm, state["question"], chunks, state["meter"])
        for i, (c, g) in enumerate(zip(state["retrieved"], grades, strict=False), 1):
            print(f"  Chunk {i} [{c.source}] → {g.upper()}")
        return {"grades": grades}

    def _route(self, state: CragState) -> str:
        step = route(state["grades"], state.get("rewrite_count", 0), self.settings.max_rewrites)
        if step == "web_search" and not self.settings.web_fallback:
            return "answer"
        return step

    def _web(self, state: CragState) -> dict[str, Any]:
        q = state["original_question"]
        print(f"\n[Node: web_search]  query={q!r}")
        results = web_search(q, self.settings.web_max_results)
        print(f"  Got {len(results)} web results." if results else "  No web results.")
        return {"web_context": format_web_context(results)}

    def _rewrite(self, state: CragState) -> dict[str, Any]:
        n = state.get("rewrite_count", 0)
        print(f"\n[Node: rewrite_query]  attempt {n + 1}/{self.settings.max_rewrites}")
        new_q = rewrite_query(
            self.llm, state["original_question"], state["question"], state["meter"]
        )
        print(f"  Rewritten: {new_q!r}")
        return {"question": new_q, "rewrite_count": n + 1}

    def _answer(self, state: CragState) -> dict[str, Any]:
        messages = build_answer_messages(
            state["original_question"], state["retrieved"], state["grades"], state["web_context"]
        )
        kept = sum(g != "irrelevant" for g in state["grades"])
        web = "yes" if state["web_context"] else "no"
        print(f"\n[Node: answer]  kept={kept}/{len(state['grades'])}, web={web}")
        return {"answer": self.llm.invoke(messages, state["meter"]).text}

    def _build_graph(self) -> Any:
        from langgraph.graph import END, StateGraph

        g = StateGraph(CragState)
        g.add_node("retrieve", self._retrieve)
        g.add_node("grade_chunks", self._grade)
        g.add_node("web_search", self._web)
        g.add_node("rewrite_query", self._rewrite)
        g.add_node("answer", self._answer)
        g.set_entry_point("retrieve")
        g.add_edge("retrieve", "grade_chunks")
        g.add_conditional_edges(
            "grade_chunks",
            self._route,
            {"answer": "answer", "web_search": "web_search", "rewrite_query": "rewrite_query"},
        )
        g.add_edge("web_search", "answer")
        g.add_edge("rewrite_query", "retrieve")
        g.add_edge("answer", END)
        return g.compile()

    # -- entry points --------------------------------------------------------
    def initial_state(self, question: str) -> CragState:
        return {
            "question": question,
            "original_question": question,
            "rewrite_count": 0,
            "retrieved": [],
            "grades": [],
            "web_context": "",
            "answer": "",
            "meter": UsageMeter(),
        }

    def run(self, question: str) -> PipelineResult:
        t0 = time.perf_counter()
        final = self.graph.invoke(self.initial_state(question))
        return PipelineResult(
            question=question,
            answer=final["answer"],
            retrieved=final["retrieved"],
            grades=final["grades"],
            web_context=final["web_context"],
            rewrite_count=final["rewrite_count"],
            latency_ms=round((time.perf_counter() - t0) * 1000, 1),
            usage=final["meter"],
        )

    def stream(self, question: str) -> Iterator[dict[str, Any]]:
        """Run the pipeline step by step, yielding status/token events.

        The last event is ``{"type": "result", "result": PipelineResult}``; the
        API turns it into the public ``done`` event.
        """
        t0 = time.perf_counter()
        meter = UsageMeter()
        current = question
        rewrite_count = 0
        retrieved: list[RetrievedChunk] = []
        grades: list[str] = []
        web_context = ""

        while True:
            yield {"type": "status", "message": f"Retrieving chunks for: {current!r}"}
            retrieved = self.retriever.retrieve(current, self.settings.top_k)
            yield {"type": "status", "message": f"Retrieved {len(retrieved)} chunks"}

            yield {"type": "status", "message": f"Grading {len(retrieved)} chunks..."}
            grades = grade_batch(self.llm, current, [c.text for c in retrieved], meter)
            for i, (c, g) in enumerate(zip(retrieved, grades, strict=False), 1):
                yield {"type": "status", "message": f"Chunk {i} [{c.source}]: {g.upper()}"}

            step = route(grades, rewrite_count, self.settings.max_rewrites)
            if step == "rewrite_query":
                yield {
                    "type": "status",
                    "message": f"All chunks ambiguous — rewriting query (attempt {rewrite_count + 1})...",
                }
                current = rewrite_query(self.llm, question, current, meter)
                rewrite_count += 1
                yield {"type": "status", "message": f"Query rewritten to: {current!r}"}
                continue

            web_context = ""
            if step == "web_search" and self.settings.web_fallback:
                yield {"type": "status", "message": "Searching web (DuckDuckGo)..."}
                results = web_search(question, self.settings.web_max_results)
                if results:
                    web_context = format_web_context(results)
                    yield {"type": "status", "message": f"Got {len(results)} web results"}
                else:
                    yield {"type": "status", "message": "No web results returned"}
            break

        yield {"type": "status", "message": "Generating answer..."}
        messages = build_answer_messages(question, retrieved, grades, web_context)
        answer = ""
        for token in self.llm.stream(messages, meter):
            answer += token
            yield {"type": "token", "content": token}

        yield {
            "type": "result",
            "result": PipelineResult(
                question=question,
                answer=answer,
                retrieved=retrieved,
                grades=grades,
                web_context=web_context,
                rewrite_count=rewrite_count,
                latency_ms=round((time.perf_counter() - t0) * 1000, 1),
                usage=meter,
            ),
        }
