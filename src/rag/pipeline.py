"""Corrective RAG (CRAG) pipeline with grounded, cited answers.

retrieve -> (rescue_query -> retrieve | refuse
             | grade_chunks -> (answer | web_search -> answer | rewrite_query -> retrieve))

* Refusal gate: if the best retrieval score is below ``refusal_threshold`` the
  question is treated as not covered by the indexed papers and no answer is
  generated (``refused=True``). Same when nothing relevant survives grading and
  the web fallback finds nothing.
* Rescue: before refusing, the question is rewritten once into the papers'
  vocabulary and retrieved again (``rescue_rewrite``); the gate then applies to
  the new retrieval. Casually worded questions otherwise score too low.
* Answers cite the numbered context inline ([1], [2]); the citations come back
  as ``{n, chunk_id, source, page, snippet}`` (web results: ``source="web"``).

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
from rag.generation.citations import (
    Citation,
    ContextItem,
    build_citations,
    format_context,
    number_context,
)
from rag.generation.grading import grade_batch
from rag.generation.llm import LLMClient, UsageMeter
from rag.generation.prompts import ANSWER_SYSTEM, REFUSAL_ANSWER
from rag.retrieval.base import RetrievedChunk, Retriever
from rag.retrieval.rewrite import rescue_query, rewrite_query
from rag.retrieval.web import WebResult, format_web_context, web_search


class CragState(TypedDict):
    question: str
    original_question: str
    rewrite_count: int
    rescued: bool
    retrieved: list[RetrievedChunk]
    grades: list[str]
    web_results: list[WebResult]
    answer: str
    citations: list[Citation]
    refused: bool
    refusal_reason: str
    meter: UsageMeter


@dataclass
class PipelineResult:
    question: str
    answer: str
    retrieved: list[RetrievedChunk]
    grades: list[str]
    web_results: list[WebResult]
    rewrite_count: int
    latency_ms: float
    usage: UsageMeter = field(default_factory=UsageMeter)
    citations: list[Citation] = field(default_factory=list)
    refused: bool = False
    refusal_reason: str = ""
    rescued: bool = False  # the refusal gate's rescue rewrite ran

    @property
    def web_context(self) -> str:
        return format_web_context(self.web_results)

    @property
    def sources(self) -> list[str]:
        return summarize_sources(self.retrieved, self.grades)

    @property
    def tool_used(self) -> str:
        return tool_used(self.grades, self.web_context)

    @property
    def chunk_grades(self) -> dict[str, int]:
        return count_grades(self.grades)

    @property
    def top_score(self) -> float | None:
        return self.retrieved[0].score if self.retrieved else None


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


def should_refuse(retrieved: list[RetrievedChunk], threshold: float) -> bool:
    """Refusal gate on the best retrieval score (off when threshold <= 0)."""
    if threshold <= 0:
        return False
    return not retrieved or retrieved[0].score < threshold


def context_items(
    retrieved: list[RetrievedChunk], grades: list[str], web_results: list[WebResult]
) -> list[ContextItem]:
    kept = [c for c, g in zip(retrieved, grades, strict=False) if g != "irrelevant"]
    return number_context(kept, web_results)


def build_answer_messages(question: str, items: list[ContextItem]) -> list[BaseMessage]:
    return [
        SystemMessage(content=ANSWER_SYSTEM),
        HumanMessage(
            content=f"Sources:\n{format_context(items)}\n\n<question>\n{question}\n</question>"
        ),
    ]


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
            print(f"  Chunk {i} [{c.source} p.{c.page}] score={c.score:.3f}")
        return {"retrieved": retrieved, "grades": [], "web_results": []}

    def _gate(self, state: CragState) -> str:
        if state.get("rewrite_count", 0) == 0 and should_refuse(
            state["retrieved"], self.settings.refusal_threshold
        ):
            if self.settings.rescue_rewrite and not state.get("rescued", False):
                return "rescue_query"
            return "refuse"
        return "grade_chunks"

    def _rescue(self, state: CragState) -> dict[str, Any]:
        print("\n[Node: rescue_query]  best score below the refusal threshold")
        new_q = rescue_query(self.llm, state["original_question"], state["meter"])
        print(f"  Rewritten: {new_q!r}")
        return {"question": new_q, "rescued": True}

    def _refuse(self, state: CragState) -> dict[str, Any]:
        top = state["retrieved"][0].score if state["retrieved"] else 0.0
        print(f"\n[Node: refuse]  top score {top:.3f} < {self.settings.refusal_threshold}")
        return {
            "answer": REFUSAL_ANSWER,
            "refused": True,
            "refusal_reason": "low_retrieval_score",
        }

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
        return {"web_results": results}

    def _rewrite(self, state: CragState) -> dict[str, Any]:
        n = state.get("rewrite_count", 0)
        print(f"\n[Node: rewrite_query]  attempt {n + 1}/{self.settings.max_rewrites}")
        new_q = rewrite_query(
            self.llm, state["original_question"], state["question"], state["meter"]
        )
        print(f"  Rewritten: {new_q!r}")
        return {"question": new_q, "rewrite_count": n + 1}

    def _answer(self, state: CragState) -> dict[str, Any]:
        items = context_items(state["retrieved"], state["grades"], state["web_results"])
        print(f"\n[Node: answer]  context items={len(items)}")
        if not items:
            return {"answer": REFUSAL_ANSWER, "refused": True, "refusal_reason": "no_context"}
        messages = build_answer_messages(state["original_question"], items)
        answer = self.llm.invoke(messages, state["meter"]).text
        return {"answer": answer, "citations": build_citations(answer, items)}

    def _build_graph(self) -> Any:
        from langgraph.graph import END, StateGraph

        g = StateGraph(CragState)
        g.add_node("retrieve", self._retrieve)
        g.add_node("refuse", self._refuse)
        g.add_node("rescue_query", self._rescue)
        g.add_node("grade_chunks", self._grade)
        g.add_node("web_search", self._web)
        g.add_node("rewrite_query", self._rewrite)
        g.add_node("answer", self._answer)
        g.set_entry_point("retrieve")
        g.add_conditional_edges(
            "retrieve",
            self._gate,
            {"refuse": "refuse", "rescue_query": "rescue_query", "grade_chunks": "grade_chunks"},
        )
        g.add_conditional_edges(
            "grade_chunks",
            self._route,
            {"answer": "answer", "web_search": "web_search", "rewrite_query": "rewrite_query"},
        )
        g.add_edge("web_search", "answer")
        g.add_edge("rewrite_query", "retrieve")
        g.add_edge("rescue_query", "retrieve")
        g.add_edge("refuse", END)
        g.add_edge("answer", END)
        return g.compile()

    # -- entry points --------------------------------------------------------
    def initial_state(self, question: str) -> CragState:
        return {
            "question": question,
            "original_question": question,
            "rewrite_count": 0,
            "rescued": False,
            "retrieved": [],
            "grades": [],
            "web_results": [],
            "answer": "",
            "citations": [],
            "refused": False,
            "refusal_reason": "",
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
            web_results=final["web_results"],
            rewrite_count=final["rewrite_count"],
            latency_ms=round((time.perf_counter() - t0) * 1000, 1),
            usage=final["meter"],
            citations=final["citations"],
            refused=final["refused"],
            refusal_reason=final["refusal_reason"],
            rescued=final["rescued"],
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
        rescued = False
        retrieved: list[RetrievedChunk] = []
        grades: list[str] = []
        web_results: list[WebResult] = []

        def result(answer: str, **kw: Any) -> dict[str, Any]:
            return {
                "type": "result",
                "result": PipelineResult(
                    question=question,
                    answer=answer,
                    retrieved=retrieved,
                    grades=grades,
                    web_results=web_results,
                    rewrite_count=rewrite_count,
                    latency_ms=round((time.perf_counter() - t0) * 1000, 1),
                    usage=meter,
                    rescued=rescued,
                    **kw,
                ),
            }

        while True:
            yield {"type": "status", "message": f"Retrieving chunks for: {current!r}"}
            retrieved = self.retriever.retrieve(current, self.settings.top_k)
            yield {"type": "status", "message": f"Retrieved {len(retrieved)} chunks"}

            if rewrite_count == 0 and should_refuse(retrieved, self.settings.refusal_threshold):
                top = retrieved[0].score if retrieved else 0.0
                if self.settings.rescue_rewrite and not rescued:
                    yield {
                        "type": "status",
                        "message": f"Best match scores {top:.2f} (< {self.settings.refusal_threshold})"
                        " — rephrasing the question once before giving up...",
                    }
                    current = rescue_query(self.llm, question, meter)
                    rescued = True
                    yield {"type": "status", "message": f"Query rewritten to: {current!r}"}
                    continue
                yield {
                    "type": "status",
                    "message": f"Best match scores {top:.2f} (< {self.settings.refusal_threshold}) "
                    "— not covered by the indexed papers",
                }
                yield {"type": "token", "content": REFUSAL_ANSWER}
                yield result(REFUSAL_ANSWER, refused=True, refusal_reason="low_retrieval_score")
                return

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

            web_results = []
            if step == "web_search" and self.settings.web_fallback:
                yield {"type": "status", "message": "Searching web (DuckDuckGo)..."}
                web_results = web_search(question, self.settings.web_max_results)
                yield {
                    "type": "status",
                    "message": f"Got {len(web_results)} web results"
                    if web_results
                    else "No web results returned",
                }
            break

        items = context_items(retrieved, grades, web_results)
        if not items:
            yield {"type": "status", "message": "Nothing relevant found — not answering"}
            yield {"type": "token", "content": REFUSAL_ANSWER}
            yield result(REFUSAL_ANSWER, refused=True, refusal_reason="no_context")
            return

        yield {"type": "status", "message": "Generating answer..."}
        answer = ""
        for token in self.llm.stream(build_answer_messages(question, items), meter):
            answer += token
            yield {"type": "token", "content": token}
        answer = answer.strip()
        yield result(answer, citations=build_citations(answer, items))
