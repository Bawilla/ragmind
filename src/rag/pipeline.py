"""Corrective RAG (CRAG) pipeline with grounded, cited answers.

retrieve -> grade_chunks -> (answer | web_search -> answer | rewrite_query -> retrieve)
         \\-> (best score below the gate) scope_check -> off_topic
                                                    \\-> rescue_query -> retrieve | refuse

* Refusal gate: if the best retrieval score (sigmoid of the reranker logit) is below
  ``refusal_threshold`` the question may not be covered by the indexed papers.
* Scope check: only then, one cheap LLM call asks whether the question is about RAG /
  retrieval / LLM / NLP research at all. Off-topic questions get a short pointer to the
  example questions (``refused=True``, ``refusal_reason="off_topic"``) and no rescue.
  An empty or failed scope check counts as on-topic, so it never blocks a real question.
* Rescue: an on-topic question is rewritten once into the papers' vocabulary
  (``rescue_rewrite``) and retrieved again; the gate then applies to the new retrieval,
  and the question is refused (``low_retrieval_score``) if it still scores too low. If the
  rewrite fails, comes back empty or matches the question, the second retrieval is skipped.
* Questions that pass the gate pay for neither call: they are graded, then answered,
  rewritten (all chunks ambiguous) or topped up from a web search (some irrelevant).
* Answers cite the numbered context inline ([1], [2]); the citations come back as
  ``{n, chunk_id, source, page, snippet}`` (web results: ``source="web"``).
* Every step adds a line to ``trace``. ``/ask/stream`` sends the same lines as status
  events.

``CragPipeline.run`` executes the LangGraph graph (used by ``/ask`` and the evaluation
harness); ``CragPipeline.stream`` runs the same steps as a generator of SSE-ready events
(used by ``/ask/stream``). When an LLM call fails for good, ``stream`` and
``run(fail_soft=True)`` return a result with ``error`` set instead of raising.
"""

from __future__ import annotations

import operator
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Annotated, Any, Literal, TypedDict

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
from rag.generation.llm import DailyLimitError, LLMCallError, LLMClient, UsageMeter
from rag.generation.prompts import (
    ANSWER_SYSTEM,
    DAILY_LIMIT_ANSWER,
    ERROR_ANSWER,
    OFF_TOPIC_ANSWER,
    REFUSAL_ANSWER,
)
from rag.generation.scope import ScopeResult, check_scope
from rag.retrieval.base import RetrievedChunk, Retriever
from rag.retrieval.rewrite import Rewrite, rescue_query, rewrite_query
from rag.retrieval.web import WebResult, format_web_context, web_search

Step = Literal["answer", "web_search", "rewrite_query"]


class CragState(TypedDict):
    question: str
    original_question: str
    rewrite_count: int
    rescued: bool
    scope_checked: bool
    off_topic: bool
    skip_retrieval: bool  # the last rewrite produced nothing to retrieve with
    retrieved: list[RetrievedChunk]
    grades: list[str]
    web_results: list[WebResult]
    answer: str
    citations: list[Citation]
    refused: bool
    refusal_reason: str
    trace: Annotated[list[str], operator.add]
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
    off_topic: bool = False  # the scope check turned the question away
    error: str = ""  # an LLM call failed for good; ``answer`` is ERROR_ANSWER
    fallback_model: str = ""  # set when the primary model's daily cap forced a fallback
    trace: list[str] = field(default_factory=list)

    @property
    def web_context(self) -> str:
        return format_web_context(self.web_results)

    @property
    def sources(self) -> list[str]:
        return summarize_sources(self.retrieved, self.grades)

    @property
    def tool_used(self) -> str:
        if self.error or self.refused:
            return "none"
        return tool_used(self.grades, self.web_context)

    @property
    def graded(self) -> bool:
        return bool(self.grades)

    @property
    def chunk_grades(self) -> dict[str, int]:
        return count_grades(self.grades)

    @property
    def top_score(self) -> float | None:
        return self.retrieved[0].score if self.retrieved else None


# ── Shared helpers ───────────────────────────────────────────────────────────
def route(grades: list[str], rewrite_count: int, max_rewrites: int) -> Step:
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
    """Where the answer's evidence came from: retrieval, web_search, both or none."""
    has_rag = any(g != "irrelevant" for g in grades)
    has_web = bool(web_context)
    if has_rag and has_web:
        return "both"
    if has_web:
        return "web_search"
    return "retrieval" if has_rag else "none"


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


# ── Trace lines (identical for run and stream) ───────────────────────────────
def fmt_score(score: float) -> str:
    """Three significant digits, so 0.0008 doesn't print as 0.00."""
    return f"{score:.3g}"


def best_score_text(retrieved: list[RetrievedChunk]) -> str:
    if not retrieved:
        return "No chunks retrieved"
    top = retrieved[0]
    scale = "reranker" if top.retriever == "rerank" else top.retriever
    return f"Best match scores {fmt_score(top.score)} ({scale})"


def gate_line(retrieved: list[RetrievedChunk], threshold: float, next_step: str) -> str:
    if should_refuse(retrieved, threshold):
        return f"{best_score_text(retrieved)} < {threshold} — {next_step}"
    if threshold <= 0:
        return f"{best_score_text(retrieved)} (refusal gate off) — grading chunks"
    return f"{best_score_text(retrieved)} ≥ {threshold} — grading chunks"


SCOPE_LINES = {
    "in_scope": "Scope check → on-topic",
    "off_topic": "Scope check → off-topic — not searching further",
    "empty": "Scope check returned nothing — treating as on-topic",
    "failed": "Scope check failed — treating as on-topic",
}

REWRITE_SKIP_LINES = {
    "failed": "Rewrite failed — skipping",
    "empty": "Rewrite returned nothing — skipping",
    "unchanged": "Rewrite matches the query — skipping the second retrieval",
}


def rewrite_line(rw: Rewrite) -> str:
    return f"Query rewritten to: {rw.query!r}" if rw.query else REWRITE_SKIP_LINES[rw.status]


def route_line(grades: list[str], step: str, web_fallback: bool) -> str:
    g = count_grades(grades)
    counts = f"{g['relevant']} relevant · {g['ambiguous']} ambiguous · {g['irrelevant']} irrelevant"
    if step == "rewrite_query":
        return f"{counts} → rewriting the query (all chunks ambiguous)"
    if step == "web_search":
        why = "some chunks irrelevant" if g["irrelevant"] else "still ambiguous after rewrites"
        if not web_fallback:
            return f"{counts} → answering from the papers ({why}; web search is off)"
        return f"{counts} → web search ({why})"
    return f"{counts} → answering from the papers"


def after_skipped_rewrite(web_fallback: bool) -> str:
    """The step a skipped rewrite moves on to: what happens once rewrites run out."""
    return "web_search" if web_fallback else "answer"


def error_line(exc: BaseException) -> str:
    if isinstance(exc, DailyLimitError):
        return f"Daily LLM request limit reached — stopping ({exc})"
    return f"LLM call failed after retries — stopping ({exc})"


def error_answer(exc: BaseException) -> str:
    return DAILY_LIMIT_ANSWER if isinstance(exc, DailyLimitError) else ERROR_ANSWER


def fallback_used(meter: UsageMeter, primary: str) -> str:
    """Models other than ``primary`` that answered calls in this request ("" if none)."""
    return ", ".join(m for m in meter.by_model if m != primary)


def fallback_line(primary: str, used: str) -> str:
    return f"{primary} hit its daily request limit — used {used} instead"


# ── Pipeline ─────────────────────────────────────────────────────────────────
class CragPipeline:
    def __init__(self, settings: Settings, retriever: Retriever, llm: LLMClient) -> None:
        self.settings = settings
        self.retriever = retriever
        self.llm = llm
        self.graph = self._build_graph()

    def _gate_step(self, state: CragState) -> str:
        """After retrieve: ``grade_chunks``, ``scope_check`` or ``refuse``."""
        if state.get("rewrite_count", 0) == 0 and should_refuse(
            state["retrieved"], self.settings.refusal_threshold
        ):
            return "refuse" if state.get("scope_checked", False) else "scope_check"
        return "grade_chunks"

    # -- graph nodes ---------------------------------------------------------
    def _retrieve(self, state: CragState) -> dict[str, Any]:
        q = state["question"]
        n = state.get("rewrite_count", 0)
        print(f"\n[Node: retrieve] {f'(rewrite #{n})' if n else ''}  query={q!r}")
        retrieved = self.retriever.retrieve(q, self.settings.top_k)
        for i, c in enumerate(retrieved, 1):
            print(f"  Chunk {i} [{c.source} p.{c.page}] score={c.score:.4g}")
        trace = [f"Retrieving chunks for: {q!r}", f"Retrieved {len(retrieved)} chunks"]
        step = self._gate_step({**state, "retrieved": retrieved})
        if step == "scope_check":
            trace.append(
                gate_line(
                    retrieved,
                    self.settings.refusal_threshold,
                    "checking the question is about RAG research...",
                )
            )
        elif step == "grade_chunks" and n == 0:
            trace.append(gate_line(retrieved, self.settings.refusal_threshold, ""))
        return {"retrieved": retrieved, "grades": [], "web_results": [], "trace": trace}

    def _scope(self, state: CragState) -> dict[str, Any]:
        print("\n[Node: scope_check]  best score below the refusal threshold")
        res: ScopeResult = check_scope(self.llm, state["original_question"], state["meter"])
        print(f"  Scope: {res.status}")
        trace = [SCOPE_LINES[res.status]]
        if not res.off_topic and self.settings.rescue_rewrite:
            trace.append("Rephrasing the question once before giving up...")
        return {"scope_checked": True, "off_topic": res.off_topic, "trace": trace}

    def _after_scope(self, state: CragState) -> str:
        if state["off_topic"]:
            return "off_topic"
        return "rescue_query" if self.settings.rescue_rewrite else "refuse"

    def _off_topic(self, state: CragState) -> dict[str, Any]:
        print("\n[Node: off_topic]")
        return {"answer": OFF_TOPIC_ANSWER, "refused": True, "refusal_reason": "off_topic"}

    def _rescue(self, state: CragState) -> dict[str, Any]:
        print("\n[Node: rescue_query]")
        rw = rescue_query(self.llm, state["original_question"], state["meter"])
        print(f"  Rewrite: {rw.status} {rw.query!r}")
        update: dict[str, Any] = {
            "rescued": True,
            "skip_retrieval": rw.query is None,
            "trace": [rewrite_line(rw)],
        }
        if rw.query:
            update["question"] = rw.query
        return update

    def _after_rescue(self, state: CragState) -> str:
        return "refuse" if state["skip_retrieval"] else "retrieve"

    def _refuse(self, state: CragState) -> dict[str, Any]:
        top = state["retrieved"][0].score if state["retrieved"] else 0.0
        print(f"\n[Node: refuse]  top score {top:.4g} < {self.settings.refusal_threshold}")
        line = (
            f"{best_score_text(state['retrieved'])} < {self.settings.refusal_threshold} "
            "— not covered by the indexed papers"
        )
        return {
            "answer": REFUSAL_ANSWER,
            "refused": True,
            "refusal_reason": "low_retrieval_score",
            "trace": [line],
        }

    def _grade(self, state: CragState) -> dict[str, Any]:
        chunks = [c.text for c in state["retrieved"]]
        print(f"\n[Node: grade_chunks]  grading {len(chunks)} chunks in one call")
        grades = grade_batch(self.llm, state["question"], chunks, state["meter"])
        trace = [f"Grading {len(chunks)} chunks..."]
        for i, (c, g) in enumerate(zip(state["retrieved"], grades, strict=False), 1):
            print(f"  Chunk {i} [{c.source}] → {g.upper()}")
            trace.append(f"Chunk {i} [{c.source}]: {g.upper()}")
        step = route(grades, state.get("rewrite_count", 0), self.settings.max_rewrites)
        trace.append(route_line(grades, step, self.settings.web_fallback))
        return {"grades": grades, "trace": trace}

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
        return {
            "web_results": results,
            "trace": [
                "Searching web (DuckDuckGo)...",
                f"Got {len(results)} web results" if results else "No web results returned",
            ],
        }

    def _rewrite(self, state: CragState) -> dict[str, Any]:
        n = state.get("rewrite_count", 0)
        print(f"\n[Node: rewrite_query]  attempt {n + 1}/{self.settings.max_rewrites}")
        rw = rewrite_query(self.llm, state["original_question"], state["question"], state["meter"])
        print(f"  Rewrite: {rw.status} {rw.query!r}")
        trace = [f"Rewriting query (attempt {n + 1})...", rewrite_line(rw)]
        if rw.query is None:
            nxt = after_skipped_rewrite(self.settings.web_fallback)
            trace.append("→ web search" if nxt == "web_search" else "→ answering from the papers")
            return {"skip_retrieval": True, "trace": trace}
        return {
            "question": rw.query,
            "rewrite_count": n + 1,
            "skip_retrieval": False,
            "trace": trace,
        }

    def _after_rewrite(self, state: CragState) -> str:
        if state["skip_retrieval"]:
            return after_skipped_rewrite(self.settings.web_fallback)
        return "retrieve"

    def _answer(self, state: CragState) -> dict[str, Any]:
        items = context_items(state["retrieved"], state["grades"], state["web_results"])
        print(f"\n[Node: answer]  context items={len(items)}")
        if not items:
            return {
                "answer": REFUSAL_ANSWER,
                "refused": True,
                "refusal_reason": "no_context",
                "trace": ["Nothing relevant found — not answering"],
            }
        messages = build_answer_messages(state["original_question"], items)
        answer = self.llm.invoke(messages, state["meter"]).text
        return {
            "answer": answer,
            "citations": build_citations(answer, items),
            "trace": ["Generating answer..."],
        }

    def _build_graph(self) -> Any:
        from langgraph.graph import END, StateGraph

        g = StateGraph(CragState)
        g.add_node("retrieve", self._retrieve)
        g.add_node("scope_check", self._scope)
        g.add_node("off_topic", self._off_topic)
        g.add_node("refuse", self._refuse)
        g.add_node("rescue_query", self._rescue)
        g.add_node("grade_chunks", self._grade)
        g.add_node("web_search", self._web)
        g.add_node("rewrite_query", self._rewrite)
        g.add_node("answer", self._answer)
        g.set_entry_point("retrieve")
        g.add_conditional_edges(
            "retrieve",
            self._gate_step,
            {"scope_check": "scope_check", "refuse": "refuse", "grade_chunks": "grade_chunks"},
        )
        g.add_conditional_edges(
            "scope_check",
            self._after_scope,
            {"off_topic": "off_topic", "rescue_query": "rescue_query", "refuse": "refuse"},
        )
        g.add_conditional_edges(
            "rescue_query", self._after_rescue, {"retrieve": "retrieve", "refuse": "refuse"}
        )
        g.add_conditional_edges(
            "grade_chunks",
            self._route,
            {"answer": "answer", "web_search": "web_search", "rewrite_query": "rewrite_query"},
        )
        g.add_conditional_edges(
            "rewrite_query",
            self._after_rewrite,
            {"retrieve": "retrieve", "web_search": "web_search", "answer": "answer"},
        )
        g.add_edge("web_search", "answer")
        g.add_edge("off_topic", END)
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
            "scope_checked": False,
            "off_topic": False,
            "skip_retrieval": False,
            "retrieved": [],
            "grades": [],
            "web_results": [],
            "answer": "",
            "citations": [],
            "refused": False,
            "refusal_reason": "",
            "trace": [],
            "meter": UsageMeter(),
        }

    def run(self, question: str, *, fail_soft: bool = False) -> PipelineResult:
        """Run the graph. With ``fail_soft`` an LLM failure returns a result with ``error``
        set (the API's choice); without it the error propagates (the eval harness's)."""
        t0 = time.perf_counter()
        state = self.initial_state(question)
        last: dict[str, Any] = dict(state)
        error = ""
        error_text = ""
        try:
            for snapshot in self.graph.stream(state, stream_mode="values"):
                last = snapshot
        except LLMCallError as exc:
            if not fail_soft:
                raise
            print(f"\n[Pipeline] {exc!r}")
            error, error_text = str(exc), error_answer(exc)
            last = {**last, "trace": [*last["trace"], error_line(exc)]}
        trace = list(last["trace"])
        used = fallback_used(last["meter"], self.llm.model)
        if used:
            trace.append(fallback_line(self.llm.model, used))
        return PipelineResult(
            question=question,
            answer=error_text if error else last["answer"],
            retrieved=last["retrieved"],
            grades=last["grades"],
            web_results=last["web_results"],
            rewrite_count=last["rewrite_count"],
            latency_ms=round((time.perf_counter() - t0) * 1000, 1),
            usage=last["meter"],
            citations=[] if error else last["citations"],
            refused=False if error else last["refused"],
            refusal_reason="" if error else last["refusal_reason"],
            rescued=last["rescued"],
            off_topic=False if error else last["off_topic"],
            error=error,
            trace=trace,
            fallback_model=used,
        )

    def stream(self, question: str) -> Iterator[dict[str, Any]]:
        """Run the pipeline step by step, yielding status/token events.

        The last event is ``{"type": "result", "result": PipelineResult}``; the API turns
        it into the public ``done`` event. An LLM failure yields an ``error`` event first
        and a result with ``error`` set.
        """
        run = _StreamRun(question)
        try:
            for event in self._stream_steps(run):
                if event["type"] == "status":
                    run.trace.append(event["message"])
                elif event["type"] == "result":
                    yield from self._fallback_status(run, event["result"])
                yield event
        except LLMCallError as exc:
            print(f"\n[Pipeline] {exc!r}")
            line = error_line(exc)
            run.trace.append(line)
            yield {"type": "error", "message": line}
            # Clients clear any partial answer on "error"; this token replaces it.
            answer = error_answer(exc)
            yield {"type": "token", "content": answer}
            final = run.result(answer, error=str(exc))
            yield from self._fallback_status(run, final["result"])
            yield final

    def _fallback_status(self, run: _StreamRun, result: PipelineResult) -> Iterator[dict[str, Any]]:
        """Before the result: a status event when a fallback model answered any call."""
        used = fallback_used(run.meter, self.llm.model)
        if used:
            line = fallback_line(self.llm.model, used)
            run.trace.append(line)
            result.trace.append(line)
            result.fallback_model = used
            yield {"type": "status", "message": line}

    def _stream_steps(self, run: _StreamRun) -> Iterator[dict[str, Any]]:
        def status(message: str) -> dict[str, Any]:
            return {"type": "status", "message": message}

        threshold = self.settings.refusal_threshold
        question = run.question
        current = question
        while True:
            yield status(f"Retrieving chunks for: {current!r}")
            run.retrieved = self.retriever.retrieve(current, self.settings.top_k)
            yield status(f"Retrieved {len(run.retrieved)} chunks")

            if run.rewrite_count == 0 and should_refuse(run.retrieved, threshold):
                if not run.scope_checked:
                    yield status(
                        gate_line(
                            run.retrieved,
                            threshold,
                            "checking the question is about RAG research...",
                        )
                    )
                    scope = check_scope(self.llm, question, run.meter)
                    run.scope_checked = True
                    yield status(SCOPE_LINES[scope.status])
                    if scope.off_topic:
                        yield {"type": "token", "content": OFF_TOPIC_ANSWER}
                        yield run.result(
                            OFF_TOPIC_ANSWER,
                            refused=True,
                            refusal_reason="off_topic",
                            off_topic=True,
                        )
                        return
                    if self.settings.rescue_rewrite:
                        yield status("Rephrasing the question once before giving up...")
                        rw = rescue_query(self.llm, question, run.meter)
                        run.rescued = True
                        yield status(rewrite_line(rw))
                        if rw.query:
                            current = rw.query
                            continue
                yield status(
                    f"{best_score_text(run.retrieved)} < {threshold} "
                    "— not covered by the indexed papers"
                )
                yield {"type": "token", "content": REFUSAL_ANSWER}
                yield run.result(REFUSAL_ANSWER, refused=True, refusal_reason="low_retrieval_score")
                return
            if run.rewrite_count == 0:
                yield status(gate_line(run.retrieved, threshold, ""))

            yield status(f"Grading {len(run.retrieved)} chunks...")
            run.grades = grade_batch(self.llm, current, [c.text for c in run.retrieved], run.meter)
            for i, (c, g) in enumerate(zip(run.retrieved, run.grades, strict=False), 1):
                yield status(f"Chunk {i} [{c.source}]: {g.upper()}")

            step: str = route(run.grades, run.rewrite_count, self.settings.max_rewrites)
            yield status(route_line(run.grades, step, self.settings.web_fallback))
            if step == "rewrite_query":
                yield status(f"Rewriting query (attempt {run.rewrite_count + 1})...")
                rw = rewrite_query(self.llm, question, current, run.meter)
                yield status(rewrite_line(rw))
                if rw.query:
                    current = rw.query
                    run.rewrite_count += 1
                    continue
                step = after_skipped_rewrite(self.settings.web_fallback)
                yield status(
                    "→ web search" if step == "web_search" else "→ answering from the papers"
                )

            run.web_results = []
            if step == "web_search" and self.settings.web_fallback:
                yield status("Searching web (DuckDuckGo)...")
                run.web_results = web_search(question, self.settings.web_max_results)
                yield status(
                    f"Got {len(run.web_results)} web results"
                    if run.web_results
                    else "No web results returned"
                )
            break

        items = context_items(run.retrieved, run.grades, run.web_results)
        if not items:
            yield status("Nothing relevant found — not answering")
            yield {"type": "token", "content": REFUSAL_ANSWER}
            yield run.result(REFUSAL_ANSWER, refused=True, refusal_reason="no_context")
            return

        yield status("Generating answer...")
        answer = ""
        for token in self.llm.stream(build_answer_messages(question, items), run.meter):
            answer += token
            yield {"type": "token", "content": token}
        answer = answer.strip()
        yield run.result(answer, citations=build_citations(answer, items))


@dataclass
class _StreamRun:
    """Mutable state of one ``CragPipeline.stream`` call (kept so errors keep the trace)."""

    question: str
    t0: float = field(default_factory=time.perf_counter)
    meter: UsageMeter = field(default_factory=UsageMeter)
    rewrite_count: int = 0
    rescued: bool = False
    scope_checked: bool = False
    retrieved: list[RetrievedChunk] = field(default_factory=list)
    grades: list[str] = field(default_factory=list)
    web_results: list[WebResult] = field(default_factory=list)
    trace: list[str] = field(default_factory=list)

    def result(self, answer: str, **kw: Any) -> dict[str, Any]:
        return {
            "type": "result",
            "result": PipelineResult(
                question=self.question,
                answer=answer,
                retrieved=self.retrieved,
                grades=self.grades,
                web_results=self.web_results,
                rewrite_count=self.rewrite_count,
                latency_ms=round((time.perf_counter() - self.t0) * 1000, 1),
                usage=self.meter,
                rescued=self.rescued,
                trace=list(self.trace),
                **kw,
            ),
        }
