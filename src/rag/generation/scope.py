"""Scope check: is a question about RAG / retrieval / LLM / NLP research at all?

Runs only after the refusal gate fails (see ``pipeline.py``), so questions that retrieve
well never pay for it. It must never block a real question: an empty, unparseable or
failed reply counts as in scope.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage

from rag.generation.llm import LLMCallError, LLMClient, UsageMeter
from rag.generation.prompts import SCOPE_PROMPT

ScopeStatus = Literal["in_scope", "off_topic", "empty", "failed"]


@dataclass(frozen=True)
class ScopeResult:
    status: ScopeStatus

    @property
    def off_topic(self) -> bool:
        return self.status == "off_topic"


def parse_scope(reply: str) -> ScopeStatus:
    text = reply.strip().lower()
    if not text:
        return "empty"
    if "off_topic" in text or "off-topic" in text or "off topic" in text:
        return "off_topic"
    # Anything else, including replies we can't read, keeps the question.
    return "in_scope"


def check_scope(llm: LLMClient, question: str, meter: UsageMeter | None = None) -> ScopeResult:
    try:
        reply = llm.invoke(
            [
                SystemMessage(content=SCOPE_PROMPT),
                HumanMessage(content=f"<question>\n{question}\n</question>"),
            ],
            meter,
        ).text
    except LLMCallError as exc:
        print(f"  [Scope] LLM call failed, treating as in scope: {exc}")
        return ScopeResult("failed")
    status = parse_scope(reply)
    if status == "empty":
        print("  [Scope] Empty reply, treating as in scope")
    return ScopeResult(status)
