"""LLM query rewriting: after ambiguous grades, and to rescue a question the refusal gate
would turn away.

Both return a ``Rewrite``. ``query`` is None when there is nothing to retrieve again with:
the LLM call failed, the reply was empty, or the rewrite only differs from the query it
replaces in case or whitespace. The caller then skips the second retrieval instead of
repeating the first one, and ``status`` says why.

At ``reasoning_effort="low"`` gpt-oss replies with nothing (``finish_reason="stop"``, not a
token limit) when a question has no information need left once chit-chat is dropped. The
scope check now turns most such questions away before the rescue runs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from rag.generation.llm import LLMCallError, LLMClient, UsageMeter
from rag.generation.prompts import RESCUE_PROMPT, REWRITE_PROMPT
from rag.text import normalize_question, same_query

RewriteStatus = Literal["ok", "failed", "empty", "unchanged"]


@dataclass(frozen=True)
class Rewrite:
    query: str | None
    status: RewriteStatus
    raw: str = ""  # the cleaned LLM reply (for logs)


def _clean(text: str) -> str:
    return normalize_question(text.strip().strip('"').strip("'"))


def _rewrite(
    llm: LLMClient, messages: list[BaseMessage], replaces: str, meter: UsageMeter | None
) -> Rewrite:
    try:
        reply = llm.invoke(messages, meter).text
    except LLMCallError as exc:
        print(f"  [Rewrite] LLM call failed: {exc}")
        return Rewrite(None, "failed")
    text = _clean(reply)
    if not text:
        print(f"  [Rewrite] Nothing to rewrite (reply={reply!r})")
        return Rewrite(None, "empty", text)
    if same_query(text, replaces):
        print("  [Rewrite] Rewrite matches the query it replaces")
        return Rewrite(None, "unchanged", text)
    return Rewrite(text, "ok", text)


def rewrite_query(
    llm: LLMClient, original: str, current: str, meter: UsageMeter | None = None
) -> Rewrite:
    """Rewrite after an all-ambiguous grading; compared against ``current``."""
    messages: list[BaseMessage] = [
        SystemMessage(content=REWRITE_PROMPT),
        HumanMessage(content=f"Original: {original}\nCurrent: {current}"),
    ]
    return _rewrite(llm, messages, current, meter)


def rescue_query(llm: LLMClient, question: str, meter: UsageMeter | None = None) -> Rewrite:
    """Rewrite a low-scoring question into the papers' vocabulary for one more retrieval."""
    messages: list[BaseMessage] = [
        SystemMessage(content=RESCUE_PROMPT),
        HumanMessage(content=f"<question>\n{question}\n</question>"),
    ]
    return _rewrite(llm, messages, question, meter)
