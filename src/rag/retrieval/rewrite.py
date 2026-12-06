"""LLM query rewriting: after ambiguous grades, and to rescue a question the refusal gate
would turn away."""

from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage

from rag.generation.llm import LLMClient, UsageMeter
from rag.generation.prompts import RESCUE_PROMPT, REWRITE_PROMPT


def rewrite_query(
    llm: LLMClient, original: str, current: str, meter: UsageMeter | None = None
) -> str:
    result = llm.invoke(
        [
            SystemMessage(content=REWRITE_PROMPT),
            HumanMessage(content=f"Original: {original}\nCurrent: {current}"),
        ],
        meter,
    )
    return result.text.strip().strip('"').strip("'")


def rescue_query(llm: LLMClient, question: str, meter: UsageMeter | None = None) -> str:
    """Rewrite a low-scoring question into the papers' vocabulary for one more retrieval."""
    result = llm.invoke(
        [
            SystemMessage(content=RESCUE_PROMPT),
            HumanMessage(content=f"<question>\n{question}\n</question>"),
        ],
        meter,
    )
    return result.text.strip().strip('"').strip("'") or question
