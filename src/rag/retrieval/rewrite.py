"""LLM query rewriting (used when every retrieved chunk is ambiguous)."""

from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage

from rag.generation.llm import LLMClient, UsageMeter
from rag.generation.prompts import REWRITE_PROMPT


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
