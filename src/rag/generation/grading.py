"""Chunk relevance grading — one LLM call for all chunks, per-chunk fallback."""

from __future__ import annotations

import json
import re

from langchain_core.messages import HumanMessage, SystemMessage

from rag.generation.llm import LLMClient, UsageMeter
from rag.generation.prompts import BATCH_GRADE_PROMPT, GRADE_PROMPT

GRADE_LABELS = ("relevant", "irrelevant", "ambiguous")
CHUNK_CHARS = 600  # characters of each chunk shown to the grader


def parse_grades(raw: str, n: int) -> list[str] | None:
    """Turn the grader's reply into n labels, or None if it can't be trusted."""
    try:
        start, end = raw.index("["), raw.rindex("]") + 1
        labels = [str(x).strip().lower() for x in json.loads(raw[start:end])]
        if len(labels) == n and all(lbl in GRADE_LABELS for lbl in labels):
            return labels
    except (ValueError, json.JSONDecodeError):
        pass
    # Fallback: the model answered in prose — accept it only if the count matches
    found = re.findall(r"\b(irrelevant|relevant|ambiguous)\b", raw.lower())
    return found if len(found) == n else None


def grade_one(llm: LLMClient, question: str, chunk: str, meter: UsageMeter | None = None) -> str:
    result = llm.invoke(
        [
            SystemMessage(content=GRADE_PROMPT),
            HumanMessage(content=f"Question: {question}\n\nChunk:\n{chunk[:CHUNK_CHARS]}"),
        ],
        meter,
    )
    raw = result.text.lower()
    if "irrelevant" in raw:
        return "irrelevant"
    if "ambiguous" in raw:
        return "ambiguous"
    return "relevant"


def grade_batch(
    llm: LLMClient, question: str, chunks: list[str], meter: UsageMeter | None = None
) -> list[str]:
    """Grade all chunks in a single LLM call; fall back to one call per chunk."""
    if not chunks:
        return []
    numbered = "\n\n".join(f"[Chunk {i}]\n{c[:CHUNK_CHARS]}" for i, c in enumerate(chunks, 1))
    result = llm.invoke(
        [
            SystemMessage(content=BATCH_GRADE_PROMPT),
            HumanMessage(content=f"Question: {question}\n\nN = {len(chunks)}\n\n{numbered}"),
        ],
        meter,
    )
    grades = parse_grades(result.text, len(chunks))
    if grades is None:
        print("  [Grader] Batch reply unparseable — grading chunks one by one")
        grades = [grade_one(llm, question, c, meter) for c in chunks]
    return grades
