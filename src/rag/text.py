"""Small text helpers shared by the API and the pipeline."""

from __future__ import annotations


def normalize_question(text: str) -> str:
    """Strip the ends and collapse every run of whitespace to one space."""
    return " ".join(text.split())


def same_query(a: str, b: str) -> bool:
    """True when two queries differ only in case or whitespace."""
    return normalize_question(a).lower() == normalize_question(b).lower()
