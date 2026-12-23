"""Shared test fixtures. No network, no model downloads, no LLM calls."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from langchain_core.embeddings import Embeddings  # noqa: E402


class HashEmbeddings(Embeddings):
    """Deterministic bag-of-words embeddings: similar text -> similar vectors."""

    dim = 64

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        for tok in text.lower().split():
            v[int(hashlib.md5(tok.encode()).hexdigest(), 16) % self.dim] += 1.0
        norm = sum(x * x for x in v) ** 0.5 or 1.0
        return [x / norm for x in v]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


@pytest.fixture
def hash_embeddings() -> HashEmbeddings:
    return HashEmbeddings()


class FakeChat:
    """Stands in for ChatGroq: replies are taken in order from ``replies``.

    A reply that is an exception instance is raised instead of returned.
    """

    def __init__(self, replies: list[Any], usage: tuple[int, int] = (10, 5)) -> None:
        self.replies = list(replies)
        self.usage = usage
        self.calls: list[list[Any]] = []

    def _msg(self, text: str) -> MagicMock:
        m = MagicMock()
        m.content = text
        m.usage_metadata = {"input_tokens": self.usage[0], "output_tokens": self.usage[1]}
        return m

    def _next(self) -> str:
        reply = self.replies.pop(0)
        if isinstance(reply, BaseException):
            raise reply
        return str(reply)

    def invoke(self, messages: list[Any]) -> MagicMock:
        self.calls.append(messages)
        return self._msg(self._next())

    def stream(self, messages: list[Any]) -> Any:
        self.calls.append(messages)
        text = self._next()
        words = text.split(" ")
        for i, w in enumerate(words):
            yield self._msg(w + (" " if i < len(words) - 1 else ""))


@pytest.fixture
def fake_chat_factory() -> type[FakeChat]:
    return FakeChat
