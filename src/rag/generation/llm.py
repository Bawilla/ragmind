"""Groq chat client: text + token usage, 429 backoff and optional throttling.

Groq's free tier caps each model's requests per day, and the cap is per model, not per
key. With ``fallbacks`` set, a call that hits the primary model's daily cap is retried on
the next model, and the exhausted model is skipped for ``daily_limit_retry_s`` (Groq
refills one request every ~14.4 minutes). Without fallbacks the error propagates, which
is what the evals need: a quota error must never be scored as an answer.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from langchain_core.messages import BaseMessage

if TYPE_CHECKING:
    from rag.config import Settings


@dataclass
class LLMResult:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    model: str = ""
    finish_reason: str = ""


@dataclass
class UsageMeter:
    """Accumulates token usage across the LLM calls of one request."""

    input_tokens: int = 0
    output_tokens: int = 0
    calls: int = 0
    by_model: dict[str, tuple[int, int]] = field(default_factory=dict)

    def add(self, model: str, input_tokens: int, output_tokens: int) -> None:
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        self.calls += 1
        i, o = self.by_model.get(model, (0, 0))
        self.by_model[model] = (i + input_tokens, o + output_tokens)


class LLMCallError(RuntimeError):
    """An LLM call failed for good (retries exhausted or not retryable).

    The original exception is kept as ``__cause__``. The API turns this into a normal
    response carrying an error message instead of a 500.
    """


class DailyLimitError(LLMCallError):
    """Groq's per-day quota is exhausted; retrying today won't help."""


def _is_daily_limit(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return "per day" in msg or "(tpd)" in msg or "(rpd)" in msg


def _is_rate_limit(exc: BaseException) -> bool:
    try:
        import groq

        if isinstance(exc, groq.RateLimitError):
            return True
    except ImportError:  # pragma: no cover
        pass
    return getattr(exc, "status_code", None) == 429


def _is_transient(exc: BaseException) -> bool:
    """Network drops, timeouts and 5xx: worth retrying."""
    try:
        import groq

        if isinstance(
            exc, (groq.APIConnectionError, groq.APITimeoutError, groq.InternalServerError)
        ):
            return True
    except ImportError:  # pragma: no cover
        pass
    status = getattr(exc, "status_code", None)
    return isinstance(status, int) and status >= 500


def _finish_reason(msg: Any) -> str:
    md = getattr(msg, "response_metadata", None)
    return str(md.get("finish_reason", "") or "") if isinstance(md, dict) else ""


def _usage(msg: Any) -> tuple[int, int]:
    um = getattr(msg, "usage_metadata", None) or {}
    return int(um.get("input_tokens", 0) or 0), int(um.get("output_tokens", 0) or 0)


class LLMClient:
    """Thin wrapper over a LangChain chat model (ChatGroq in production).

    ``chat`` can be any object with ``invoke`` / ``stream`` (tests pass a mock).
    """

    def __init__(
        self,
        chat: Any,
        model: str,
        max_retries: int = 4,
        min_interval_s: float = 0.0,
        backoff_base_s: float = 5.0,
        tpm_limit: int = 0,
        fallbacks: Sequence[LLMClient] = (),
        daily_limit_retry_s: float = 900.0,
    ) -> None:
        self.chat = chat
        self.model = model
        self.max_retries = max(1, max_retries)
        self.min_interval_s = min_interval_s
        self.backoff_base_s = backoff_base_s
        self.tpm_limit = tpm_limit  # tokens per minute budget (0 = off)
        self._lock = threading.Lock()
        self._last_call = 0.0
        self._window: list[tuple[float, int]] = []  # (time, tokens) of recent calls
        self.fallbacks = list(fallbacks)
        self.daily_limit_retry_s = daily_limit_retry_s
        self._exhausted_until = 0.0  # monotonic time until which the daily cap is assumed hit

    @classmethod
    def from_settings(cls, settings: Settings, model: str | None = None) -> LLMClient:
        """Client for ``model`` (default: ``settings.groq_model``).

        Only the default model gets ``settings.groq_fallback_models``; a client built for
        an explicit model (the eval judge) never falls back.
        """
        from langchain_groq import ChatGroq

        name = model or settings.groq_model
        fallbacks = (
            []
            if model is not None
            else [
                cls.from_settings(settings, model=m.strip())
                for m in settings.groq_fallback_models.split(",")
                if m.strip() and m.strip() != name
            ]
        )
        # gpt-oss models are reasoning models: hide the reasoning so .stream()
        # yields answer tokens (langchain-groq otherwise streams only
        # reasoning_content), and keep effort low for grading/rewriting.
        kwargs: dict[str, Any] = (
            {"reasoning_format": "hidden", "reasoning_effort": settings.reasoning_effort}
            if "gpt-oss" in name
            else {}
        )
        chat = ChatGroq(model=name, temperature=settings.llm_temperature, max_retries=0, **kwargs)
        return cls(
            chat,
            name,
            settings.llm_max_retries,
            settings.llm_min_interval_s,
            tpm_limit=settings.llm_tpm_limit,
            fallbacks=fallbacks,
        )

    def _throttle(self) -> None:
        with self._lock:
            if self.min_interval_s > 0:
                wait = self._last_call + self.min_interval_s - time.monotonic()
                if wait > 0:
                    time.sleep(wait)
            if self.tpm_limit > 0:
                # Keep the last minute's tokens (plus a typical call) under budget.
                while True:
                    now = time.monotonic()
                    self._window = [(t, n) for t, n in self._window if now - t < 60]
                    used = sum(n for _, n in self._window)
                    typical = max((n for _, n in self._window), default=0)
                    if not self._window or used + typical <= self.tpm_limit:
                        break
                    time.sleep(max(0.5, 60 - (now - self._window[0][0])))
            self._last_call = time.monotonic()

    def _record(self, tokens: int) -> None:
        if self.tpm_limit > 0:
            with self._lock:
                self._window.append((time.monotonic(), tokens))

    # ── daily-cap fallback ───────────────────────────────────────────────────
    def _available(self) -> list[LLMClient]:
        now = time.monotonic()
        return [c for c in (self, *self.fallbacks) if c._exhausted_until <= now]

    def _mark_exhausted(self, client: LLMClient) -> None:
        client._exhausted_until = time.monotonic() + self.daily_limit_retry_s
        print(f"  [LLM] {client.model}: daily request limit reached — trying the next model")

    def _all_exhausted(self) -> DailyLimitError:
        names = ", ".join(c.model for c in (self, *self.fallbacks))
        return DailyLimitError(f"Daily request limit reached for {names}")

    def invoke(self, messages: Sequence[BaseMessage], meter: UsageMeter | None = None) -> LLMResult:
        """One completion. ``LLMResult.model`` names the model that actually answered."""
        if not self.fallbacks:
            return self._invoke_one(messages, meter)
        for client in self._available():
            try:
                return client._invoke_one(messages, meter)
            except DailyLimitError:
                self._mark_exhausted(client)
        raise self._all_exhausted()

    def stream(
        self, messages: Sequence[BaseMessage], meter: UsageMeter | None = None
    ) -> Iterator[str]:
        """Yield answer tokens. On a 429, fall back to ``invoke`` (with backoff)."""
        if not self.fallbacks:
            yield from self._stream_one(messages, meter)
            return
        for client in self._available():
            try:
                # The daily-cap 429 arrives before the first token, so nothing is repeated.
                yield from client._stream_one(messages, meter)
                return
            except DailyLimitError:
                self._mark_exhausted(client)
        raise self._all_exhausted()

    # ── one model ────────────────────────────────────────────────────────────
    def _invoke_one(
        self, messages: Sequence[BaseMessage], meter: UsageMeter | None = None
    ) -> LLMResult:
        for attempt in range(self.max_retries):
            self._throttle()
            try:
                msg = self.chat.invoke(list(messages))
                break
            except Exception as exc:
                if _is_rate_limit(exc) and _is_daily_limit(exc):
                    raise DailyLimitError(str(exc)) from exc
                retryable = _is_rate_limit(exc) or _is_transient(exc)
                if not retryable or attempt == self.max_retries - 1:
                    raise LLMCallError(f"{type(exc).__name__}: {exc}") from exc
                wait = self.backoff_base_s * (2**attempt)
                kind = "rate limit" if _is_rate_limit(exc) else "transient error"
                print(f"  [LLM] Groq {kind} — waiting {wait:.0f}s …")
                time.sleep(wait)
        text = str(msg.content).strip()
        tin, tout = _usage(msg)
        self._record(tin + tout)
        if meter is not None:
            meter.add(self.model, tin, tout)
        finish = _finish_reason(msg)
        if not text and finish == "length":
            # Reasoning models can spend the whole output budget before writing any text.
            print(f"  [LLM] Empty reply: output token limit reached ({tout} tokens)")
        return LLMResult(text, tin, tout, self.model, finish)

    def _stream_one(
        self, messages: Sequence[BaseMessage], meter: UsageMeter | None = None
    ) -> Iterator[str]:
        self._throttle()
        tin = tout = 0
        try:
            for chunk in self.chat.stream(list(messages)):
                ci, co = _usage(chunk)
                tin, tout = max(tin, ci), max(tout, co)
                if chunk.content:
                    yield str(chunk.content)
        except Exception as exc:
            if not (_is_rate_limit(exc) or _is_transient(exc)):
                raise LLMCallError(f"{type(exc).__name__}: {exc}") from exc
            if _is_daily_limit(exc):
                raise DailyLimitError(str(exc)) from exc
            result = self._invoke_one(messages, meter)
            for word in result.text.split(" "):
                yield word + " "
            return
        self._record(tin + tout)
        if meter is not None:
            meter.add(self.model, tin, tout)
