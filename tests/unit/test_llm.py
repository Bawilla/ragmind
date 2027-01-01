from unittest.mock import MagicMock

import pytest

from rag.generation.llm import LLMCallError, LLMClient, UsageMeter


class RateLimitedError(Exception):
    status_code = 429


def test_invoke_retries_on_429(monkeypatch):
    monkeypatch.setattr("rag.generation.llm.time.sleep", lambda s: None)
    ok = MagicMock(content=" hi ", usage_metadata={"input_tokens": 3, "output_tokens": 1})
    chat = MagicMock()
    chat.invoke.side_effect = [RateLimitedError(), RateLimitedError(), ok]
    meter = UsageMeter()
    res = LLMClient(chat, "m", max_retries=4).invoke([], meter)
    assert res.text == "hi" and (res.input_tokens, res.output_tokens) == (3, 1)
    assert chat.invoke.call_count == 3 and meter.by_model == {"m": (3, 1)}


def test_invoke_gives_up_after_max_retries(monkeypatch):
    monkeypatch.setattr("rag.generation.llm.time.sleep", lambda s: None)
    chat = MagicMock()
    chat.invoke.side_effect = RateLimitedError()
    with pytest.raises(LLMCallError) as info:
        LLMClient(chat, "m", max_retries=2).invoke([])
    assert isinstance(info.value.__cause__, RateLimitedError)
    assert chat.invoke.call_count == 2


def test_non_rate_limit_errors_are_not_retried():
    chat = MagicMock()
    chat.invoke.side_effect = ValueError("bad request")
    with pytest.raises(LLMCallError) as info:
        LLMClient(chat, "m").invoke([])
    assert isinstance(info.value.__cause__, ValueError)
    assert chat.invoke.call_count == 1


class DailyLimitedError(Exception):
    status_code = 429

    def __str__(self) -> str:
        return "Rate limit reached for model on tokens per day (TPD): Limit 200000"


def test_daily_limit_is_not_retried():
    from rag.generation.llm import DailyLimitError

    chat = MagicMock()
    chat.invoke.side_effect = DailyLimitedError()
    with pytest.raises(DailyLimitError):
        LLMClient(chat, "m", max_retries=4).invoke([])
    assert chat.invoke.call_count == 1


def test_tpm_budget_waits_when_window_is_full(monkeypatch):
    slept: list[float] = []
    monkeypatch.setattr("rag.generation.llm.time.sleep", lambda s: slept.append(s))
    ok = MagicMock(content="x", usage_metadata={"input_tokens": 600, "output_tokens": 0})
    chat = MagicMock()
    chat.invoke.return_value = ok
    client = LLMClient(chat, "m", tpm_limit=1000)
    client.invoke([])  # 600 tokens in the window
    client._window = [(client._window[0][0] - 59.9, 600)]  # about to expire
    client.invoke([])
    assert slept and slept[0] >= 0.5


class ServerError(Exception):
    status_code = 503


def test_transient_errors_are_retried(monkeypatch):
    monkeypatch.setattr("rag.generation.llm.time.sleep", lambda s: None)
    ok = MagicMock(content="ok", usage_metadata={})
    chat = MagicMock()
    chat.invoke.side_effect = [ServerError(), ok]
    assert LLMClient(chat, "m").invoke([]).text == "ok"
    assert chat.invoke.call_count == 2
