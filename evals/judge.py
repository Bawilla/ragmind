"""Ragas judge: faithfulness + answer relevancy, cached and rate-limited.

Judge LLM: a larger Groq model (default openai/gpt-oss-120b) behind the same
LLMClient the app uses, so it gets the tokens-per-minute budget, 429 backoff
and daily-quota detection. Ragas embeddings: our ONNX MiniLM adapter.

Each (judge model, metric, question, answer, contexts) score is cached on disk,
so re-runs never re-spend judge calls. Samples are scored one at a time to
stay under Groq's free-tier token budget.
"""

from __future__ import annotations

import asyncio
import math
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from evals.cache import DiskCache, cache_key
from rag.config import Settings
from rag.generation.llm import DailyLimitError, LLMClient

ANSWER_RELEVANCY_STRICTNESS = 1  # questions generated per answer (Ragas default 3)


class ThrottledChat(BaseChatModel):
    """LangChain chat model that routes every call through an LLMClient."""

    client: Any

    @property
    def _llm_type(self) -> str:
        return "throttled-groq"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        result = self.client.invoke(messages)
        msg = AIMessage(
            content=result.text,
            usage_metadata={
                "input_tokens": result.input_tokens,
                "output_tokens": result.output_tokens,
                "total_tokens": result.input_tokens + result.output_tokens,
            },
        )
        return ChatResult(generations=[ChatGeneration(message=msg)])


def make_metrics(judge_model: str) -> dict[str, Any]:
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import Faithfulness, ResponseRelevancy

    from rag.indexing.embeddings import OnnxMiniLMEmbeddings

    settings = Settings(_env_file=None, llm_tpm_limit=7000, llm_max_retries=8)
    client = LLMClient.from_settings(settings, model=judge_model)
    llm = LangchainLLMWrapper(ThrottledChat(client=client))
    emb = LangchainEmbeddingsWrapper(OnnxMiniLMEmbeddings())
    return {
        "faithfulness": Faithfulness(llm=llm),
        "answer_relevancy": ResponseRelevancy(
            llm=llm, embeddings=emb, strictness=ANSWER_RELEVANCY_STRICTNESS
        ),
    }


async def _score(metric: Any, question: str, answer: str, contexts: list[str]) -> float:
    from ragas.dataset_schema import SingleTurnSample

    sample = SingleTurnSample(user_input=question, response=answer, retrieved_contexts=contexts)
    return float(await metric.single_turn_ascore(sample))


def judge_rows(
    items: list[dict[str, Any]], rows: dict[str, dict[str, Any]], judge_model: str
) -> tuple[int, bool]:
    """Add faithfulness / answer_relevancy to answerable rows. Returns (n_scored, quota_out)."""
    cache = DiskCache("judge")
    metrics: dict[str, Any] | None = None
    scored = 0
    todo = [
        it
        for it in items
        if it["answerable"]
        and it["type"] not in {"adversarial", "paraphrase"}
        and "answer" in rows.get(it["id"], {})
    ]
    for n, it in enumerate(todo, 1):
        row = rows[it["id"]]
        if row.get("refused"):
            continue  # nothing to grade; refusals are scored separately
        for name in ("faithfulness", "answer_relevancy"):
            key = cache_key(
                judge_model,
                name,
                ANSWER_RELEVANCY_STRICTNESS,
                it["question"],
                row["answer"],
                row["contexts"],
            )
            hit = cache.get(key)
            if hit is None and name == "faithfulness" and not row["contexts"]:
                hit = {"value": 0.0}  # answered from general knowledge: nothing grounds it
            if hit is None:
                if metrics is None:
                    metrics = make_metrics(judge_model)
                print(f"[judge {n}/{len(todo)}] {it['id']} {name} …", flush=True)
                try:
                    value = asyncio.run(
                        _score(metrics[name], it["question"], row["answer"], row["contexts"])
                    )
                except DailyLimitError as exc:
                    print(f"  judge daily quota exhausted — stopping ({exc})")
                    return scored, True
                except Exception as exc:  # judge parse failures etc.: record, don't crash
                    print(f"  judge error on {it['id']} {name}: {exc!r}")
                    value = float("nan")
                hit = {"value": value}
                if not math.isnan(value):
                    cache.set(key, hit)
            row[name] = None if math.isnan(hit["value"]) else hit["value"]
        scored += 1
    return scored, False
