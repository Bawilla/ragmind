"""Cross-encoder reranking on ONNX Runtime (no PyTorch).

Model: Xenova/ms-marco-MiniLM-L-6-v2, the ONNX export of
cross-encoder/ms-marco-MiniLM-L-6-v2. We load the int8-quantised graph
(~23 MB) with the tokenizers library, both already runtime dependencies, so the
reranker adds no packages and little memory. The Dockerfile downloads the model
at build time.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from rag.retrieval.base import RetrievedChunk, Retriever

ONNX_FILE = "onnx/model_quantized.onnx"
MAX_TOKENS = 256  # query + passage; chunks are ~800 chars (~200 tokens)
# Pairs per ONNX run. Scoring all candidates in one padded batch made onnxruntime
# allocate ~270 MiB on the first query, which pushed the API past 512 MB on Render
# free. One pair per run also makes scores reproducible: the int8 graph quantises
# activations with one scale per batch, so a passage's score depended on which other
# candidates shared its batch (up to ~0.5 logits).
SCORE_BATCH = 1


def download_model(repo_id: str, cache_dir: Path | None = None) -> Path:
    """Fetch tokenizer + ONNX graph from the Hugging Face Hub; returns the local dir."""
    from huggingface_hub import snapshot_download

    path = snapshot_download(
        repo_id,
        allow_patterns=["tokenizer.json", "config.json", ONNX_FILE],
        cache_dir=str(cache_dir) if cache_dir else None,
    )
    return Path(path)


def load_model_dir(repo_id: str) -> Path:
    """Local model dir: the copy baked into the image if present, else download it."""
    try:
        from huggingface_hub import snapshot_download

        return Path(
            snapshot_download(
                repo_id,
                allow_patterns=["tokenizer.json", "config.json", ONNX_FILE],
                local_files_only=True,
            )
        )
    except Exception:
        return download_model(repo_id)


class CrossEncoder:
    def __init__(
        self, model_dir: Path, max_tokens: int = MAX_TOKENS, batch_size: int = SCORE_BATCH
    ) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=max_tokens, strategy="only_second")
        self.tokenizer.enable_padding()
        self.batch_size = max(1, batch_size)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1  # Render free has a fraction of one CPU
        opts.inter_op_num_threads = 1
        # The arena keeps its high-water mark for the life of the process, and
        # memory patterns pre-plan buffers per input shape; neither pays off for
        # small, variable-length batches under a 512 MB cap.
        opts.enable_cpu_mem_arena = False
        opts.enable_mem_pattern = False
        self.session = ort.InferenceSession(
            str(model_dir / ONNX_FILE), opts, providers=["CPUExecutionProvider"]
        )
        self.input_names = {i.name for i in self.session.get_inputs()}

    def score(self, query: str, passages: list[str]) -> list[float]:
        """Relevance logits (higher = more relevant), one per passage.

        Pairs are scored ``batch_size`` at a time. Each pair is padded only to the
        longest pair in its own batch, and padding is masked out, so the logits
        match scoring everything at once.
        """
        scores: list[float] = []
        for start in range(0, len(passages), self.batch_size):
            scores.extend(self._score_batch(query, passages[start : start + self.batch_size]))
        return scores

    def _score_batch(self, query: str, passages: list[str]) -> list[float]:
        import numpy as np

        enc = self.tokenizer.encode_batch([(query, p) for p in passages])
        feeds: dict[str, Any] = {
            "input_ids": np.array([e.ids for e in enc], dtype=np.int64),
            "attention_mask": np.array([e.attention_mask for e in enc], dtype=np.int64),
        }
        if "token_type_ids" in self.input_names:
            feeds["token_type_ids"] = np.array([e.type_ids for e in enc], dtype=np.int64)
        logits = self.session.run(None, feeds)[0]
        return [float(x) for x in np.asarray(logits).reshape(len(passages), -1)[:, 0]]


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


class RerankingRetriever:
    """Take ``candidate_k`` candidates from ``base`` and keep the top k by cross-encoder."""

    name = "rerank"

    def __init__(self, base: Retriever, encoder: CrossEncoder, candidate_k: int = 20) -> None:
        self.base = base
        self.encoder = encoder
        self.candidate_k = candidate_k

    def retrieve(self, query: str, k: int) -> list[RetrievedChunk]:
        candidates = self.base.retrieve(query, max(k, self.candidate_k))
        logits = self.encoder.score(query, [c.text for c in candidates])
        ranked = sorted(zip(candidates, logits, strict=True), key=lambda t: -t[1])[:k]
        # score = sigmoid(logit), a 0..1 relevance estimate used by the refusal gate
        return [c.with_score(sigmoid(s), self.name) for c, s in ranked]


def main() -> None:
    """CLI: ``python -m rag.retrieval.rerank`` downloads the model (Docker build step)."""
    from rag.config import get_settings

    path = download_model(get_settings().reranker_model)
    enc = CrossEncoder(path)
    print(f"[Reranker] {path} ok, sample score {enc.score('what is rag', ['rag is retrieval'])}")


if __name__ == "__main__":
    main()
