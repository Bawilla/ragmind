"""
Tests for the slim (Render, 512 MB) runtime:
  - embeddings.OnnxMiniLMEmbeddings — LangChain adapter around chromadb's ONNX MiniLM
  - mlflow_tracker / sagemaker_tracker — silent no-ops when the optional MLOps
    packages (requirements-monitoring.txt) are not installed
"""

import builtins
import importlib
import sys
from unittest.mock import patch

import numpy as np
import pytest


# ---------------------------------------------------------------------------
# Embeddings adapter
# ---------------------------------------------------------------------------
class _FakeOnnx:
    """Stands in for ONNXMiniLM_L6_V2 so the test never downloads the model."""

    def __init__(self, preferred_providers=None):
        self.preferred_providers = preferred_providers
        self.calls = []

    def __call__(self, texts):
        self.calls.append(list(texts))
        return [np.full(384, float(len(t)), dtype=np.float32) for t in texts]


@pytest.fixture
def onnx_embeddings():
    with patch("chromadb.utils.embedding_functions.ONNXMiniLM_L6_V2", _FakeOnnx):
        from embeddings import OnnxMiniLMEmbeddings

        yield OnnxMiniLMEmbeddings()


def test_embeddings_is_langchain_embeddings(onnx_embeddings):
    from langchain_core.embeddings import Embeddings

    assert isinstance(onnx_embeddings, Embeddings)
    assert onnx_embeddings._fn.preferred_providers == ["CPUExecutionProvider"]


def test_embed_documents_returns_plain_float_lists(onnx_embeddings):
    vecs = onnx_embeddings.embed_documents(["ab", "abcd"])
    assert len(vecs) == 2 and all(len(v) == 384 for v in vecs)
    assert all(type(x) is float for v in vecs for x in v)  # JSON/Chroma friendly
    assert vecs[0][0] == 2.0 and vecs[1][0] == 4.0  # order preserved


def test_embed_query_and_empty_input(onnx_embeddings):
    assert onnx_embeddings.embed_query("abc") == [3.0] * 384
    assert onnx_embeddings.embed_documents([]) == []
    assert onnx_embeddings._fn.calls == [["abc"]]  # no call for []


def test_api_uses_onnx_embeddings_not_torch():
    import api

    assert api.OnnxMiniLMEmbeddings.__module__ == "embeddings"
    assert not hasattr(api, "HuggingFaceEmbeddings")


# ---------------------------------------------------------------------------
# Optional MLOps — trackers must be no-ops without their packages
# ---------------------------------------------------------------------------
def _block_imports(*names):
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name.split(".")[0] in names:
            raise ImportError(f"No module named {name!r} (blocked by test)")
        return real_import(name, *args, **kwargs)

    return patch("builtins.__import__", fake_import)


def test_mlflow_tracker_is_noop_without_mlflow(capsys):
    import mlflow_tracker

    mlflow_tracker = importlib.reload(mlflow_tracker)
    with _block_imports("mlflow"), patch.dict(sys.modules, {"mlflow": None}):
        mlflow_tracker.init()
        mlflow_tracker.log_ask_run(
            question="q",
            session_id="s",
            answer="a",
            sources=[],
            tool_used="retrieval",
            chunk_grades={"relevant": 1},
            latency_ms=1.0,
        )
    assert mlflow_tracker._initialised is False
    assert "tracking disabled" in capsys.readouterr().out


def test_sagemaker_tracker_is_noop_without_sdk():
    import sagemaker_tracker

    sagemaker_tracker = importlib.reload(sagemaker_tracker)
    with _block_imports("boto3", "sagemaker", "smexperiments"):
        sagemaker_tracker.init()
    assert sagemaker_tracker._sm_available is False
