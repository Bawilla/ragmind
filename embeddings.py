"""
AgentMind — embeddings.py

all-MiniLM-L6-v2 sentence embeddings without PyTorch.

ChromaDB ships an ONNX export of all-MiniLM-L6-v2 that runs on onnxruntime
(already a chromadb dependency). It produces the same 384-dim, L2-normalised
vectors as sentence-transformers, at a fraction of the memory, which is what
lets the API fit in a 512 MB container.

The ONNX model (~80 MB) is downloaded on first use to ~/.cache/chroma/; the
Dockerfile triggers that at build time.
"""

from typing import List

from langchain_core.embeddings import Embeddings


class OnnxMiniLMEmbeddings(Embeddings):
    """LangChain Embeddings adapter around chromadb's ONNXMiniLM_L6_V2."""

    def __init__(self) -> None:
        from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

        # CPU only: skips probing for CUDA/DirectML providers at startup.
        self._fn = ONNXMiniLM_L6_V2(preferred_providers=["CPUExecutionProvider"])

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        return [[float(x) for x in vec] for vec in self._fn(list(texts))]

    def embed_query(self, text: str) -> List[float]:
        return self.embed_documents([text])[0]
