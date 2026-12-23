# ── RagMIND — Dockerfile (Render free web service; runs anywhere Docker does) ─
#
# Build:   docker build -t ragmind .
# Run:     docker run -p 10000:10000 --env-file .env ragmind
#
# Sized for a 512 MB instance: no PyTorch (embeddings run on onnxruntime via
# ChromaDB's ONNX all-MiniLM-L6-v2) and no MLOps packages (see
# requirements-monitoring.txt). The papers are downloaded, the ONNX model is
# fetched and the ChromaDB index is built at build time, so startup is fast and
# no PDFs need to be committed to git.
# ─────────────────────────────────────────────────────────────────────────────

FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

# Run as a non-root user
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    ANONYMIZED_TELEMETRY=False \
    PYTHONPATH=/home/user/app/src \
    GROQ_FALLBACK_MODELS=qwen/qwen3.8-27b \
    PORT=10000
WORKDIR /home/user/app

# Python dependencies first (layer-cached until requirements.txt changes)
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user --upgrade pip && \
    pip install --no-cache-dir --user -r requirements.txt

# Application source
COPY --chown=user api.py papers.txt ./
COPY --chown=user src/ ./src/
COPY --chown=user scripts/ ./scripts/
COPY --chown=user static/ ./static/

# Download papers, fetch the ONNX embedding model (~/.cache/chroma) and build
# the vector index (+ chunks.jsonl and index_manifest.json) into the image
# (model downloads are retried: a slow mirror shouldn't fail the whole build)
RUN python scripts/download_papers.py && \
    (python -m rag.indexing.index || (sleep 20 && python -m rag.indexing.index) \
        || (sleep 60 && python -m rag.indexing.index)) && \
    (python -m rag.retrieval.rerank || (sleep 20 && python -m rag.retrieval.rerank)) && \
    rm -f /home/user/.cache/chroma/onnx_models/all-MiniLM-L6-v2/onnx.tar.gz

# Render sets PORT at runtime (default 10000)
EXPOSE 10000

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:${PORT}/health || exit 1

CMD ["sh", "-c", "exec uvicorn api:app --host 0.0.0.0 --port ${PORT} --workers 1"]
