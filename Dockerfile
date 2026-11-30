# ── AgentMind — Dockerfile (Hugging Face Spaces; also runs on ECS/Docker) ────
#
# Build:   docker build -t agentmind .
# Run:     docker run -p 7860:7860 -e GROQ_API_KEY=... agentmind
#
# The papers are downloaded and the ChromaDB index + embedding model are baked
# into the image at build time, so the container starts fast and never needs
# PDFs committed to git.
# ─────────────────────────────────────────────────────────────────────────────

FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends curl gcc \
    && rm -rf /var/lib/apt/lists/*

# Hugging Face Spaces runs containers as uid 1000 — use the same user everywhere.
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    HF_HOME=/home/user/.cache/huggingface \
    ANONYMIZED_TELEMETRY=False \
    PORT=7860
WORKDIR /home/user/app

# Python dependencies first (layer-cached until requirements.txt changes)
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user --upgrade pip && \
    pip install --no-cache-dir --user -r requirements.txt

# Application source
COPY --chown=user *.py papers.txt ./
COPY --chown=user monitoring/ ./monitoring/
COPY --chown=user scripts/ ./scripts/
COPY --chown=user static/ ./static/

# Download papers, cache the embedding model and build the vector index
RUN python scripts/download_papers.py && \
    python -c "import api; api._load_or_build_vectorstore()"

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=10s --start-period=90s --retries=3 \
    CMD curl -f http://localhost:${PORT}/health || exit 1

CMD ["sh", "-c", "uvicorn api:app --host 0.0.0.0 --port ${PORT} --workers 1"]
