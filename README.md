# AgentMind — Production Agentic RAG with LangGraph

## Live Demo

**Try it:** https://agentmind-h2h5.onrender.com — ask a question and watch the pipeline grade chunks, rewrite or search the web, then answer. API docs at `/docs`.

> Runs on Render's free tier: the instance sleeps after 15 minutes without traffic, and the first request after that takes about a minute while it wakes up.

```bash
curl https://agentmind-h2h5.onrender.com/health

curl -X POST https://agentmind-h2h5.onrender.com/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"What is corrective RAG?","session_id":"demo"}'
```

Deployment: GitHub Actions (`.github/workflows/ci.yml`) runs ruff and the tests on every push and pull request. Render builds the Docker image from `render.yaml` and deploys `main` automatically once those checks pass. The image fits Render's free 512 MB instance: embeddings run on ONNX Runtime instead of PyTorch, the papers are downloaded from arXiv and the ChromaDB index is built at image build time, and the MLOps packages are optional. The project previously ran on AWS ECS Fargate via ECR; that pipeline is kept in `.github/workflows/deploy-aws.yml` as a manual workflow.

AgentMind is a production-grade agentic RAG system that **reasons before retrieving** — it decides what to look up, judges whether the retrieved context is good enough, and loops back to refine its search if it isn't. Built incrementally over several months, it progresses from a minimal 3-node state machine to a fully Dockerized REST API with streaming, LangSmith observability, and two distinct RAG strategies: Corrective RAG (CRAG) and Self-RAG with reflection scoring.

## Architecture

```mermaid
graph TB
    User(["👤 User / Client"])

    subgraph Docker["🐳 Docker Container  (port $PORT)"]
        subgraph API["FastAPI Layer  —  src/rag/api/app.py"]
            EP1["POST /ask"]
            EP2["POST /ask/stream"]
            EP3["GET /history/{session_id}"]
            EP4["DELETE /history/{session_id}"]
            EP5["GET /health"]
            EP6["POST /upload"]
        end

        subgraph CRAG["LangGraph — Corrective RAG"]
            CR1["retrieve\n(ChromaDB similarity search)"]
            CR2["grade_chunks\n(LLM grades each chunk:\nrelevant / irrelevant / ambiguous)"]
            CR3["web_search\n(DuckDuckGo fallback)"]
            CR4["rewrite_query\n(LLM rewrites on all-ambiguous)"]
            CR5["answer\n(Groq generates final answer)"]

            CR1 --> CR2
            CR2 -->|"any irrelevant"| CR3
            CR2 -->|"all ambiguous\n(max 2×)"| CR4
            CR2 -->|"has relevant"| CR5
            CR3 --> CR5
            CR4 --> CR1
        end

        subgraph SELFRAG["LangGraph — Self-RAG"]
            SR1["retrieve"]
            SR2["generate"]
            SR3["reflect_retrieval\n(supported / partial / unsupported)"]
            SR4["re_retrieve\n(rewrite + fetch, max 2×)"]
            SR5["reflect_answer\n(groundedness / relevance\n/ completeness  0–1)"]
            SR6["regenerate\n(targeted fix, max 2×)"]
            SR7["answer"]

            SR1 --> SR2
            SR2 --> SR3
            SR3 -->|"unsupported"| SR4
            SR3 -->|"supported / partial"| SR5
            SR4 --> SR2
            SR5 -->|"any score < 0.7"| SR6
            SR5 -->|"all scores ≥ 0.7"| SR7
            SR6 --> SR5
        end

        SS["💾 Session Store\n(in-memory dict)"]
        EP1 --> CRAG
        EP2 --> CRAG
        EP3 --> SS
        EP4 --> SS
        CRAG --> SS
    end

    subgraph External["External Services"]
        CHROMA["🗄️ ChromaDB\n(persisted volume)"]
        HF["ONNX Runtime\nall-MiniLM-L6-v2"]
        GROQ["⚡ Groq API\ngpt-oss-20b"]
        DDG["🦆 DuckDuckGo\n(web search)"]
        LS["🔭 LangSmith\n(tracing)"]
    end

    User -->|"HTTP request"| API
    API -->|"SSE stream"| User

    CR1 -->|"similarity_search()"| CHROMA
    SR1 -->|"similarity_search()"| CHROMA
    EP6 -->|"add_documents()"| CHROMA
    HF -->|"embed chunks"| CHROMA

    CR2 -->|"LLM.invoke()"| GROQ
    CR5 -->|"LLM.stream()"| GROQ
    SR2 -->|"LLM.invoke()"| GROQ
    SR3 -->|"LLM.invoke()"| GROQ
    SR5 -->|"LLM.invoke()"| GROQ

    CR3 -->|"ddgs.text()"| DDG
    CRAG -.->|"@traceable"| LS
```

## Tech Stack

| Tool | Purpose | File |
|------|---------|------|
| **LangGraph** | State-machine orchestration of the CRAG pipeline | `src/rag/pipeline.py` |
| **Groq** `openai/gpt-oss-20b` | LLM inference (grading, rewriting, answering); set `GROQ_MODEL` to change | `src/rag/generation/llm.py` |
| **ChromaDB** | Persistent local vector store (5 papers, 622 chunks) | built into the image |
| **all-MiniLM-L6-v2** (ONNX, via ChromaDB) | Dense embeddings for similarity search, no PyTorch | `src/rag/indexing/embeddings.py` |
| **FastAPI** | REST API with SSE streaming and session management | `src/rag/api/app.py` |
| **DuckDuckGo** (`ddgs`) | Web search fallback when retrieval is insufficient | CRAG nodes |
| **LangSmith** | Tracing in the prototypes (not yet wired into the live API) | `archive/main6.py`, `archive/tracing.py` |
| **Docker** + **Render** | Container with the index baked in; free-tier hosting | `Dockerfile`, `render.yaml` |

## Project Structure

```
agentmind/
  api.py            # Entry-point shim: `uvicorn api:app` (the app lives in src/rag)
  src/rag/
    config.py       # pydantic-settings: models, top_k, chunking, paths, feature flags (env)
    pipeline.py     # CRAG graph (LangGraph) + the same steps as an SSE event stream
    runtime.py      # Wires settings, index, retriever, LLM and pipeline together
    ingestion/      # PDF loading, cleaning, chunking (deterministic chunk ids), section splitter
    indexing/       # ONNX MiniLM embeddings; Chroma build/load with an index manifest + upserts
    retrieval/      # Retriever interface, dense retriever, query rewriting, web fallback
    generation/     # Prompts, Groq client (text + token usage, 429 backoff), chunk grading
    api/            # FastAPI app, schemas, demo page route, upload guard
    tracking/       # Optional MLflow / SageMaker hooks (no-ops without the extras)
    monitoring/     # Optional Evidently drift check + terminal dashboard
  tests/unit/       # Chunking, indexing (idempotent upserts), grading, LLM retries, routing
  tests/integration/# API endpoints end to end with a fake retriever and mocked LLM
  Dockerfile        # python:3.11-slim; papers, ONNX model and index baked in
  render.yaml       # Render Blueprint: free Docker web service
  docker-compose.yml # One-command local start (same image, 512 MB cap)
  requirements.txt  # Pinned runtime dependencies (no PyTorch, no MLOps)
  requirements-monitoring.txt  # Optional: MLflow, Evidently, SageMaker
  requirements-dev.txt         # ruff, mypy, pytest, pre-commit
  pyproject.toml    # Project metadata + ruff / mypy / pytest config
  Makefile          # install, lint, test, run, docker-build, docker-run, ...
  archive/          # Step-by-step build scripts (main1–main8.py), not used by the app
  papers.txt        # arXiv IDs of the indexed papers (downloaded at build)
  architecture.md   # Mermaid system diagram + sequence diagram
  papers/           # Source PDFs (gitignored; python scripts/download_papers.py)
  .env.example      # Copy to .env and fill in GROQ_API_KEY (.env is gitignored)
```

## Experiments (early prototype)

> These scores come from the Self-RAG prototype (`archive/main5.py`) grading its own answers with the same LLM. They are self-assessments on four hand-picked questions, **not an evaluation** of the live system.

Self-RAG grades every answer on three axes before returning it: **groundedness** (is the answer supported by context?), **relevance** (does it address the question?), and **completeness** (is it thorough?). Scores below 0.7 trigger regeneration (max 2×).

| Question | Retrieval verdict | Re-retrieves | Regenerations | G / R / C | Avg |
|----------|------------------|:---:|:---:|-----------|:---:|
| How does Self-RAG decide when to retrieve? | SUPPORTED | 0 | 1 | 0.90 / 1.00 / 0.80 | **0.90** |
| What is the capital of Germany? | UNSUPPORTED → re-retrieved | 2 | 1 | 0.80 / 1.00 / 0.90 | **0.90** |
| RAG retrieval math formulation | SUPPORTED | 0 | 2 | 0.60 / 0.80 / 0.40 | **0.60** |
| LLM agents multi-step reasoning | PARTIAL | 0 | 0 | 0.80 / 1.00 / 0.80 | **0.87** |

## Installation

### Local

```bash
# 1. Clone
git clone https://github.com/bawilla/agentmind.git
cd agentmind

# 2. Virtual environment
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

# 3. Dependencies
pip install -r requirements.txt
# Optional: MLflow / Evidently / SageMaker tracking
pip install -r requirements-monitoring.txt

# 3b. Papers (downloaded from arXiv into papers/)
python scripts/download_papers.py

# 4. API keys
cp .env.example .env   # then fill in GROQ_API_KEY
```

### Docker (recommended)

```bash
# Build and run the same image Render deploys (http://localhost:10000)
docker build -t agentmind .
docker run -p 10000:10000 --env-file .env agentmind

# Or with Docker Compose
docker compose up --build

# Stop
docker compose down
```

### Environment

Copy `.env.example` to `.env` and set `GROQ_API_KEY`. Everything else is optional.

## Running

```bash
make run            # uvicorn api:app --reload on http://localhost:10000
make test           # pytest
make lint           # ruff check + ruff format --check
make docker-build docker-run   # the Render image, capped at 512 MB
```

On Windows without `make`, run the commands shown in the `Makefile` directly. The step-by-step prototype scripts live in `archive/` (see `archive/README.md`).

## REST API

Base URL: `http://localhost:10000` · Swagger UI: `/docs` · ReDoc: `/redoc`

### Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/ask` | Run full CRAG pipeline, return JSON |
| `POST` | `/ask/stream` | Run CRAG pipeline, stream SSE tokens |
| `GET` | `/history/{session_id}` | Retrieve session exchange history |
| `DELETE` | `/history/{session_id}` | Clear session history |
| `GET` | `/health` | Liveness check |
| `POST` | `/upload` | Upload a PDF and index it into ChromaDB (only when `ENABLE_UPLOAD=true`; off on the demo) |

### POST /ask — Request / Response

```bash
curl -X POST http://localhost:10000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is corrective RAG?", "session_id": "demo"}'
```

```json
{
  "answer":       "Corrective RAG improves retrieval quality by...",
  "sources":      ["corrective_rag.pdf:0", "rag_survey.pdf:3"],
  "tool_used":    "retrieval | web_search | both",
  "chunk_grades": {"relevant": 3, "irrelevant": 1, "ambiguous": 1},
  "session_id":   "demo",
  "latency_ms":   1847.3
}
```

### POST /ask/stream — SSE Events

```bash
curl -X POST http://localhost:10000/ask/stream \
  -H "Content-Type: application/json" \
  -d '{"question": "How does CRAG handle irrelevant chunks?", "session_id": "s1"}'
```

```
data: {"type": "status", "message": "Retrieving chunks..."}
data: {"type": "status", "message": "Chunk 1 graded: RELEVANT"}
data: {"type": "token",  "content": "Based"}
data: {"type": "token",  "content": " on"}
...
data: {"type": "done",   "sources": ["corrective_rag.pdf:0"], "tool_used": "both",
       "chunk_grades": {"relevant": 1, "irrelevant": 4, "ambiguous": 0},
       "latency_ms": 33928.0}
```

| Event type | Fields | Description |
|------------|--------|-------------|
| `status` | `message` | Pipeline progress update |
| `token` | `content` | One answer token from the LLM |
| `done` | `sources`, `tool_used`, `chunk_grades`, `latency_ms` | Final metadata |

### POST /upload

```bash
curl -X POST http://localhost:10000/upload \
  -F "file=@papers/my_paper.pdf"
```

---

## MLOps Pipeline

> **Monitoring is optional.** The live image installs only `requirements.txt`. To turn on MLflow run logging, the Evidently drift report and SageMaker Experiments, install the extras: `pip install -r requirements-monitoring.txt`. Without them each tracker prints one "not installed — tracking disabled" line at startup and does nothing.

### CI/CD — GitHub Actions + Render

```
push / pull request ──► ci.yml: ruff lint ──► pytest (Python 3.11)
                                │ checks pass on main
                                ▼
                 Render: docker build ──► deploy (render.yaml, autoDeployTrigger: checksPass)
```

- **`.github/workflows/ci.yml`** — runs `ruff check` and `ruff format --check`, then installs `requirements.txt` and runs `pytest` on every push and pull request. No secrets needed.
- **`render.yaml`** — Render Blueprint: one free Docker web service in Frankfurt, health check on `/health`, `GROQ_API_KEY` entered in the Render dashboard (never committed). Render deploys `main` only after the CI checks pass.
- **`.github/workflows/deploy-aws.yml`** — the earlier ECR → ECS Fargate pipeline, now manual only (Actions → Run workflow). It needs the `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` and `AWS_REGION` secrets.

---

### MLflow Experiment Tracking

Every `/ask` request is logged as an MLflow run under the `agentmind-rag` experiment.
Runs are saved locally to `./mlruns/`.

**Logged metrics per request**: `latency_ms`, `chunks_retrieved`, `chunks_relevant`,
`chunks_irrelevant`, `chunks_ambiguous`, `sources_count`, `answer_length`,
`tool_used_retrieval`, `tool_used_web`.

**View experiments**:
```bash
python archive/view_experiments.py
# Opens http://localhost:5001
```

**Tracker file**: `src/rag/tracking/mlflow_tracker.py`

---

### Evidently AI Drift Monitoring

All queries are appended to `monitoring/query_log.jsonl`. Every 50 queries,
an Evidently `DataDriftPreset` report is generated automatically.

**Monitored features**: `question_length`, `answer_length`, `latency_ms`

**Generate a manual drift report**:
```bash
PYTHONPATH=src python -m rag.monitoring.drift_monitor
# Saves → monitoring/reports/drift_report_{timestamp}.html
```

**Terminal dashboard** (today's stats, tool breakdown, top topics):
```bash
PYTHONPATH=src python -m rag.monitoring.dashboard
```

**Alert threshold**: drift score > 0.3 prints a console alert.

---

### AWS SageMaker Experiment Tracking

Each `/ask` call is logged as a SageMaker Run under the `agentmind-production` experiment,
visible in AWS SageMaker Studio.

**Logged per request**: `model_name`, `retrieval_top_k`, `latency_ms`,
`chunks_retrieved`, `answer_relevancy`.

**View in Studio**: SageMaker Studio → Experiments → `agentmind-production`

**Or via CLI**:
```bash
aws sagemaker list-experiments --region eu-central-1
```

**Tracker file**: `src/rag/tracking/sagemaker_tracker.py`

---

## Author

**Jamson Ujang** — MSc Particle Physics | Data Scientist  
GitHub: [@bawilla](https://github.com/bawilla)
