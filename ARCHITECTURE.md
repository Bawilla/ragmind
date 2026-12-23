# Architecture

RagMIND answers questions about five RAG research papers with a corrective-RAG
(CRAG) pipeline: hybrid retrieval, a cross-encoder reranker, a refusal gate, LLM
chunk grading with query rewriting and a web fallback, and answers with inline
citations. It runs in one 512 MB container on an AWS EC2 t3.micro behind Caddy, with
Render's free tier as a fallback running the same image.

## Request flow

```mermaid
flowchart TD
    Q([question]) --> C{answer cache<br/>hit?}
    C -- yes --> OUT
    C -- no --> R

    subgraph R[retrieval — src/rag/retrieval]
        D[dense: Chroma + ONNX MiniLM<br/>top 20] --> F[RRF fusion k=60]
        B[BM25 over chunks.jsonl<br/>top 20] --> F
        F --> X[ONNX cross-encoder<br/>ms-marco-MiniLM-L-6-v2 int8<br/>keep top 5]
    end

    R --> G{best score<br/>≥ 0.70?}
    G -- no, first try --> SC{about RAG<br/>research?}
    SC -- no --> OT[off-topic reply:<br/>try the examples]
    SC -- yes / no reply --> RS[rescue: rewrite once<br/>in the papers' wording]
    RS -- new query --> R
    RS -- failed, empty or same --> REF
    G -- no, after rescue --> REF[refuse: not covered<br/>by the indexed papers]
    G -- yes --> GR[grade 5 chunks<br/>one batched LLM call]
    GR -- all ambiguous<br/>and < 2 rewrites --> RW[rewrite query] --> R
    GR -- some irrelevant --> W[DuckDuckGo web search]
    GR -- otherwise --> A
    W --> A[answer: numbered sources,<br/>inline citations]
    A --> OUT([answer + citations<br/>+ JSON log line])
    REF --> OUT
    OT --> OUT
```

Every LLM call goes to Groq (`openai/gpt-oss-20b`, reasoning hidden, effort
low) through `rag.generation.llm.LLMClient`, which records token usage, retries
429s and transient errors with backoff, and can pace itself to a tokens-per-minute
budget.

## Package layout

```
src/rag/
  config.py          Settings (pydantic-settings, all from env)
  runtime.py         builds index → retriever → LLM → pipeline
  pipeline.py        CRAG LangGraph graph + the same steps as an SSE event stream
  observability.py   JSON request log, LangSmith trace, answer LRU cache
  pricing.py         Groq price table (cost per request)
  ingestion/         loader.py (PyPDF, cleaning), chunking.py (deterministic ids),
                     sections.py (heading-aware splitter)
  indexing/          embeddings.py (ONNX MiniLM adapter), index.py (build/load,
                     manifest, upserts)
  retrieval/         base.py (Retriever protocol), dense.py, bm25.py, hybrid.py (RRF),
                     rerank.py (ONNX cross-encoder), rewrite.py, web.py
  generation/        prompts.py, llm.py, grading.py, citations.py
  api/               app.py (FastAPI), schemas.py
  tracking/, monitoring/   optional MLflow / SageMaker / Evidently hooks
```

## Index

- `python -m rag.indexing.index` builds the index at image build time:
  - PDFs listed in `papers.txt`, downloaded from arXiv
  - recursive chunks of 800/100 characters
  - each chunk id = sha256(source, page, text)
  - upserted into Chroma with ONNX all-MiniLM-L6-v2 vectors
- The index directory holds the Chroma store, `chunks.jsonl` (used by BM25 and the
  eval harness) and `index_manifest.json`.
- `index_version` hashes `papers.txt`, the chunking settings and the embedding
  model. A mismatch on load rebuilds the index, and upserts by id make re-ingesting
  a PDF a no-op.
- 5 papers → 622 chunks.

## Why it fits in 512 MB

| Piece | Choice | Effect |
|---|---|---|
| Embeddings | ChromaDB's ONNX export of all-MiniLM-L6-v2 instead of sentence-transformers | no PyTorch (~700 MB less) |
| Reranker | int8 ONNX cross-encoder via `onnxruntime` + `tokenizers` (already installed) | +23 MB on disk, no new packages |
| BM25 | `rank-bm25` over 622 chunks, built at startup in well under a second | negligible |
| MLOps | MLflow / Evidently / SageMaker moved to `requirements-monitoring.txt` | optional, no-ops when absent |
| Assets | papers, ONNX models and the index baked into the image | fast cold start, no runtime downloads |

Measured with `docker run --memory=512m`: see the README for the current peak.

## Grounding

- **Citations.** Kept chunks are numbered `[1]..[k]`, then web results
  `[k+1]..`, and each is wrapped in a `<source id=… origin=…>` block. The prompt
  requires inline `[n]` citations and says to flag web-sourced claims.
  `build_citations` maps the numbers back to
  `{n, chunk_id, source, page, snippet, url}`, and the demo page renders them as
  footnotes.
- **Refusal.** If the best reranker score (sigmoid of the logit) is below
  `REFUSAL_THRESHOLD` (0.70, chosen by `evals/sweep_refusal.py`), a scope check
  (`check_scope`, one LLM call) asks whether the question is about RAG / retrieval /
  LLM / NLP research. Off-topic questions get a pointer to the example questions
  (`refusal_reason="off_topic"`, `tool_used="none"`) and no rescue; an empty or failed
  check counts as on-topic. Otherwise the question is
  rewritten once into the papers' vocabulary (`rescue_query`, one LLM call) and
  retrieved again. A rewrite that fails, comes back empty or only differs in case and
  whitespace is skipped with a trace line instead of repeating the first retrieval. If that also scores below 0.70, the API answers "not covered by
  the indexed papers" without generating. `RESCUE_REWRITE=false` refuses on the first
  low score instead. The rescue exists because casually worded questions scored too
  low (`evals/results/2026-12-06_rescue_probe.md`). The API also refuses when nothing
  relevant survives grading and the web search finds nothing.
- **LLM failures.** `LLMClient` retries 429s and 5xx with backoff, then raises
  `LLMCallError`. `/ask` (`run(fail_soft=True)`) and `/ask/stream` turn it into a normal
  response with `error` set, a trace line and, on the stream, an `error` event before
  `done`; such results aren't cached. The eval harness keeps the exception, so a quota
  failure can't be scored as an answer.
- **Daily cap fallback.** Groq's free tier caps each model at 100 requests a day, per
  organization, so the demo, CI and my eval runs share one pool. `GROQ_FALLBACK_MODELS`
  (set to `qwen/qwen3.8-27b` in the Docker image) lists models to try when `groq_model`
  hits that cap; the exhausted model is skipped for 15 minutes, then tried again. The
  trace and a `fallback_model` field say when it happened, and those answers aren't
  cached. Evals pin it empty: they measure `groq_model` only. When every model is out,
  the answer says the daily quota is used up instead of "try again in a minute".
- **Trace.** Every node adds one line (retrieval, the gate decision with its score,
  the scope check, rewrites, each grade, the routing decision with its reason, web
  search). `run()` and `stream()` build identical lines from shared helpers.
- **Prompt injection.** Retrieved text is marked as untrusted data, and both the
  grading and answer prompts say never to follow instructions found inside it.
  Three adversarial golden items check this.

## Observability

- **Logs.** One JSON line per request on stdout (`docker logs` on EC2, Render's log view):
  `request_id, endpoint, latency_ms, tokens_in, tokens_out, llm_calls, cost_usd,
  n_chunks, top_score, refused, refusal_reason, error, tool_used, n_citations, cached,
  model, config`.
- **Tracing.** LangSmith, only when `LANGCHAIN_TRACING_V2=true` and a key is set.
  Each request gets one parent run carrying the same fields as metadata.
- **Cache.** An in-memory LRU with a TTL for identical (question, config) pairs.

## Evaluation and CI

- `evals/`: golden set, harness, Ragas judge, bootstrap CIs, ablation report and
  refusal sweep. See [`evals/README.md`](evals/README.md).
- CI runs these jobs:
  - ruff lint and format
  - mypy and pytest (LLM mocked)
  - a retrieval eval gate, with no LLM calls, that fails if recall@5 or MRR on
    verified golden items drops below `evals/thresholds.json`
- Once the checks pass on `main`, `deploy-ec2.yml` runs `/opt/ragmind/deploy.sh`
  (from `deploy/ec2/user-data.sh`) on the EC2 instance through SSM Run Command, using
  GitHub OIDC credentials for a role limited to that instance, then checks `/health`.
  Render deploys the same commit on its own as the fallback.
- A weekly or manual workflow runs the full eval and needs a `GROQ_API_KEY` repo
  secret.
