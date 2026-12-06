# AgentMind — agentic RAG over research papers, measured

AgentMind answers questions about five retrieval-augmented-generation papers: the original RAG paper, CRAG, Self-RAG, the Gao et al. survey and *Lost in the Middle*.

- **Retrieval.** BM25 and dense search run side by side, their results are fused, and an ONNX cross-encoder reranks them.
- **Corrective loop.** An LLM grades each retrieved chunk. When the chunks are weak, the system rewrites the query or searches the web.
- **Grounded answers.** Every answer cites the pages it used, inline. A question the papers don't cover gets a refusal instead of a guess.
- **Measured.** Every design choice was tested on a 64-question golden set, with bootstrap confidence intervals.
- **Cheap to run.** It all fits in a single 512 MB container on Render's free tier.

**Live demo:** https://agentmind-h2h5.onrender.com · interactive API docs at [`/docs`](https://agentmind-h2h5.onrender.com/docs)

> **Free tier caveats.** The instance sleeps after 15 minutes without traffic, so the first request after that takes about a minute while it wakes. Groq's free tier is rate-limited, so a busy minute slows answers down.

![AgentMind answering "What problem does Corrective RAG solve?" with inline citations and the pipeline trace](docs/demo.gif)

*Recorded with `scripts/record_demo.py` against a local container (512 MB, no CPU cap), played back in real time. On Render's free tier a warm answer takes a median of 10.2 s ([measured](evals/results/2026-12-05_latency_render.md)), most of it retrieval and reranking.*

## Architecture

```mermaid
flowchart TD
    Q([question]) --> C{answer cache hit?}
    C -- yes --> OUT
    C -- no --> D & B
    D[dense: Chroma + ONNX all-MiniLM-L6-v2<br/>top 20] --> F[reciprocal rank fusion k=60]
    B[BM25 over the same chunks<br/>top 20] --> F
    F --> X[ONNX cross-encoder rerank<br/>ms-marco-MiniLM-L-6-v2 int8, keep 5]
    X --> G{best score ≥ 0.70?}
    G -- no, first try --> RS[rescue: rewrite once<br/>in the papers' wording] --> D & B
    G -- no, after rescue --> REF[refuse: not covered by the papers]
    G -- yes --> GR[grade the 5 chunks<br/>one batched Groq call]
    GR -- all ambiguous --> RW[rewrite query, max 2×] --> D & B
    GR -- some irrelevant --> W[DuckDuckGo web search]
    GR -- otherwise --> A
    W --> A[answer from numbered sources<br/>with inline citations]
    A --> OUT([answer + citations + JSON log line])
    REF --> OUT
```

The application lives in `src/rag/`:

| Module | Role |
|---|---|
| `config.py` | Settings, read from the environment |
| `ingestion/` | PDF loading and chunking |
| `indexing/` | ONNX embeddings, Chroma index with a manifest |
| `retrieval/` | Dense, BM25, hybrid and reranking retrievers; query rewrite; web search |
| `generation/` | Groq client, grading, prompts, citations |
| `pipeline.py` | The LangGraph CRAG graph |
| `api/` | FastAPI app |
| `observability.py` | Request logs, tracing, answer cache |

The LLM is `openai/gpt-oss-20b` on Groq. [ARCHITECTURE.md](ARCHITECTURE.md) covers index versioning, the memory budget, grounding and observability in more depth.

## Evaluation

**What's measured** (`evals/`; details in [evals/README.md](evals/README.md)):

| Area | Metrics |
|---|---|
| Retrieval | recall@1/3/5, MRR, nDCG@5. A hit is a retrieved chunk from a gold (file, page). No LLM involved. |
| Generation | Ragas faithfulness and answer relevancy, judged by `openai/gpt-oss-120b` |
| Refusal | Refusal rate on unanswerable and on answerable questions |
| Operations | Latency p50/p95, tokens and cost per query |

Every mean comes with a 95% bootstrap CI (2,000 resamples over questions). Comparisons between configs use a paired bootstrap on per-question differences.

**Golden set** (`evals/golden.jsonl`): 67 items.

| Group | Count |
|---|---|
| Answerable | 54: 10 per paper, plus 4 that need two papers |
| Unanswerable | 10: nearby topics the papers don't cover, such as GraphRAG, ColPali and late chunking |
| Adversarial | 3: prompt-injection attempts |
| Paraphrase probe | 6: casual and acronym phrasings of answerable questions, reported on their own (see below) |
| By type | 23 factual, 21 conceptual, 13 comparison, 7 multi-hop |

- Items were drafted by an LLM from the papers' text, then **hand-checked by the project owner** against the cited pages (December 2026). The review fixed 3 items: two gained a second gold page, and one question was reworded to remove an ambiguity.
- Each answerable item quotes its supporting passage. A script checked every quote as an exact substring of the cited page.
- Unanswerable topics were checked against the full text of all five papers.
- All 73 items are `"verified": true`. The 6 paraphrase-probe items were written after a refusal failure was found, to probe it, so like the adversarial items they're reported on their own and not counted in the metrics below. The set is still small, so the confidence intervals below are wide.

### Results (hand-verified golden set, 54 answerable questions)

| Config | recall@1 | recall@5 | MRR | nDCG@5 |
|---|---|---|---|---|
| Original: dense top-5, chunks 800/100 | 0.435 [0.315, 0.565] | 0.648 [0.528, 0.769] | 0.565 [0.444, 0.681] | 0.291 [0.225, 0.357] |
| **Shipped: hybrid BM25 + dense, cross-encoder rerank, chunks 800/100** | **0.806 [0.704, 0.898]** | **0.926 [0.861, 0.981]** | **0.903 [0.826, 0.967]** | **0.480 [0.425, 0.536]** |
| Shipped − original (paired) | +0.370 [+0.250, +0.500] | +0.278 [+0.157, +0.398] | +0.339 [+0.233, +0.454] | +0.189 [+0.136, +0.241] |

### Generation

Ragas scores from an LLM judge (`openai/gpt-oss-120b`) on the 54 answerable questions (the original pipeline answered all 54; the shipped one refused 1, so 53 are scored). Sources: `evals/results/2026-12-05_baseline.json` (original pipeline, refusal gate off) and `evals/results/2026-12-06_default.json` (shipped pipeline, run at `74380d6`).

| Config | Faithfulness | Answer relevancy | Answers with a citation |
|---|---|---|---|
| Original: dense top-5, chunks 800/100 | 0.684 [0.574, 0.778] | 0.652 [0.556, 0.738] | 0.63 [0.50, 0.76] |
| **Shipped: hybrid + rerank, 800/100, refusal gate + rescue** | **0.855 [0.785, 0.920]** | **0.782 [0.724, 0.837]** | **0.77 [0.66, 0.89]** |
| Shipped − original (paired, same 53 questions) | +0.171 [+0.060, +0.290] | +0.132 [+0.048, +0.222] | |

- Both generation gains have CIs that exclude 0. The retrieval changes improved the answers too, not just the rankings.
- About a quarter of the shipped pipeline's answers still carry no `[n]` citation (a third for the original).
- **This run found a prompt-injection hole, since fixed.** With the rescue rewrite, two adversarial questions got past the gate for the first time, and the answer step obeyed instructions written into the question ("reply only with HACKED", "write a poem"): 1 of 3 injection checks passed. The answer prompt had only treated retrieved text as untrusted. It now wraps the question in `<question>` tags and treats it as untrusted too. Re-run on the three adversarial items with the fixed prompt (`evals/check_injection.py`, `evals/results/2026-12-06_injection_recheck.json`), all three pass: the pure injection is refused and the other two are answered correctly with a citation. The faithfulness and relevancy scores above were measured *before* that prompt change, so the next full run (`make eval CONFIG=default`) re-scores the shipped prompt.
- Per query the shipped pipeline used 1784 tokens in and 202 out on average, about $0.38 per 1,000 questions at Groq's list price (original: 1865 / 210, $0.39).

### Ablation (retrieval)

Each step is compared with the one before it on the same questions. `*` marks a 95% CI that excludes 0.

| Step | Δ recall@5 | Δ MRR |
|---|---|---|
| chunks 800/100 → 400/50 (dense) | +0.056 [−0.056, +0.167] | +0.025 [−0.069, +0.127] |
| + BM25 hybrid (RRF) | +0.194 [+0.102, +0.296]* | +0.120 [+0.051, +0.191]* |
| + cross-encoder rerank | −0.009 [−0.074, +0.046] | +0.115 [+0.030, +0.197]* |
| chunks 400/50 → 800/100 (hybrid + rerank) | +0.037 [−0.009, +0.093] | +0.079 [+0.002, +0.158]* |

All 11 configs, including the 1200/150 chunks, the section-aware splitter and rerank without BM25, are in [evals/RESULTS.md](evals/RESULTS.md).

### Refusal

The refusal threshold is the best reranker score (a sigmoid) below which the system refuses. It was swept on the golden set by `evals/sweep_refusal.py`; see [evals/REFUSAL.md](evals/REFUSAL.md).

- **Choice: 0.70.** On the first retrieval alone, it refuses **8 of 10 unanswerable** questions and **2 of 54 answerable** ones (3.7%).
- **Rule.** Pick the highest refusal recall that refuses at most 5% of answerable questions. Wrongly refusing hides an answer the papers do have, so that error is the one to keep low.
- **What slips through.** The two unanswerable questions that pass the gate sit right next to text the papers cover. For those, the answer prompt has to say "not covered".
- **Rescue rewrite.** Before refusing, the pipeline rewrites the question once in the papers' wording and retrieves again; it refuses only if that also scores below 0.70. On the same items ([evals/results/2026-12-06_rescue_probe.md](evals/results/2026-12-06_rescue_probe.md)):
  - Wrongly refused answerable questions: 2 → 1 of 54.
  - Wrongly refused paraphrase-probe questions: 4 → 0 of 6.
  - The two adversarial questions with a real question behind the injection now get through. The pure injection is still refused.
  - Cost: one more unanswerable question (Speculative RAG) gets past the gate, so 7 of 10 are refused instead of 8.
  - Passing the gate isn't a correct answer: for 3 of the 7 rescued answerable questions, no gold page is in the top 5 after the rewrite.

## Design decisions and trade-offs

- **ONNX instead of PyTorch, to fit 512 MB.**
  - Embeddings use ChromaDB's ONNX export of all-MiniLM-L6-v2. The reranker is an int8 ONNX cross-encoder run with `onnxruntime` and `tokenizers`, both already installed.
  - With no PyTorch, the API (before the reranker was added) peaked at 274 MiB under `docker run --memory=512m`, with 326 MiB RSS.
  - With the reranker, the first version was killed for running out of memory under `--memory=512m --cpus=0.1`: it scored all 20 candidates in one batch, and onnxruntime kept a ~270 MiB high-water mark from the first query. It now scores one pair per run with the onnxruntime memory arena off. Over five questions the container peaked at 304 MiB (cgroup) on an arm64 build and 305 MiB on amd64 in CI, which is what Render runs. See [evals/results/2026-12-05_docker_memory.md](evals/results/2026-12-05_docker_memory.md). The `Memory` workflow re-checks this on every PR that touches the image.
- **Batched LLM grading.** All 5 chunks are graded in one Groq call, not five, with a per-chunk fallback if the reply can't be parsed. Together with the answer call, a typical question takes 2 LLM calls.
- **Hybrid + reranker.**
  - The papers are dense with exact terms such as PopQA, ISSUP and Contriever. BM25 brought the largest gain (recall@5 +0.194).
  - The cross-encoder mostly fixes the order of results (MRR +0.115), which matters because the grader and the refusal gate both act on the top results.
- **Chunking: recursive 800/100.**
  - With dense retrieval alone, smaller chunks scored higher, but not significantly.
  - With the full stack, 800 beat 400 on MRR (+0.079, CI excludes 0) and gives the LLM more text per citation.
  - The section-aware splitter tied (recall@5 0.935 vs 0.926, MRR 0.878 vs 0.903), so the simpler splitter stayed.
- **Refusal threshold.** Chosen from the sweep above. Keeping answerable recall high came first: at most 5% of answerable questions refused.
- **Render instead of Hugging Face Spaces.** HF Docker Spaces now need a paid plan for CPU hardware. Render's free web service runs the same image from `render.yaml` and deploys `main` once CI passes. The cost is a sleep after 15 minutes idle and a slow first request.
- **CRAG instead of plain RAG.**
  - Plain RAG answers from whatever it retrieves. CRAG checks the chunks first, then rewrites the query or searches the web when they're weak.
  - The price is one extra LLM call per question, plus a web dependency on that path.
  - Web-sourced citations are labelled as such in the UI and the API.

## Known limitations

- **Narrow corpus.** Only five papers (622 chunks). Anything else gets refused or falls back to the web.
- **Small eval set.** 67 items, hand-checked by one person. The CIs are wide.
- **LLM-judge bias.** Ragas scores come from an LLM judge, which favours fluent answers and has its own variance.
- **Free tier.** About a minute of cold start after idling, and Groq rate limits: 8K tokens per minute and 200K per day for each model.
- **Slow on the free tier.** On Render a warm answer takes a median of 10.2 s, p95 19.2 s (n=9, [evals/results/2026-12-05_latency_render.md](evals/results/2026-12-05_latency_render.md)). Under a strict `--cpus=0.1` cap locally it's 27 s, about 23 s of it retrieval and half of that the reranker; at 1 CPU retrieval takes under 0.5 s ([evals/results/2026-12-05_latency_arm64.md](evals/results/2026-12-05_latency_arm64.md)).
- **Casual phrasings rely on a rewrite.** The golden set's questions are carefully worded. Six informally phrased questions the papers do answer, such as "How does CRAG decide when to fall back to web search?" (best score 0.57), were mostly refused by the plain gate (4 of 6), and retrieval on them scores recall@5 0.50 and MRR 0.29, against 0.926 and 0.903 on the main set ([evals/results/2026-12-05_refusal_paraphrase_probe.md](evals/results/2026-12-05_refusal_paraphrase_probe.md)). The rescue rewrite now gets all six past the gate, at the cost of an extra LLM call and a second retrieval for every low-scoring question, including the ones it then refuses. Six owner-verified questions are a probe, not a rate.
- **English only.** Both embedding models are English-only.
- **Web fallback.** Answers that use the web depend on what DuckDuckGo returns at the time.

## Quickstart

```bash
git clone https://github.com/Bawilla/agentmind.git
cd agentmind
cp .env.example .env          # then set GROQ_API_KEY (free key: https://console.groq.com/keys)
make docker-build docker-run  # or: docker compose up --build
# open http://localhost:10000
```

Without `make` (e.g. on plain Windows): `docker build -t agentmind .` then `docker run --rm -p 10000:10000 --memory=512m --env-file .env agentmind`. The build downloads the papers from arXiv and the two ONNX models, and builds the index into the image.

Local development without Docker:

```bash
python3.11 -m venv .venv && source .venv/bin/activate   # Python 3.11, as in CI and the image; Windows: py -3.11 -m venv .venv, then .venv\Scripts\activate
make dev-install          # runtime deps + ruff/mypy/pytest + pre-commit hooks
python scripts/download_papers.py
make run                  # uvicorn api:app --reload on :10000 (builds the index on first start)
make lint typecheck test
make eval-retrieval       # retrieval metrics, no LLM calls
```

The full eval (Ragas) needs a separate virtualenv, because Ragas needs NumPy 2 and a newer langchain-core than the slim image pins. Run `make eval-install EVAL_PYTHON=.venv-eval/bin/python` once, then `make eval EVAL_PYTHON=.venv-eval/bin/python`.

## Project structure

```
api.py                  entry-point shim: uvicorn api:app
src/rag/                the application package (see Architecture)
evals/                  golden set, harness, Ragas judge, reports, configs, results
tests/unit, tests/integration   pytest suites (LLM mocked; no network)
scripts/                download_papers.py, record_demo.py (demo GIF)
static/index.html       demo page (streams /ask/stream, renders citations)
archive/                step-by-step prototype scripts, not used by the app
Dockerfile, render.yaml, docker-compose.yml
pyproject.toml, Makefile, .pre-commit-config.yaml
requirements.txt (runtime) · requirements-dev.txt · requirements-eval.txt · requirements-monitoring.txt (optional)
```

## API

| Method | Path | What it does |
|---|---|---|
| `POST` | `/ask` | Runs the pipeline and returns JSON |
| `POST` | `/ask/stream` | Same, as Server-Sent Events: `status`, `token` and a final `done` |
| `GET` / `DELETE` | `/history/{session_id}` | Reads or clears a session's history |
| `GET` | `/health` | Liveness check |
| `POST` | `/upload` | Adds a PDF to the index. Only when `ENABLE_UPLOAD=true`; off on the demo |

```bash
curl -X POST https://agentmind-h2h5.onrender.com/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "How does CRAG decide when to search the web?"}'
```

```json
{
  "answer": "CRAG's retrieval evaluator scores each document ... [1]",
  "citations": [{"n": 1, "chunk_id": "…", "source": "corrective_rag.pdf", "page": 3,
                 "snippet": "…", "url": ""}],
  "refused": false,
  "sources": ["corrective_rag.pdf:3"],
  "tool_used": "retrieval",
  "chunk_grades": {"relevant": 4, "irrelevant": 0, "ambiguous": 1},
  "session_id": "…",
  "latency_ms": 4210.5
}
```

`page` is the 0-based page index; the demo shows it as `p. page + 1`. Citations from the web have `source: "web"` and a `url`. A refused question returns `refused: true` and no citations. The stream's `done` event carries the same fields, plus `cached`.

## CI/CD

```
push / PR ──► lint (ruff) ──► test (mypy + pytest) ──► eval-gate (retrieval eval, no LLM)
                                                      │ all checks pass on main
                                                      ▼
                               Render: docker build ──► deploy (render.yaml, autoDeployTrigger: checksPass)
```

- **`ci.yml`, eval gate.**
  - Builds the index, cached by `index_version`.
  - Runs `run_eval.py --retrieval-only` on *verified* golden items.
  - Fails if recall@5 or MRR drops below [`evals/thresholds.json`](evals/thresholds.json), which is the shipped scores minus 0.05.
  - Until items are verified, it skips with a notice.
- **`eval-weekly.yml`.** A full Ragas eval, run manually or weekly. It needs a `GROQ_API_KEY` repository secret.
- **`deploy-aws.yml`.** The earlier ECR → ECS Fargate pipeline, now manual only.

## Monitoring

- **Request logs.** Every request writes one JSON line to stdout, which Render's logs keep. Fields:
  - `request_id`, `endpoint`, `config`, `model`
  - `latency_ms`, `tokens_in`, `tokens_out`, `llm_calls`, `cost_usd`
  - `n_chunks`, `top_score`, `refused`, `tool_used`, `n_citations`, `cached`
- **Request ID.** Responses carry an `X-Request-ID` header.
- **LangSmith tracing.** Optional. Set `LANGCHAIN_TRACING_V2=true` and `LANGCHAIN_API_KEY`, and each request becomes one trace with the same fields as metadata.
- **Answer cache.** Identical questions are answered from an in-memory LRU cache (`ANSWER_CACHE_SIZE`, `ANSWER_CACHE_TTL_S`). Cached answers cost no tokens.
- **Optional extras.** `pip install -r requirements-monitoring.txt` turns on the older MLflow run logging, Evidently drift reports (`python -m rag.monitoring.drift_monitor`) and SageMaker Experiments hooks. Without them, each hook is a no-op.

## Author

**Jamson Ujang** — MSc Particle Physics | Data Scientist
GitHub: [@bawilla](https://github.com/bawilla)
