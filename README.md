# RagMIND: agentic RAG over research papers

RagMIND answers questions about five RAG papers: the original RAG paper, CRAG, Self-RAG, the Gao et al. survey and *Lost in the Middle*. I built it to learn what actually moves retrieval quality, so every design choice below comes with a measurement.

- Hybrid retrieval (BM25 + dense, fused), then an ONNX cross-encoder rerank.
- A corrective loop: an LLM grades the chunks, and weak results trigger a query rewrite or a web search.
- Answers cite their pages inline. Off-topic questions get a pointer to the examples, and questions the papers don't cover get refused.
- Runs in one 512 MB container: on an AWS EC2 t3.micro behind Caddy (HTTPS), with Render's free tier as a fallback.

**Live demo:** https://ragmind.jamson.dev · interactive API docs at [`/docs`](https://ragmind.jamson.dev/docs)

> A typical answer takes about 3 s. Groq's free-tier rate limit slows things down when several questions arrive within a minute.

![RagMIND answering "What problem does Corrective RAG solve?" with inline citations and the pipeline trace](docs/demo.gif)

*Recorded locally (512 MB, no CPU cap) with `scripts/record_demo.py`.*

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
    G -- no, first try --> SC{about RAG research?<br/>one Groq call}
    SC -- no --> OT[off-topic: point to the examples]
    SC -- yes or no reply --> RS[rescue: rewrite once<br/>in the papers' wording] --> D & B
    G -- no, after rescue --> REF[refuse: not covered by the papers]
    G -- yes --> GR[grade the 5 chunks<br/>one batched Groq call]
    GR -- all ambiguous --> RW[rewrite query, max 2×] --> D & B
    GR -- some irrelevant --> W[DuckDuckGo web search]
    GR -- otherwise --> A
    W --> A[answer from numbered sources<br/>with inline citations]
    A --> OUT([answer + citations + JSON log line])
    REF --> OUT
    OT --> OUT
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

What I measure (`evals/`, details in [evals/README.md](evals/README.md)):

| Area | Metrics |
|---|---|
| Retrieval | recall@1/3/5, MRR, nDCG@5. A hit is a retrieved chunk from a gold (file, page). No LLM involved. |
| Generation | Ragas faithfulness and answer relevancy, judged by `openai/gpt-oss-120b` |
| Refusal | Refusal rate on unanswerable and on answerable questions |
| Operations | Latency p50/p95, tokens and cost per query |

Every mean has a 95% bootstrap CI, and config comparisons use a paired bootstrap over questions.

**Golden set** (`evals/golden.jsonl`):

| Group | Count |
|---|---|
| Answerable | 54: 10 per paper, plus 4 that need two papers |
| Unanswerable | 10: nearby topics the papers don't cover, such as GraphRAG, ColPali and late chunking |
| Adversarial | 3: prompt-injection attempts |
| Paraphrase probe | 6: casual and acronym phrasings of answerable questions, reported on their own (see below) |
| By type | 23 factual, 21 conceptual, 13 comparison, 7 multi-hop |

- An LLM drafted the items from the papers; I checked every one against its cited page and fixed 3. A script confirms each evidence quote appears word for word on its page.
- The paraphrase and adversarial items are reported separately, not in the main numbers.
- It's small, so the CIs are wide. And the configs and the refusal threshold were tuned on this same set, so treat the shipped numbers as optimistic.

### Results (hand-verified golden set, 54 answerable questions)

| Config | recall@1 | recall@5 | MRR | nDCG@5 |
|---|---|---|---|---|
| Original: dense top-5, chunks 800/100 | 0.44 [0.31, 0.56] | 0.65 [0.53, 0.77] | 0.56 [0.44, 0.68] | 0.29 [0.22, 0.36] |
| **Shipped: hybrid + rerank, chunks 800/100** | **0.81 [0.70, 0.90]** | **0.93 [0.86, 0.98]** | **0.90 [0.83, 0.97]** | **0.48 [0.43, 0.54]** |
| Shipped − original (paired) | +0.37 [+0.25, +0.50] | +0.28 [+0.16, +0.40] | +0.34 [+0.23, +0.45] | +0.19 [+0.14, +0.24] |

### Generation

Ragas scores (judge: `openai/gpt-oss-120b`) on the 54 answerable questions. The original pipeline answered all 54; the shipped one refused 1, so 53 are scored. ([original](evals/results/2026-12-05_baseline.json), [shipped](evals/results/2026-12-06_default.json))

| Config | Faithfulness | Answer relevancy | Answers with a citation |
|---|---|---|---|
| Original: dense top-5, chunks 800/100 | 0.68 [0.57, 0.78] | 0.65 [0.56, 0.74] | 0.63 [0.50, 0.76] |
| **Shipped: hybrid + rerank, refusal gate + rescue** | **0.85 [0.78, 0.92]** | **0.78 [0.72, 0.84]** | **0.77 [0.66, 0.89]** |
| Shipped − original (paired, same 53) | +0.17 [+0.06, +0.29] | +0.13 [+0.05, +0.22] | |

So the retrieval work shows up in the answers too, not just the rankings. Both costs are about $0.38–0.39 per 1,000 questions.

That run also caught a prompt-injection hole. Once the rescue rewrite (below) let the adversarial questions past the gate, the answer step obeyed instructions written into the question: one replied "HACKED", another wrote a poem about cats. I'd only marked retrieved text as untrusted. The question now goes in `<question>` tags and is treated as untrusted too, and a re-run of the three adversarial items passes all three ([re-check](evals/results/2026-12-06_injection_recheck.json)). The scores above predate that prompt change, so the next full run re-scores it.

### Ablation (retrieval)

Each step against the one before, on the same questions. `*` = CI excludes 0.

| Step | Δ recall@5 | Δ MRR |
|---|---|---|
| chunks 800/100 → 400/50 (dense) | +0.056 [−0.056, +0.167] | +0.025 [−0.069, +0.127] |
| + BM25 hybrid (RRF) | +0.194 [+0.102, +0.296]* | +0.120 [+0.051, +0.191]* |
| + cross-encoder rerank | −0.009 [−0.074, +0.046] | +0.115 [+0.030, +0.197]* |
| chunks 400/50 → 800/100 (hybrid + rerank) | +0.037 [−0.009, +0.093] | +0.079 [+0.002, +0.158]* |

All 11 configs are in [evals/RESULTS.md](evals/RESULTS.md).

### Refusal

If the best reranker score is below 0.70, the system doesn't answer. I picked 0.70 with `evals/sweep_refusal.py` ([REFUSAL.md](evals/REFUSAL.md)): the highest refusal rate that wrongly refuses at most 5% of answerable questions, because hiding a real answer is the worse mistake. On the first retrieval alone it refuses 8 of 10 unanswerable questions and 2 of 54 answerable ones. The two that slip through are close to topics the papers do cover.

When the gate fails, one LLM call first checks the question is about RAG research at all. If it isn't ("best pizza in Berlin"), the answer points to the example questions and nothing more runs. An empty or failed check counts as on-topic, so it can't block a real question, and questions that pass the gate never pay for it. Adding it didn't change any refusal count below: in two runs on the golden set it turned away only one item, a prompt injection with no research question in it, which was refused anyway. ([scope check probe](evals/results/2026-12-19_scope_check_probe.md))

Before refusing an on-topic question, the pipeline rewrites it once in the papers' wording and retrieves again, and refuses only if that scores below 0.70 too. That cut wrong refusals from 2 to 1 of 54 and, on the casual-phrasing probe, from 4 to 0 of 6. The price: one more unanswerable question (Speculative RAG) gets through, answered from the web, so 7 of 10 are refused instead of 8, and a question that fails the gate now costs up to two extra LLM calls (scope check and rescue) and a second retrieval. ([rescue probe](evals/results/2026-12-06_rescue_probe.md))

## Design decisions and trade-offs

- **No PyTorch, to fit in 512 MB.** Embeddings and the reranker both run on onnxruntime. My first reranker got OOM-killed at Render's limits: it scored all 20 candidates in one batch and onnxruntime held on to ~270 MiB. Scoring one pair at a time with the memory arena off fixed it; the container now peaks around 305 MiB ([memory run](evals/results/2026-12-05_docker_memory.md)), and a CI job re-checks it on every PR that touches the image.
- **BM25 matters most here.** The papers are full of exact terms (PopQA, ISSUP, Contriever) that dense embeddings blur. Adding BM25 was the biggest single gain, recall@5 +0.19. The reranker barely changes what's retrieved but puts the right chunk first (MRR +0.12), which is what the grader and the refusal gate look at.
- **800-token chunks.** Smaller chunks looked slightly better with dense retrieval alone, but not significantly. With the full stack 800 beat 400 on MRR, and it gives the LLM more context per citation. A section-aware splitter tied, so I kept the simpler one.
- **One grading call, not five.** All 5 chunks are graded in a single Groq call (with a per-chunk fallback if parsing fails), so a typical question costs 2 LLM calls.
- **CRAG over plain RAG.** Checking the chunks before answering costs an extra LLM call, but lets the system rewrite the query or go to the web instead of answering from junk. Web citations are labelled as such.
- **EC2, with Render as the fallback.** Render's free tier runs the image for nothing, but at 0.1 CPU an answer took a median of 10.2 s and the service sleeps when idle. The same image on an EC2 t3.micro answers in a median of 2.9 s with no cold start ([EC2 run](evals/results/2026-12-09_latency_ec2.md)), paid from AWS free-plan credits. Because the app still fits Render's 512 MB, switching back is one DNS change. (HF Docker Spaces now need a paid plan for CPU, so they were out.)

## Known limitations

- **Casual questions lean on a rewrite.** The golden questions are worded like the papers. On six casually phrased questions the papers do answer (e.g. "How does CRAG decide when to fall back to web search?"), the plain gate refused 4 of 6 and recall@5 fell to 0.50. My guess is the LLM-drafted golden set shares too much vocabulary with the papers, which flatters BM25. The rescue rewrite now gets all six past the gate, but for two of them the answer still misses (one says the papers don't cover it, one comes from the web and is wrong). Six questions is a probe, not a rate. ([probe](evals/results/2026-12-05_refusal_paraphrase_probe.md), [rescue](evals/results/2026-12-06_rescue_probe.md))
- **No held-out set.** I chose the config and the threshold on the same questions I report, and there are only 54 of them.
- **Groq's free tier sets the pace under load.** On EC2, questions spaced like separate visitors take a median of 2.9 s (p95 3.8 s). Ten sent back to back hit Groq's 8K tokens-a-minute limit and the median rose to 9.3 s ([EC2 run](evals/results/2026-12-09_latency_ec2.md)). On Render's 0.1 CPU it was 10.2 s even before that ([Render run](evals/results/2026-12-05_latency_render.md)).
- **Small corpus.** Five papers, 622 chunks, English only. Anything else is refused or goes to the web, where answers depend on DuckDuckGo.
- **LLM judge.** Ragas scores come from an LLM, which favours fluent answers.
- **Free tiers.** The EC2 server runs on AWS free-plan credits until mid-2027; Groq allows 8K tokens a minute and 200K a day per model.

## Quickstart

```bash
git clone https://github.com/Bawilla/RagMIND.git
cd RagMIND
cp .env.example .env          # then set GROQ_API_KEY (free key: https://console.groq.com/keys)
make docker-build docker-run  # or: docker compose up --build
# open http://localhost:10000
```

Without `make` (e.g. on plain Windows): `docker build -t ragmind .` then `docker run --rm -p 10000:10000 --memory=512m --env-file .env ragmind`. The build downloads the papers from arXiv and the two ONNX models, and builds the index into the image.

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
| `POST` | `/ask/stream` | Same, as Server-Sent Events: `status`, `token`, `error` (an LLM call failed) and a final `done` |
| `GET` / `DELETE` | `/history/{session_id}` | Reads or clears a session's history |
| `GET` | `/health` | Liveness check |
| `POST` | `/upload` | Adds a PDF to the index. Only when `ENABLE_UPLOAD=true`; off on the demo |

```bash
curl -X POST https://ragmind.jamson.dev/ask \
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

`page` is the 0-based page index; the demo shows it as `p. page + 1`. Citations from the web have `source: "web"` and a `url`. A refused question returns `refused: true` and no citations; `off_topic: true` means the scope check turned it away. `graded` says whether chunk grading ran, `trace` lists the pipeline steps (the stream sends them as `status` events), and `tool_used` is `none` when the answer used neither the papers nor the web. If the LLM fails after retries, `/ask` still returns 200 with `error` set and a short apology as the answer. When `openai/gpt-oss-20b` has used its daily request quota, the deployed app answers with a fallback model (`qwen/qwen3.8-27b`) and names it in `fallback_model`; the eval numbers above don't cover those answers. Leading, trailing and repeated whitespace in `question` is collapsed; a blank question gets a 422. The stream's `done` event carries the same fields except `trace`, plus `cached`.

## CI/CD

```
push / PR ──► lint (ruff) ──► test (mypy + pytest) ──► eval-gate (retrieval eval, no LLM)
                                                      │ all checks pass on main
                                                      ▼
                               EC2:    deploy-ec2.yml ──► SSM Run Command ──► deploy.sh ──► health check
                               Render: docker build ──► deploy (render.yaml, autoDeployTrigger: checksPass)
```

- **EC2 (live).** [`deploy/ec2/user-data.sh`](deploy/ec2/user-data.sh) sets up the server on first boot: Docker, the app container (`--memory=512m`, same as Render) and Caddy for HTTPS. It also installs `/opt/ragmind/deploy.sh`, which pulls `main`, rebuilds and restarts; it runs through SSM Run Command, so the server has no SSH port. The Groq key lives in SSM Parameter Store, and an AWS Budget alerts at $5 a month. `deploy-ec2.yml` runs it after CI passes on `main`, using short-lived OIDC credentials for a role that can only run commands on that instance, then checks the public `/health`. No AWS keys are stored in GitHub.

- **`ci.yml`, eval gate.**
  - Builds the index, cached by `index_version`.
  - Runs `run_eval.py --retrieval-only` on *verified* golden items.
  - Fails if recall@5 or MRR drops below [`evals/thresholds.json`](evals/thresholds.json), which is the shipped scores minus 0.05.
- **`eval-weekly.yml`.** A full Ragas eval, run manually or weekly. It needs a `GROQ_API_KEY` repository secret.
- **`deploy-aws.yml`.** The earlier ECR → ECS Fargate pipeline, now manual only.

## Monitoring

- **Request logs.** Every request writes one JSON line to stdout (`docker logs` on EC2, the log view on Render). Fields:
  - `request_id`, `endpoint`, `config`, `model`
  - `latency_ms`, `tokens_in`, `tokens_out`, `llm_calls`, `cost_usd`
  - `n_chunks`, `top_score`, `refused`, `refusal_reason`, `error`, `fallback_model`, `tool_used`, `n_citations`, `cached`
- **Request ID.** Responses carry an `X-Request-ID` header.
- **LangSmith tracing.** Optional. Set `LANGCHAIN_TRACING_V2=true` and `LANGCHAIN_API_KEY`, and each request becomes one trace with the same fields as metadata.
- **Answer cache.** Identical questions are answered from an in-memory LRU cache (`ANSWER_CACHE_SIZE`, `ANSWER_CACHE_TTL_S`). Cached answers cost no tokens.
- **Optional extras.** `pip install -r requirements-monitoring.txt` turns on the older MLflow run logging, Evidently drift reports (`python -m rag.monitoring.drift_monitor`) and SageMaker Experiments hooks. Without them, each hook is a no-op.

## Author

**Jamson Ujang**, MSc Particle Physics, data scientist.

I built this with Claude Code as a pair programmer. The eval design, the golden-set review and the trade-off calls above are mine.
GitHub: [@bawilla](https://github.com/bawilla)
