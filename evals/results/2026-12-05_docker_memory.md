# Docker memory, with the reranker (2026-12-05)

Image built from `phase-6-docs` for **linux/arm64** (Apple silicon, Colima VM, native).
Render runs linux/amd64. The amd64 build was not usable locally: under Rosetta,
onnxruntime spent 44 minutes on the index step without finishing. So these numbers
are arm64 and still need confirming on amd64.

Run: `docker run --memory=512m --memory-swap=512m --cpus=0.1` (Render free), then five
`POST /ask` calls in sequence:

1. What is Self-RAG and what are reflection tokens?
2. How does Corrective RAG decide when to use web search?
3. What retriever does the original RAG paper use?
4. What datasets is Self-RAG evaluated on, such as PopQA?
5. What is the capital of Australia? (out of corpus)

Memory is read from the container's cgroup v2 files (`memory.current`, `memory.peak`,
`memory.events`), plus `VmHWM` of the uvicorn process. 1 MiB = 1,048,576 bytes.

## Before: all candidates scored in one batch, onnxruntime arena on

| Point | cgroup current | anon |
|---|---|---|
| Idle after startup | 160 MiB | — |
| After question 1 | 433 MiB | 419 MiB |
| After question 2 | 438 MiB | 424 MiB |
| After question 3 | 441 MiB | 427 MiB |
| After question 4 | 450 MiB | 436 MiB |
| Question 5 | **OOM-killed** during retrieval | — |

Reproduced on two runs (both OOM-killed on question 5).

## After: one pair per ONNX run (`SCORE_BATCH = 1`), arena and memory patterns off

| Point | cgroup current | anon |
|---|---|---|
| Idle after startup | 159 MiB | — |
| After question 1 | 287 MiB | 274 MiB |
| After question 2 | 292 MiB | 279 MiB |
| After question 3 | 295 MiB | 281 MiB |
| After question 4 | 296 MiB | 282 MiB |
| After question 5 (refused) | 296 MiB | 282 MiB |

- cgroup `memory.peak`: **304 MiB** (318,365,696 bytes)
- uvicorn `VmHWM` (peak RSS, includes mapped model files): **359 MiB** (367,468 kB)
- `oom 0`, `oom_kill 0`
- Startup to healthy: 31 s at 0.1 CPU
- `/ask` latency at 0.1 CPU, including Groq calls: 19.9–26.4 s (n=5, not a latency benchmark)

An intermediate run with `SCORE_BATCH = 4` peaked at 337 MiB (cgroup) and 399 MiB RSS.
Batch size 1 shipped because the int8 model's scores depend on which passages share a
batch; see the commit message and `src/rag/retrieval/rerank.py`.

## amd64 confirmation (GitHub Actions)

`.github/workflows/memory.yml`, run
[47485329290](https://github.com/Bawilla/agentmind/actions/runs/47485329290) on `39dce7e`,
`ubuntu-latest` (x86-64), same limits and the same five questions:

| | |
|---|---|
| Idle after startup | 162 MiB |
| Container peak (cgroup) | **305 MiB** |
| Server peak RSS (VmHWM) | 362 MiB |
| OOM | `oom 0`, `oom_kill 0` |

No `GROQ_API_KEY` secret was set, so the four in-corpus questions ran retrieval and
reranking, then returned 500 at their first LLM call; the out-of-corpus question was
refused before any LLM call (200). So this run doesn't include handling LLM responses.
The arm64 run above, which did make LLM calls, peaked at 304 MiB.
