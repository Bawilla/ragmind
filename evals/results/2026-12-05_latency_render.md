# Latency on Render (2026-12-05)

The deployed app at https://agentmind-h2h5.onrender.com (Render free: 512 MB, 0.1 CPU, linux/amd64), running `main` at
`c7165a3` (PRs #4–#9 merged). Confirmed live before the run: `/openapi.json` has the Phase 4
fields, and the streamed trace for an out-of-corpus question shows the 0.70 threshold.

The same 10 golden questions as the local run (`2026-12-05_latency_arm64.md`), sent one after
another to `POST /ask` from a laptop. Times are the server's `latency_ms`; client wall time was
a median 0.1 s higher (network). The instance was already
awake (a request had just woken it), so this doesn't measure a cold start.

| | |
|---|---|
| First request | 10.4 s |
| Warm requests (n=9), median | **10.2 s** |
| Warm requests, p95 (n=9, interpolated) | 19.2 s |
| Warm requests, max | 22.1 s |
| Errors | 0 |

| # | Question | Latency (s) | Citations | Web fallback |
|---|---|---|---|---|
| 1 | In the original RAG paper by Lewis et al., which Wikipedia dump is use… | 10.4 | 1 | no |
| 2 | How can RAG's knowledge be updated without retraining, and what experi… | 10.2 | 1 | no |
| 3 | In CRAG, what upper and lower confidence thresholds were used to trigg… | 9.6 | 0 | no |
| 4 | How does CRAG's decompose-then-recompose knowledge refinement work?… | 9.8 | 2 | no |
| 5 | In Self-RAG's default inference settings, what retrieval threshold is … | 10.5 | 1 | no |
| 6 | How does Self-RAG let users customize model behavior at inference time… | 12.0 | 2 | yes |
| 7 | According to the RAG survey by Gao et al., what are the three quality … | 9.5 | 1 | no |
| 8 | Why does the Gao et al. RAG survey argue that retrieved content should… | 10.0 | 2 | no |
| 9 | In the 'Lost in the Middle' paper, how many NaturalQuestions-Open quer… | 22.1 | 2 | yes |
| 10 | In the 'Lost in the Middle' paper, what motivates query-aware contextu… | 14.8 | 1 | no |

Compared with the local arm64 run at `--cpus=0.1` (median 27.5 s), Render is about 2.7× faster
on the same questions, so its free-tier CPU allowance behaves more generously than a strict
0.1-CPU cap. Question 9 is the slowest in both runs (22.1 s here, 58.6 s locally).
