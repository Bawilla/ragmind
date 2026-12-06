# evals/

Evaluation harness for AgentMind. Every number in the project README comes from
a results file in `evals/results/`.

## Golden set — `golden.jsonl`

64 items over the five indexed papers:

| | count |
|---|---|
| answerable | 54 (10 per paper + 4 that need two papers) |
| unanswerable | 10 (topics close to the papers but not covered, e.g. GraphRAG, ColPali, late chunking) |
| types | 23 factual · 21 conceptual · 13 comparison · 7 multi-hop |

Each item:

```json
{"id": "crag-03", "question": "...", "reference_answer": "...",
 "gold_sources": [{"file": "corrective_rag.pdf", "page": 3}],
 "answerable": true, "type": "factual",
 "evidence": ["<verbatim passage from that page>"], "verified": true}
```

- `page` is the 0-based page index PyPDF assigns, the same number stored in the index metadata.
- `evidence[i]` is an exact substring of page `gold_sources[i]`'s extracted text (checked by script when the set was built).
- Items were drafted by an LLM from the papers' text, then the evidence quotes were checked mechanically. The project owner then hand-checked every item against its cited pages (December 2026) and set `verified: true`; 3 items were fixed in that review. New items start as `false` until a person reviews them.
- Unanswerable topics were checked against the full text of all five papers by keyword search.

Only `verified: true` items count by default. `--include-unverified` also counts unreviewed items, and the results file records that (`golden.verified_only`, `golden.n_verified`).

## Running

```bash
# retrieval only — no LLM calls, runs anywhere the app runs
python evals/run_eval.py --config baseline --retrieval-only

# full: pipeline answers + Ragas judge (needs GROQ_API_KEY and the eval venv)
python evals/run_eval.py --config baseline
python evals/report.py --configs baseline ...      # -> evals/RESULTS.md

# targeted checks (a few Groq calls each)
python evals/probe_rescue.py       # refusal gate with and without the rescue rewrite
python evals/check_injection.py    # the 3 adversarial items through the shipped pipeline
```

A full run of the shipped config takes several hours, almost all of it pacing
under the tokens-per-minute budget.

Configs are JSON files in `evals/configs/` whose `settings` override `rag.config.Settings`
(e.g. `{"use_bm25": true}`). Each config gets its own cached index under `evals/.cache/indexes/<index_version>/`.

The Ragas judge needs a newer langchain-core and NumPy 2 than the runtime image pins, so it
lives in a separate virtualenv (see `requirements-eval.txt`). Retrieval-only runs work in the app's own environment.

## Metrics

| Metric | How |
|---|---|
| recall@1/3/5 | fraction of an item's gold pages that appear among the top-k retrieved chunks |
| MRR | 1 / rank of the first chunk from a gold page |
| nDCG@5 | binary relevance per chunk; the ideal ranking puts min(5, #chunks on gold pages) relevant chunks first |
| precision@5 | share of the top 5 chunks that come from a gold page (a cheap, non-LLM context precision) |
| faithfulness | Ragas: share of the answer's claims supported by the contexts it was given (paper chunks kept by the grader, plus web results when the fallback fired) |
| answer relevancy | Ragas ResponseRelevancy, strictness 1 (one generated question per answer, to save judge tokens) |
| refusal rate | on unanswerable items (should be high) and answerable items (should be low) |
| latency p50/p95, tokens, cost | measured per pipeline run; cost uses `pricing.py` (Groq list prices) |

Every mean has a 95% percentile-bootstrap CI (2,000 resamples over questions). Comparisons
between configs use a paired bootstrap over the per-question differences (`report.py --ablation`).

## Rate limits and caching

Groq's free tier gives each model 8K tokens/minute and 200K tokens/day. A baseline run spends
about 1.5–2K pipeline tokens per question (gpt-oss-20b) and a few thousand judge tokens per
answer (gpt-oss-120b), so one full run of all 64 items uses most of a day's judge budget.
The harness:

- paces calls with a client-side tokens-per-minute budget and retries 429s with backoff,
- stops cleanly when the daily quota is exhausted and keeps everything done so far,
- caches pipeline outputs (keyed by config fingerprint, the text of `prompts.py` and the question) and judge scores (keyed by
  judge model + metric + question + answer + contexts) in `evals/.cache/`, so a re-run resumes
  instead of re-spending calls.

## Caveats

- LLM-judge scores are noisy and biased toward fluent answers; treat small differences with suspicion and look at the CIs.
- 54 answerable questions is a small set: CIs are wide, so many ablation differences will not be significant.
- The web fallback makes answers depend on DuckDuckGo results at run time.
