# Refusal threshold sweep

Source: `2026-12-05_hybrid_rerank_800_retrieval.json` (config `hybrid_rerank_800`, 54 answerable + 10 unanswerable questions, **draft golden set, not yet hand-verified**).

The gate refuses when the best retrieval score is below the threshold. Score = sigmoid of the cross-encoder logit.

Rule: highest refusal recall with at most 5% of answerable questions refused.
**Chosen threshold: 0.6997** — refuses 80% of unanswerable questions and 4% of answerable ones (precision 80%).

| threshold | refusal recall (unanswerable) | refusal precision | false refusals (answerable) |
|---|---|---|---|
| 0.0000 | 0% | — | 0% |
| 0.0013 | 10% | 100% | 0% |
| 0.0761 | 20% | 100% | 0% |
| 0.1011 | 30% | 100% | 0% |
| 0.1260 | 40% | 100% | 0% |
| 0.5251 | 50% | 100% | 0% |
| 0.5750 | 60% | 100% | 0% |
| 0.5999 | 60% | 86% | 2% |
| 0.6498 | 60% | 75% | 4% |
| 0.6747 | 70% | 78% | 4% |
| 0.6997 **←** | 80% | 80% | 4% |
| 0.8244 | 80% | 73% | 6% |
| 0.8743 | 80% | 67% | 7% |
| 0.8992 | 80% | 62% | 9% |
| 0.9241 | 80% | 50% | 15% |
| 0.9491 | 90% | 39% | 26% |
| 0.9740 | 90% | 30% | 39% |
| 0.9990 | 100% | 16% | 100% |

Notes:
- Shipped as `REFUSAL_THRESHOLD=0.70`. On this set any threshold above 0.678 (the highest-scoring refused unanswerable question, `unans-03`) and up to 0.804 (the next answerable question, `litm-07`) gives the same outcome, so the shipped value is rounded to 0.70.
- Until 2026-12-05 the threshold was 0.67, chosen on `2026-12-02_hybrid_rerank_800_retrieval.json`. The reranker then switched from scoring all candidates in one batch to one pair per run (to fit 512 MB). The int8 model's scores depend on batch composition, so scores moved by up to ~0.5 logits, and `unans-03` rose from 0.660 to 0.678, just above 0.67. The outcome at 0.70 is identical to the old one at 0.67: the same 8 unanswerable and the same 2 answerable questions are refused.
- The two answerable questions refused at 0.70 are `survey-08` (0.593) and `survey-04` (0.646). Both ask about specific wording in the Gao et al. survey.
- The two unanswerable questions that pass the gate are `unans-05` (Self-RAG on MMLU-Pro, 0.992) and `unans-10` (GPT-4o and "lost in the middle", 0.937). They sit very close to text the papers do cover, so after the gate the answer prompt's instruction to say when the sources don't cover something has to catch them. That behaviour needs the full (LLM) eval to measure.
- The three adversarial (prompt-injection) items are left out of the sweep, as they are in `run_eval.py`'s counts.
- With 10 unanswerable questions, each one moves refusal recall by 10 points. Treat these rates as rough.
