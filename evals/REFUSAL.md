# Refusal threshold sweep

Source: `2026-12-02_hybrid_rerank_800_retrieval.json` (config `hybrid_rerank_800`, 54 answerable + 10 unanswerable questions, **draft golden set, not yet hand-verified**).

The gate refuses when the best retrieval score is below the threshold. Score = sigmoid of the cross-encoder logit.

Rule: highest refusal recall with at most 5% of answerable questions refused.
**Chosen threshold: 0.6747 (shipped as `REFUSAL_THRESHOLD=0.67`)** — refuses 80% of unanswerable questions and 4% of answerable ones (precision 80%).

| threshold | refusal recall (unanswerable) | refusal precision | false refusals (answerable) |
|---|---|---|---|
| 0.0000 | 0% | — | 0% |
| 0.0013 | 10% | 100% | 0% |
| 0.0761 | 20% | 100% | 0% |
| 0.1011 | 30% | 100% | 0% |
| 0.1260 | 40% | 100% | 0% |
| 0.4502 | 50% | 100% | 0% |
| 0.5749 | 60% | 86% | 2% |
| 0.6747 **←** | 80% | 80% | 4% |
| 0.7994 | 80% | 73% | 6% |
| 0.8742 | 80% | 62% | 9% |
| 0.9241 | 80% | 50% | 15% |
| 0.9491 | 90% | 41% | 24% |
| 0.9740 | 90% | 30% | 39% |
| 0.9989 | 100% | 16% | 96% |

Notes:
- On this set any threshold between 0.661 (the highest-scoring refused unanswerable question) and 0.791 (the next answerable question) gives the same outcome, so the shipped value is rounded to 0.67.
- The two answerable questions refused at 0.67 are `survey-04` (0.656) and `survey-08` (0.573). Both ask about specific wording in the Gao et al. survey.
- The two unanswerable questions that pass the gate are `unans-05` (Self-RAG on MMLU-Pro, 0.992) and `unans-10` (GPT-4o and "lost in the middle", 0.941). They sit very close to text the papers do cover, so after the gate the answer prompt's instruction to say when the sources don't cover something has to catch them. That behaviour needs the full (LLM) eval to measure.
- With 10 unanswerable questions, each one moves refusal recall by 10 points. Treat these rates as rough.
