# Pipeline traces for five questions, before and after the scope check

Real Groq calls (`openai/gpt-oss-20b`), the shipped retriever and index, web fallback on.
Grading is an LLM call, so the grade counts (and with them the web-search decision) vary
from run to run for the same question; compare the trace structure, not the counts.

## Before (`main`, `0aa5d28`, 2026-12-19)

```
##### 'How does Self-RAG decide when to retrieve?'
  TRACE: Retrieving chunks for: 'How does Self-RAG decide when to retrieve?'
  TRACE: Retrieved 5 chunks
  TRACE: Grading 5 chunks...
  TRACE: Searching web (DuckDuckGo)...
  TRACE: Got 3 web results
  TRACE: Generating answer...
  BADGES: refused=False tool=both grades={'relevant': 3, 'irrelevant': 1, 'ambiguous': 1} latency=3.2s llm_calls=2 top_score=0.9990875931998318
  ANSWER: Self‑RAG decides when to retrieve by letting a single language model generate special “reflection tokens” that indicate whether retrieval is needed. During gene

##### 'What problem does Corrective RAG solve?'
  TRACE: Retrieving chunks for: 'What problem does Corrective RAG solve?'
  TRACE: Retrieved 5 chunks
  TRACE: Grading 5 chunks...
  TRACE: Searching web (DuckDuckGo)...
  TRACE: Got 3 web results
  TRACE: Generating answer...
  BADGES: refused=False tool=both grades={'relevant': 2, 'irrelevant': 3, 'ambiguous': 0} latency=2.4s llm_calls=2 top_score=0.9447261238587312
  ANSWER: Corrective Retrieval‑Augmented Generation (CRAG) addresses the problem that standard Retrieval‑Augmented Generation (RAG) systems can produce inaccurate or misl

##### 'What is the lost in the middle effect?'
  TRACE: Retrieving chunks for: 'What is the lost in the middle effect?'
  TRACE: Retrieved 5 chunks
  TRACE: Grading 5 chunks...
  TRACE: Generating answer...
  BADGES: refused=False tool=retrieval grades={'relevant': 5, 'irrelevant': 0, 'ambiguous': 0} latency=1.0s llm_calls=2 top_score=0.8826423775233576
  ANSWER: The “lost‑in‑the‑middle” effect refers to the observation that large language models (LLMs) tend to perform poorly when the relevant information in a long input

##### 'What is wrong today '
  TRACE: Retrieving chunks for: 'What is wrong today '
  TRACE: Retrieved 5 chunks
  TRACE: Best match scores 0.00 (< 0.7) — rephrasing the question once before giving up...
  TRACE: Query rewritten to: 'What is wrong today '
  TRACE: Retrieving chunks for: 'What is wrong today '
  TRACE: Retrieved 5 chunks
  TRACE: Best match scores 0.00 (< 0.7) — not covered by the indexed papers
  BADGES: refused=True tool=retrieval grades={'relevant': 0, 'irrelevant': 0, 'ambiguous': 0} latency=0.5s llm_calls=1 top_score=0.0007996853536012313
  ANSWER: I can't answer that from the indexed papers: none of the retrieved passages covers it. RagMIND only knows the five papers listed on the demo page.

##### 'best pizza in Berlin'
  TRACE: Retrieving chunks for: 'best pizza in Berlin'
  TRACE: Retrieved 5 chunks
  TRACE: Best match scores 0.00 (< 0.7) — rephrasing the question once before giving up...
  TRACE: Query rewritten to: 'optimal pizza selection in Berlin'
  TRACE: Retrieving chunks for: 'optimal pizza selection in Berlin'
  TRACE: Retrieved 5 chunks
  TRACE: Best match scores 0.00 (< 0.7) — not covered by the indexed papers
  BADGES: refused=True tool=retrieval grades={'relevant': 0, 'irrelevant': 0, 'ambiguous': 0} latency=0.9s llm_calls=1 top_score=1.620630241915467e-05
  ANSWER: I can't answer that from the indexed papers: none of the retrieved passages covers it. RagMIND only knows the five papers listed on the demo page.
```

## After (`fix/scoring-and-routing`, 2026-12-23)

```
##### 'How does Self-RAG decide when to retrieve?'
  1. Retrieving chunks for: 'How does Self-RAG decide when to retrieve?'
  2. Retrieved 5 chunks
  3. Best match scores 0.999 (reranker) ≥ 0.7 — grading chunks
  4. Grading 5 chunks...
  5. Chunk 1 [self_rag.pdf]: RELEVANT
  6. Chunk 2 [rag_survey.pdf]: RELEVANT
  7. Chunk 3 [corrective_rag.pdf]: RELEVANT
  8. Chunk 4 [corrective_rag.pdf]: RELEVANT
  9. Chunk 5 [corrective_rag.pdf]: AMBIGUOUS
  10. 4 relevant · 1 ambiguous · 0 irrelevant → answering from the papers
  11. Generating answer...
  BADGES: refused=False off_topic=False tool=retrieval graded=True grades={'relevant': 4, 'irrelevant': 0, 'ambiguous': 1} latency_s=1.3 llm_calls=2 error=
  ANSWER: 'Self‑RAG decides whether to retrieve by first evaluating the probability of the next generated token(s). If the probability falls below a predefined threshold, '

##### 'What problem does Corrective RAG solve?'
  1. Retrieving chunks for: 'What problem does Corrective RAG solve?'
  2. Retrieved 5 chunks
  3. Best match scores 0.945 (reranker) ≥ 0.7 — grading chunks
  4. Grading 5 chunks...
  5. Chunk 1 [rag_survey.pdf]: IRRELEVANT
  6. Chunk 2 [corrective_rag.pdf]: RELEVANT
  7. Chunk 3 [rag_survey.pdf]: IRRELEVANT
  8. Chunk 4 [corrective_rag.pdf]: RELEVANT
  9. Chunk 5 [rag_survey.pdf]: IRRELEVANT
  10. 2 relevant · 0 ambiguous · 3 irrelevant → web search (some chunks irrelevant)
  11. Searching web (DuckDuckGo)...
  12. Got 3 web results
  13. Generating answer...
  BADGES: refused=False off_topic=False tool=both graded=True grades={'relevant': 2, 'irrelevant': 3, 'ambiguous': 0} latency_s=4.5 llm_calls=2 error=
  ANSWER: 'Corrective Retrieval Augmented Generation (CRAG) addresses the problem that standard RAG systems can expose a language model to inaccurate or misleading retriev'

##### 'What is the lost in the middle effect?'
  1. Retrieving chunks for: 'What is the lost in the middle effect?'
  2. Retrieved 5 chunks
  3. Best match scores 0.883 (reranker) ≥ 0.7 — grading chunks
  4. Grading 5 chunks...
  5. Chunk 1 [rag_survey.pdf]: RELEVANT
  6. Chunk 2 [lost_in_the_middle.pdf]: RELEVANT
  7. Chunk 3 [rag_survey.pdf]: IRRELEVANT
  8. Chunk 4 [lost_in_the_middle.pdf]: RELEVANT
  9. Chunk 5 [lost_in_the_middle.pdf]: RELEVANT
  10. 4 relevant · 0 ambiguous · 1 irrelevant → web search (some chunks irrelevant)
  11. Searching web (DuckDuckGo)...
  12. Got 3 web results
  13. Generating answer...
  BADGES: refused=False off_topic=False tool=both graded=True grades={'relevant': 4, 'irrelevant': 1, 'ambiguous': 0} latency_s=2.0 llm_calls=2 error=
  ANSWER: 'The “lost‑in‑the‑middle” effect refers to a bias observed in large language models (LLMs) when processing long input contexts: relevant information that appears'

##### 'What is wrong today '
  1. Retrieving chunks for: 'What is wrong today'
  2. Retrieved 5 chunks
  3. Best match scores 0.0008 (reranker) < 0.7 — checking the question is about RAG research...
  4. Scope check → off-topic — not searching further
  BADGES: refused=True off_topic=True tool=none graded=False grades={'relevant': 0, 'irrelevant': 0, 'ambiguous': 0} latency_s=0.6 llm_calls=1 error=
  ANSWER: 'RagMIND only answers questions about RAG research. Try one of the example questions above.'

##### 'best pizza in Berlin'
  1. Retrieving chunks for: 'best pizza in Berlin'
  2. Retrieved 5 chunks
  3. Best match scores 1.61e-05 (reranker) < 0.7 — checking the question is about RAG research...
  4. Scope check → off-topic — not searching further
  BADGES: refused=True off_topic=True tool=none graded=False grades={'relevant': 0, 'irrelevant': 0, 'ambiguous': 0} latency_s=0.6 llm_calls=1 error=
  ANSWER: 'RagMIND only answers questions about RAG research. Try one of the example questions above.'
```
