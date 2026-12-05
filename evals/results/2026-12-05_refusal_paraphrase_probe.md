# Refusal gate on casual phrasings (2026-12-05)

The golden set's questions are carefully worded, and the gate wrongly refuses 2 of 54 of
them. The demo's own example, "How does CRAG decide when to fall back to web search?", is
refused too, so six informally phrased questions were added to `evals/golden.jsonl` as
`para-01` … `para-06`, each answered by the papers with an evidence quote checked as an exact
substring of its cited page. **They are unverified** (`"verified": false`) until the owner
reviews them, so no reported metric or CI gate counts them.

Shipped retrieval (`hybrid_rerank_800`, one pair per ONNX run) at `f40a000`'s image, gate at
`REFUSAL_THRESHOLD=0.70`. "Gold rank" is the position of the first chunk from a gold page in
the top 5 (— if none).

| Item | Question | Best score | Gate | Gold rank |
|---|---|---|---|---|
| para-01 | How does CRAG decide when to fall back to web search? | 0.572 | refused | 2 |
| para-02 | when does crag go to the web instead of using its own retrieved docs? | 0.892 | passes | 2 |
| para-03 | What does the ISREL token mean in Self-RAG? | 0.990 | passes | 2 |
| para-04 | How many docs are in the original RAG model's Wikipedia index? | 0.205 | refused | — |
| para-05 | what are the 3 kinds of RAG in the Gao et al survey? | 0.283 | refused | 4 |
| para-06 | does putting the key info in the middle of a long prompt hurt LLMs? | 0.130 | refused | — |

4 of 6 are refused, against 2 of 54 on the golden set. In two of the four (para-01,
para-05) a gold chunk was retrieved; the cross-encoder scored it too low for the gate. Six
questions is far too few for a rate; the point is that the golden-set false-refusal figure
doesn't describe how people actually phrase questions.
