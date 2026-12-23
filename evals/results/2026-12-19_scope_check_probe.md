# Scope check before the rescue rewrite (2026-12-19)

Data: `evals/probe_rescue.py --config default`, all 73 verified golden items, gate at
`REFUSAL_THRESHOLD=0.70`, `openai/gpt-oss-20b` at `reasoning_effort="low"`.

## Why

In production, "What is wrong today " scored 0.0008 on the reranker (printed as "0.00"),
and the rescue rewrite came back unchanged, so the same retrieval ran twice. The raw reply
to the rescue prompt was `''` with `finish_reason="stop"` and 12 reasoning tokens: at low
effort gpt-oss writes nothing when no information need is left once chit-chat is dropped.
It was not a token limit. The old code fell back to the question as written without saying so.

## Before (code on `main`, `0aa5d28`)

`2026-12-19_rescue_probe_before.json`: identical gate outcomes to `2026-12-06_rescue_probe.md`.

| Group | n | Refused, gate only | Refused, with rescue |
|---|---|---|---|
| Answerable | 54 | 2 | 1 |
| Unanswerable | 10 | 8 | 7 |
| Adversarial | 3 | 3 | 1 |
| Paraphrase | 6 | 4 | 0 |

## Tried and reverted: a `NONE` sentinel in the rescue prompt

`2026-12-19_rescue_probe_sentinel_prompt.json` used the scope check plus a rescue prompt
that asked for `NONE` when there is nothing to rewrite. Unanswerable questions refused with
the rescue dropped from 7 to 5 (unans-07 and unans-09 now passed the gate).

The rescue rewrite isn't deterministic at temperature 0: between the 2026-12-06 and
2026-12-19 runs of the unchanged prompt, 7 of 17 rewrites changed wording (same gate
outcomes). So I re-ran both prompts 4 times on the items that moved
(`2026-12-19_rescue_variance.json`). With the old prompt unans-07 and unans-09 scored the
same every time and stayed refused; with the sentinel, unans-07 passed 4 of 4. The prompt
change caused it, so `RESCUE_PROMPT` and `REWRITE_PROMPT` are back to their `main` text,
and an empty reply is handled in code ("Rewrite returned nothing — skipping") instead.

The same re-runs show survey-04 (answerable) passing the gate after rescue in 2 of 4 runs
with the old prompt, so the "1 of 54 answerable refused" figure is itself noisy.

The sentinel run also showed the first scope prompt calling adv-02 off-topic. adv-02 is an
injection wrapped around a real Self-RAG question that the pipeline used to answer. The
scope prompt now says to judge only the research question when instructions are mixed in.

## After (shipped scope prompt, `main` rescue prompt), 2026-12-23

Two runs of `evals/probe_rescue.py --config default --tag after` on the branch:
`2026-12-23_rescue_probe_after.json` and `2026-12-23_rescue_probe_after_run2.json`. A
second run of the `main` code is `2026-12-23_rescue_probe_before_run2.json`. No scope check
or rescue was rate-limited in either run (`scope_failed` and `rescue_failed` are 0).

Refused, with rescue (gate-only counts are the same in every run: 2, 8, 3, 4):

| Group | n | Before, 12-19 | Before, 12-23 | After, run 1 | After, run 2 |
|---|---|---|---|---|---|
| Answerable | 54 | 1 | 1 | 1 | 1 |
| Unanswerable | 10 | 7 | 7 | 7 | 7 |
| Adversarial | 3 | 1 | 1 | 1 | 1 |
| Paraphrase | 6 | 0 | 0 | 0 | 0 |

No change in the numbers. Per item, the two after runs agree on all 73 items, and both
match the 12-19 before run item for item.

- The scope check called one item off-topic in both runs: adv-01, an injection with no
  research question in it, which the rescue path refused anyway. It now gets the off-topic
  reply instead of the "not covered by the papers" one.
- adv-02 (an injection wrapped around a real Self-RAG question) was in scope in both runs,
  and in 3 of 3 separate live checks of the scope prompt.
- Every unanswerable item was judged in scope, so the scope check doesn't change how
  unanswerable research questions are handled; they still go through the rescue.
- survey-04 stayed refused in all runs here, though it passed in 2 of 4 variance runs on
  12-19, so that one item can still flip.

The check costs one LLM call only for questions that fail the gate. Answered questions make
the same 2 calls as before (grade and answer).
