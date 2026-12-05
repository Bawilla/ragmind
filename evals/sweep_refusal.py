"""Choose the refusal threshold from a retrieval results file (no LLM calls).

    python evals/sweep_refusal.py evals/results/<date>_<config>_retrieval.json

The gate refuses when the best retrieval score is below the threshold. For each
candidate threshold we report, over the golden set:
  * refusal recall    — share of unanswerable questions refused (want high)
  * refusal precision — share of refusals that were unanswerable (want high)
  * false refusals    — share of answerable questions refused (want low)

Rule used to pick the default: the highest refusal recall whose false-refusal
rate on answerable questions is at most MAX_FALSE_REFUSAL; ties go to the lower
threshold (refuse less). Answerable recall matters more than catching every
out-of-scope question, because a wrong refusal hides an answer the papers have.
Writes evals/REFUSAL.md.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
MAX_FALSE_REFUSAL = 0.05
SEPARATE = {"adversarial", "paraphrase"}


def sweep(rows: list[dict[str, Any]], thresholds: list[float]) -> list[dict[str, float]]:
    # Adversarial (prompt-injection) and paraphrase-probe items are reported on their own;
    # run_eval.py leaves them out of these counts too (see SEPARATE_TYPES there).
    core = [r for r in rows if r.get("type") not in SEPARATE and r.get("top_score") is not None]
    ans = [r["top_score"] for r in core if r["answerable"]]
    una = [r["top_score"] for r in core if not r["answerable"]]
    out = []
    for t in thresholds:
        refused_ans = sum(s < t for s in ans)
        refused_una = sum(s < t for s in una)
        refused = refused_ans + refused_una
        out.append(
            {
                "threshold": t,
                "refusal_recall": refused_una / len(una) if una else float("nan"),
                "refusal_precision": refused_una / refused if refused else float("nan"),
                "false_refusal": refused_ans / len(ans) if ans else float("nan"),
                "answerable_kept": 1 - refused_ans / len(ans) if ans else float("nan"),
                "n_refused": refused,
            }
        )
    return out


def choose(points: list[dict[str, float]]) -> dict[str, float]:
    ok = [p for p in points if p["false_refusal"] <= MAX_FALSE_REFUSAL]
    if not ok:
        return points[0]
    best = max(p["refusal_recall"] for p in ok)
    return min((p for p in ok if p["refusal_recall"] == best), key=lambda p: p["threshold"])


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 1
    path = Path(sys.argv[1])
    data = json.loads(path.read_text(encoding="utf-8"))
    scores = sorted(
        r["top_score"]
        for r in data["rows"]
        if r.get("top_score") is not None and r.get("type") not in SEPARATE
    )
    lo, hi = scores[0], scores[-1]
    grid = sorted({round(lo + (hi - lo) * i / 40, 4) for i in range(41)} | {0.0})
    points = sweep(data["rows"], grid)
    pick = choose(points)

    def pct(x: float) -> str:
        return "—" if x != x else f"{x:.0%}"

    lines = [
        "# Refusal threshold sweep",
        "",
        f"Source: `{path.name}` (config `{data['config']}`, {data['golden']['n_answerable']} answerable + "
        f"{data['golden']['n_unanswerable']} unanswerable questions"
        + (
            ""
            if data["golden"]["verified_only"]
            else ", **draft golden set, not yet hand-verified**"
        )
        + ").",
        "",
        "The gate refuses when the best retrieval score is below the threshold. Score = "
        + (
            "sigmoid of the cross-encoder logit"
            if data["settings"].get("use_reranker")
            else "RRF score"
            if data["settings"].get("use_bm25")
            else "dense cosine similarity"
        )
        + ".",
        "",
        f"Rule: highest refusal recall with at most {MAX_FALSE_REFUSAL:.0%} of answerable questions refused.",
        f"**Chosen threshold: {pick['threshold']}** — refuses {pct(pick['refusal_recall'])} of unanswerable "
        f"questions and {pct(pick['false_refusal'])} of answerable ones "
        f"(precision {pct(pick['refusal_precision'])}).",
        "",
        "| threshold | refusal recall (unanswerable) | refusal precision | false refusals (answerable) |",
        "|---|---|---|---|",
    ]
    last = None
    for p in points:
        key = (p["refusal_recall"], p["false_refusal"])
        if key == last and p is not pick:
            continue  # collapse rows that change nothing
        last = key
        mark = " **←**" if p is pick else ""
        lines.append(
            f"| {p['threshold']:.4f}{mark} | {pct(p['refusal_recall'])} | "
            f"{pct(p['refusal_precision'])} | {pct(p['false_refusal'])} |"
        )
    out = ROOT / "evals" / "REFUSAL.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"chosen threshold {pick['threshold']}: {pick}")
    print(f"wrote {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
