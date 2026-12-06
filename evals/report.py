"""Render evals/results/*.json into evals/RESULTS.md.

    python evals/report.py                       # latest result per config
    python evals/report.py --ablation baseline chunk_400 chunk_1200 hybrid ...

The ablation table compares each config against a reference on the questions
both runs share, with a paired bootstrap CI of the per-question difference.
By default each row is compared to the row above it ("previous best" when the
rows are listed in the order they were adopted); --vs-baseline compares every
row to the first.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evals.stats import paired_bootstrap_diff  # noqa: E402

RESULTS = ROOT / "evals" / "results"
OUT = ROOT / "evals" / "RESULTS.md"

RETRIEVAL = ["recall@1", "recall@3", "recall@5", "mrr", "ndcg@5"]
GENERATION = ["faithfulness", "answer_relevancy"]
GROUNDING = ["refusal_rate_unanswerable", "refusal_rate_answerable", "cited_answer_rate"]
GROUNDING_LABELS = ["refused (unanswerable)", "refused (answerable)", "answers with citations"]


def load_results() -> list[dict[str, Any]]:
    out = []
    for p in sorted(RESULTS.glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        if "mode" not in d:  # not a run_eval.py result (e.g. a probe's data file)
            continue
        d["_file"] = p.name
        out.append(d)
    return out


def latest_per_config(
    results: list[dict[str, Any]], mode: str | None = None
) -> dict[str, dict[str, Any]]:
    by: dict[str, dict[str, Any]] = {}
    for r in sorted(results, key=lambda r: (r["date"], r["_file"])):
        if mode and r["mode"] != mode:
            continue
        by[r["config"]] = r
    return by


def fmt(s: dict[str, Any] | None, digits: int = 3) -> str:
    if not s or s.get("n", 0) == 0:
        return "—"
    return f"{s['mean']:.{digits}f} [{s['ci_low']:.{digits}f}, {s['ci_high']:.{digits}f}]"


def per_question(r: dict[str, Any], metric: str) -> dict[str, float]:
    # Answerable questions only, as in run_eval.py's metrics: adversarial and
    # paraphrase-probe items can be flagged answerable but aren't scored there.
    return {
        row["id"]: float(row[metric])
        for row in r["rows"]
        if row.get("answerable")
        and row.get("type") not in {"adversarial", "paraphrase"}
        and row.get(metric) is not None
    }


def diff_cell(ref: dict[str, Any], cur: dict[str, Any], metric: str) -> str:
    a, b = per_question(ref, metric), per_question(cur, metric)
    ids = sorted(set(a) & set(b))
    if not ids:
        return "—"
    d, lo, hi = paired_bootstrap_diff([a[i] for i in ids], [b[i] for i in ids])
    star = "*" if (lo > 0 or hi < 0) else ""
    return f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]{star}"


def golden_note(r: dict[str, Any]) -> str:
    g = r["golden"]
    status = (
        "verified items only"
        if g["verified_only"]
        else f"**draft golden set, {g['n_verified']}/{g['n_items']} items hand-verified**"
    )
    return (
        f"{g['n_answerable']} answerable + {g['n_unanswerable']} unanswerable questions ({status})"
    )


def main_table(by: dict[str, dict[str, Any]], order: list[str]) -> list[str]:
    lines = [
        "| Config | "
        + " | ".join(RETRIEVAL + GENERATION + GROUNDING_LABELS)
        + " | p50 / p95 latency | tokens in / out | cost/query |",
        "|---|" + "---|" * (len(RETRIEVAL) + len(GENERATION) + len(GROUNDING)) + "---|---|---|",
    ]
    for name in order:
        r = by[name]
        s = r["summary"]
        lat = (
            f"{s['latency_ms_p50'] / 1000:.1f} s / {s['latency_ms_p95'] / 1000:.1f} s"
            if "latency_ms_p50" in s
            else "—"
        )
        tok = (
            f"{s['tokens_in']['mean']:.0f} / {s['tokens_out']['mean']:.0f}"
            if "tokens_in" in s
            else "—"
        )
        cost = f"${s['cost_usd']['mean'] * 1000:.3f} / 1k" if "cost_usd" in s else "—"
        cells = [fmt(s.get(m)) for m in RETRIEVAL + GENERATION]
        cells += [fmt(s.get(m), 2) for m in GROUNDING]
        lines.append(f"| `{name}` | " + " | ".join(cells) + f" | {lat} | {tok} | {cost} |")
    return lines


def ablation_table(by: dict[str, dict[str, Any]], order: list[str], vs_baseline: bool) -> list[str]:
    metrics = ["recall@5", "mrr", "ndcg@5", "faithfulness"]
    lines = [
        "| Config | vs | " + " | ".join(f"Δ {m}" for m in metrics) + " |",
        "|---|---|" + "---|" * len(metrics),
    ]
    for i, name in enumerate(order):
        if i == 0:
            lines.append(f"| `{name}` | — | " + " | ".join("(reference)" for _ in metrics) + " |")
            continue
        ref_name = order[0] if vs_baseline else order[i - 1]
        ref, cur = by[ref_name], by[name]
        lines.append(
            f"| `{name}` | `{ref_name}` | "
            + " | ".join(diff_cell(ref, cur, m) for m in metrics)
            + " |"
        )
    return lines


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="*", default=None, help="main table rows (default: all)")
    ap.add_argument("--ablation", nargs="*", default=None, help="ablation rows, in order")
    ap.add_argument("--vs-baseline", action="store_true")
    ap.add_argument("--retrieval-results", action="store_true", help="use retrieval-only runs")
    args = ap.parse_args()

    results = load_results()
    if not results:
        print("No results yet.")
        return 1
    full = latest_per_config(results, "full")
    retr = latest_per_config(results, "retrieval-only")
    # retrieval numbers are identical in both modes; prefer full runs when present
    by = {**retr, **full}
    order = args.configs or sorted(by)

    first = by[order[0]]
    lines = [
        "# Evaluation results",
        "",
        "Generated by `python evals/report.py` from the JSON files in `evals/results/`. Every number",
        "below comes from one of those files. Brackets are 95% bootstrap CIs over questions",
        "(2,000 resamples).",
        "",
        f"Golden set: {golden_note(first)}. Retrieval metrics use the answerable questions; a hit is a",
        "retrieved chunk from a gold (file, page). Faithfulness and answer relevancy are Ragas",
        f"scores from an LLM judge (`{first.get('judge_model') or 'n/a'}`).",
        "",
        "## Results",
        "",
        *main_table(by, order),
        "",
        "Source files: " + ", ".join(f"`{by[n]['_file']}`" for n in order),
    ]
    if args.ablation:
        abl = [n for n in args.ablation if n in by]
        lines += [
            "",
            "## Ablation",
            "",
            "Paired bootstrap over the questions both runs share: Δ = row − reference, with its 95% CI.",
            "`*` marks a CI that excludes zero.",
            "",
            *ablation_table(by, abl, args.vs_baseline),
        ]
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
