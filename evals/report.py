"""Render evals/results/*.json into evals/RESULTS.md.

    python evals/report.py                       # default rows and ablation
    python evals/report.py --configs a b --ablation a b   # pick your own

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

# Row order for `python evals/report.py` with no arguments (what `make eval` runs):
# the original config first, then roughly the order the ideas were tried.
DEFAULT_ORDER = [
    "baseline",
    "chunk_400",
    "chunk_1200",
    "section_800",
    "hybrid_400",
    "hybrid_800",
    "rerank_400",
    "rerank_800",
    "hybrid_rerank_400",
    "hybrid_rerank_section",
    "hybrid_rerank_800",
]
# Each step is compared with the one before it.
DEFAULT_ABLATION = ["baseline", "chunk_400", "hybrid_400", "hybrid_rerank_400", "hybrid_rerank_800"]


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


def fmt(s: dict[str, Any] | None, digits: int = 2) -> str:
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


def retrieval_table(by: dict[str, dict[str, Any]], order: list[str]) -> list[str]:
    lines = [
        "| Config | " + " | ".join(RETRIEVAL) + " |",
        "|---|" + "---|" * len(RETRIEVAL),
    ]
    for name in order:
        s = by[name]["summary"]
        lines.append(f"| `{name}` | " + " | ".join(fmt(s.get(m)) for m in RETRIEVAL) + " |")
    return lines


def generation_table(by: dict[str, dict[str, Any]], order: list[str]) -> list[str]:
    """Only configs that have a full (generation) run; retrieval-only runs have no row here."""
    names = [n for n in order if by[n]["mode"] == "full"]
    if not names:
        return ["No generation runs yet."]
    lines = [
        "| Config | "
        + " | ".join(GENERATION + GROUNDING_LABELS)
        + " | p50 / p95 latency | tokens in / out | cost per 1k questions |",
        "|---|" + "---|" * (len(GENERATION) + len(GROUNDING)) + "---|---|---|",
    ]
    for name in names:
        s = by[name]["summary"]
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
        cost = f"${s['cost_usd']['mean'] * 1000:.2f}" if "cost_usd" in s else "—"
        cells = [fmt(s.get(m)) for m in GENERATION + GROUNDING]
        lines.append(f"| `{name}` | " + " | ".join(cells) + f" | {lat} | {tok} | {cost} |")
    return lines


def ablation_table(by: dict[str, dict[str, Any]], order: list[str], vs_baseline: bool) -> list[str]:
    metrics = ["recall@5", "mrr", "ndcg@5"]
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
    order = args.configs or [n for n in DEFAULT_ORDER if n in by] + sorted(
        n for n in by if n not in DEFAULT_ORDER
    )
    ablation = DEFAULT_ABLATION if args.ablation is None else args.ablation

    first = by[order[0]]
    lines = [
        "# Evaluation results",
        "",
        "Generated by `python evals/report.py` from the JSON files in `evals/results/`.",
        "Brackets are 95% bootstrap CIs over questions (2,000 resamples).",
        "",
        f"Golden set: {golden_note(first)}. A retrieval hit is a chunk from a gold (file, page).",
        "",
        "## Retrieval",
        "",
        *retrieval_table(by, order),
        "",
        "## Generation",
        "",
        "Ragas faithfulness and answer relevancy, judged by "
        f"`{first.get('judge_model') or 'n/a'}`. A full run uses most of a day of Groq's",
        "free-tier quota, so only some configs have one.",
        "",
        *generation_table(by, order),
        "",
        "Source files: " + ", ".join(f"`{by[n]['_file']}`" for n in order),
    ]
    abl = [n for n in ablation if n in by]
    if len(abl) > 1:
        lines += [
            "",
            "## Ablation",
            "",
            "Each row against the reference, on the questions both runs share (paired bootstrap).",
            "`*` marks a CI that excludes zero. Deltas keep 3 decimals so a bound just above zero shows.",
            "",
            *ablation_table(by, abl, args.vs_baseline),
        ]
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
