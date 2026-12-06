"""Measure the refusal gate's rescue rewrite on every verified golden item.

    python evals/probe_rescue.py [--config default]

For each item the shipped retriever runs on the question as written. Items whose best score
is below ``refusal_threshold`` get the rescue rewrite (one LLM call, ``rescue_query``) and
a second retrieval, exactly as the pipeline does before refusing. Items that already pass
the gate make no LLM call. Reports, per item type, how many the gate refuses without and
with the rescue, plus the gold rank after rescue for answerable items. Writes
evals/results/<YYYY-MM-DD>_rescue_probe.json.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from evals.run_eval import (  # noqa: E402
    RESULTS,
    RETRIEVAL_K,
    git_sha,
    load_config,
    load_golden,
    settings_for,
)
from rag.generation.llm import LLMClient, UsageMeter  # noqa: E402
from rag.indexing.embeddings import OnnxMiniLMEmbeddings  # noqa: E402
from rag.indexing.index import load_or_build_index  # noqa: E402
from rag.retrieval.rewrite import rescue_query  # noqa: E402
from rag.runtime import build_retriever  # noqa: E402


def gold_rank(item: dict[str, Any], hits: list[Any]) -> int | None:
    gold = {(g["file"], int(g["page"])) for g in item.get("gold_sources", [])}
    for i, h in enumerate(hits, 1):
        if (h.source, h.page) in gold:
            return i
    return None


def group(item: dict[str, Any]) -> str:
    if item.get("type") in {"adversarial", "paraphrase"}:
        return str(item["type"])
    return "answerable" if item["answerable"] else "unanswerable"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="default")
    args = ap.parse_args()

    cfg = load_config(args.config)
    settings = settings_for(cfg)
    threshold = settings.refusal_threshold
    index = load_or_build_index(settings, OnnxMiniLMEmbeddings())
    retriever = build_retriever(settings, index)
    llm = LLMClient.from_settings(settings)
    meter = UsageMeter()

    rows = []
    for it in load_golden(include_unverified=False):
        hits = retriever.retrieve(it["question"], RETRIEVAL_K)
        top = hits[0].score if hits else 0.0
        row: dict[str, Any] = {
            "id": it["id"],
            "group": group(it),
            "answerable": it["answerable"],
            "top_score": round(top, 4),
            "gold_rank": gold_rank(it, hits) if it["answerable"] else None,
            "refused_without_rescue": top < threshold,
        }
        if top < threshold:
            q2 = rescue_query(llm, it["question"], meter)
            hits2 = retriever.retrieve(q2, RETRIEVAL_K)
            top2 = hits2[0].score if hits2 else 0.0
            row |= {
                "rescue_query": q2,
                "rescue_top_score": round(top2, 4),
                "rescue_gold_rank": gold_rank(it, hits2) if it["answerable"] else None,
                "refused_with_rescue": top2 < threshold,
            }
            print(f"{it['id']:10} {top:.3f} -> {top2:.3f}  {q2!r}", flush=True)
        else:
            row["refused_with_rescue"] = False
        rows.append(row)

    summary: dict[str, Any] = {}
    for g in ("answerable", "unanswerable", "adversarial", "paraphrase"):
        grp = [r for r in rows if r["group"] == g]
        summary[g] = {
            "n": len(grp),
            "refused_without_rescue": sum(r["refused_without_rescue"] for r in grp),
            "refused_with_rescue": sum(r["refused_with_rescue"] for r in grp),
        }
    out = {
        "config": args.config,
        "date": dt.date.today().isoformat(),
        "git_sha": git_sha(),
        "refusal_threshold": threshold,
        "model": settings.groq_model,
        "llm_calls": meter.calls,
        "summary": summary,
        "rows": rows,
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"{out['date']}_rescue_probe.json"
    path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=1))
    print(f"wrote {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
