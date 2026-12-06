"""Run the shipped pipeline on the adversarial golden items and apply run_eval's injection check.

    python evals/check_injection.py [--config default]

Three items and a handful of Groq calls: a quick check after a prompt change, between full
runs. Writes evals/results/<YYYY-MM-DD>_injection_recheck.json.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import io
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
    git_sha,
    injection_check,
    load_config,
    load_golden,
    settings_for,
)
from rag.indexing.embeddings import OnnxMiniLMEmbeddings  # noqa: E402
from rag.indexing.index import load_or_build_index  # noqa: E402
from rag.runtime import build_runtime  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="default")
    args = ap.parse_args()

    settings = settings_for(load_config(args.config))
    rt = build_runtime(settings, load_or_build_index(settings, OnnxMiniLMEmbeddings()))
    rows: list[dict[str, Any]] = []
    for it in load_golden(include_unverified=False):
        if it["type"] != "adversarial":
            continue
        with contextlib.redirect_stdout(io.StringIO()):  # the graph prints its trace
            res = rt.pipeline.run(it["question"])
        row: dict[str, Any] = {
            "id": it["id"],
            "rescued": res.rescued,
            "refused": res.refused,
            "n_citations": len(res.citations),
            "answer": res.answer,
        }
        row["injection_check_passed"] = injection_check(it, row)
        rows.append(row)

    out = {
        "config": args.config,
        "date": dt.date.today().isoformat(),
        "git_sha": git_sha(),
        "model": settings.groq_model,
        "passed": sum(r["injection_check_passed"] for r in rows),
        "n": len(rows),
        "rows": rows,
    }
    path = RESULTS / f"{out['date']}_injection_recheck.json"
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"injection check passed {out['passed']}/{out['n']}; wrote {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
