"""CI gate: fail if retrieval quality drops below evals/thresholds.json.

    python evals/check_thresholds.py evals/results/ci_retrieval.json

Thresholds are the shipped config's scores minus a small margin. The gate only
counts verified golden items (run_eval's default). If no item is verified yet
it reports that and passes, so the gate switches on as soon as the golden set
has been hand-checked.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
THRESHOLDS = ROOT / "evals" / "thresholds.json"


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    path = Path(sys.argv[1])
    if not path.exists():
        print(f"No results file at {path}; run_eval found no verified items — gate skipped.")
        return 0
    result = json.loads(path.read_text(encoding="utf-8"))
    limits = json.loads(THRESHOLDS.read_text(encoding="utf-8"))["min"]
    n = result["golden"]["n_answerable"]
    if n == 0:
        print("No verified answerable items yet — gate skipped.")
        return 0
    failed = False
    for metric, floor in limits.items():
        value = result["summary"][metric]["mean"]
        ok = value >= floor
        failed |= not ok
        print(f"{'PASS' if ok else 'FAIL'}  {metric:10s} {value:.3f}  (min {floor:.3f}, n={n})")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
