"""Bootstrap confidence intervals (unpaired for one config, paired for a comparison)."""

from __future__ import annotations

import random
from collections.abc import Sequence

N_RESAMPLES = 2000
ALPHA = 0.05


def _percentile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return float("nan")
    pos = q * (len(sorted_vals) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else float("nan")


def bootstrap_ci(
    values: Sequence[float], n_resamples: int = N_RESAMPLES, seed: int = 0
) -> tuple[float, float, float]:
    """Mean and 95% percentile-bootstrap CI, resampling questions with replacement."""
    vals = [float(v) for v in values]
    if not vals:
        return float("nan"), float("nan"), float("nan")
    rng = random.Random(seed)
    n = len(vals)
    means = sorted(sum(vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_resamples))
    return mean(vals), _percentile(means, ALPHA / 2), _percentile(means, 1 - ALPHA / 2)


def paired_bootstrap_diff(
    a: Sequence[float], b: Sequence[float], n_resamples: int = N_RESAMPLES, seed: int = 0
) -> tuple[float, float, float]:
    """Mean of (b - a) over paired questions and its 95% bootstrap CI.

    ``a`` and ``b`` are per-question scores for the same questions, in the same
    order. A CI that excludes 0 means the difference is unlikely to be noise.
    """
    if len(a) != len(b):
        raise ValueError("paired samples must have the same length")
    diffs = [float(y) - float(x) for x, y in zip(a, b, strict=True)]
    return bootstrap_ci(diffs, n_resamples, seed)
