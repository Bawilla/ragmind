"""Groq on-demand prices, USD per 1M tokens (input, output).

Source: Groq model pages, checked 2026-12-02:
  https://console.groq.com/docs/model/openai/gpt-oss-20b   ($0.17 in / $0.36 out)
  https://console.groq.com/docs/model/openai/gpt-oss-120b  ($0.33 in / $0.71 out)
Cached-input discounts are ignored (we don't use prompt caching). Results files
record the cost computed at run time, so update this table when prices change.
The live demo runs on Groq's free tier, so these are what the queries *would*
cost on the paid tier.
"""

from __future__ import annotations

PRICES_PER_M: dict[str, tuple[float, float]] = {
    "openai/gpt-oss-20b": (0.17, 0.36),
    "openai/gpt-oss-120b": (0.33, 0.71),
}


def cost_usd(by_model: dict[str, tuple[int, int]]) -> float:
    """Cost of a request from its per-model (input_tokens, output_tokens)."""
    total = 0.0
    for model, (tin, tout) in by_model.items():
        pin, pout = PRICES_PER_M.get(model, (0.0, 0.0))
        total += tin / 1e6 * pin + tout / 1e6 * pout
    return total
