"""Re-export of the price table used at runtime (src/rag/pricing.py)."""

from rag.pricing import PRICES_PER_M, cost_usd

__all__ = ["PRICES_PER_M", "cost_usd"]
