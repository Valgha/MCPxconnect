"""Approximate per-order transaction costs."""

from __future__ import annotations

from ..config import CostConfig


def order_charges(turnover: float, costs: CostConfig) -> float:
    """Brokerage (min of flat cap and % of turnover) plus approximate statutory charges."""
    brokerage = min(costs.brokerage_per_order, turnover * costs.brokerage_pct / 100)
    statutory = turnover * costs.statutory_pct / 100
    return round(brokerage + statutory, 2)
