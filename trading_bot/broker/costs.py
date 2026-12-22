"""Per-segment transaction costs (Indian markets, NSE).

Default rates follow the NSE / SEBI schedule; F&O STT is the Finance Act 2026 rate in force since
1 Apr 2026 (futures 0.05%, options 0.15% on the sell side; NSE circular FATAX73524). Rates and Angel One
brokerage change from time to time — verify against your own contract notes and override
any value via `costs.overrides` in settings.yaml.

Segments:
  EQ_INTRADAY  equity, intraday (MIS)
  EQ_DELIVERY  equity, delivery (CNC)
  FUT          futures (turnover = price x qty)
  OPT          options (turnover = premium x qty)
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from ..config import CostConfig
from ..models import Side

# All values are percentages of turnover. brokerage_pct=None -> flat brokerage_per_order only.
@dataclass(frozen=True)
class SegmentRates:
    stt_buy_pct: float
    stt_sell_pct: float
    exchange_pct: float
    stamp_buy_pct: float
    brokerage_pct: float | None


DEFAULT_RATES: dict[str, SegmentRates] = {
    "EQ_INTRADAY": SegmentRates(0.0, 0.025, 0.00297, 0.003, brokerage_pct=0.03),
    "EQ_DELIVERY": SegmentRates(0.1, 0.1, 0.00297, 0.015, brokerage_pct=0.1),
    "FUT": SegmentRates(0.0, 0.05, 0.00173, 0.002, brokerage_pct=None),
    "OPT": SegmentRates(0.0, 0.15, 0.03503, 0.003, brokerage_pct=None),
}


@dataclass(frozen=True)
class Charges:
    brokerage: float
    stt: float
    exchange: float
    sebi: float
    stamp: float
    gst: float

    @property
    def total(self) -> float:
        return round(self.brokerage + self.stt + self.exchange + self.sebi + self.stamp + self.gst, 2)


def segment_key(instrument_segment: str, product: str) -> str:
    if instrument_segment in ("FUT", "OPT"):
        return instrument_segment
    return "EQ_DELIVERY" if product == "DELIVERY" else "EQ_INTRADAY"


def rates_for(key: str, costs: CostConfig) -> SegmentRates:
    base = DEFAULT_RATES[key]
    override = costs.overrides.get(key) if costs.overrides else None
    return replace(base, **override) if override else base


def order_charges(turnover: float, side: Side, key: str, costs: CostConfig) -> Charges:
    r = rates_for(key, costs)
    m = costs.multiplier
    brokerage = costs.brokerage_per_order
    if r.brokerage_pct is not None:
        brokerage = min(brokerage, turnover * r.brokerage_pct / 100)
    stt_pct = r.stt_buy_pct if side is Side.BUY else r.stt_sell_pct
    stt = turnover * stt_pct / 100
    exchange = turnover * r.exchange_pct / 100
    sebi = turnover * costs.sebi_per_crore / 1e7
    stamp = turnover * r.stamp_buy_pct / 100 if side is Side.BUY else 0.0
    gst = (brokerage + exchange + sebi) * costs.gst_pct / 100
    return Charges(*(round(x * m, 4) for x in (brokerage, stt, exchange, sebi, stamp, gst)))


def order_charges_array(turnover: np.ndarray, side: Side, key: str, costs: CostConfig) -> np.ndarray:
    """order_charges(...).total for many orders at once (backtests with millions of trades)."""
    r = rates_for(key, costs)
    turnover = np.asarray(turnover, float)
    brokerage = np.full(len(turnover), float(costs.brokerage_per_order))
    if r.brokerage_pct is not None:
        brokerage = np.minimum(brokerage, turnover * r.brokerage_pct / 100)
    stt = turnover * (r.stt_buy_pct if side is Side.BUY else r.stt_sell_pct) / 100
    exchange = turnover * r.exchange_pct / 100
    sebi = turnover * costs.sebi_per_crore / 1e7
    stamp = turnover * r.stamp_buy_pct / 100 if side is Side.BUY else 0.0
    gst = (brokerage + exchange + sebi) * costs.gst_pct / 100
    return np.round((brokerage + stt + exchange + sebi + stamp + gst) * costs.multiplier, 2)


def round_trip_cost_per_unit(price: float, qty: int, key: str, costs: CostConfig) -> float:
    """Charges for a buy + sell of `qty` at `price`, plus slippage on both fills, per unit
    (i.e. in price points: the move a trade needs just to break even)."""
    qty = max(1, qty)
    turnover = price * qty
    charges = (order_charges(turnover, Side.BUY, key, costs).total
               + order_charges(turnover, Side.SELL, key, costs).total)
    return charges / qty + 2 * price * costs.slippage_pct / 100


def round_trip_breakeven_pct(price: float, qty: int, key: str, costs: CostConfig) -> float:
    """Price move (% of entry) needed just to cover charges on a buy+sell, excluding slippage."""
    turnover = price * qty
    if turnover <= 0:
        return 0.0
    total = (order_charges(turnover, Side.BUY, key, costs).total
             + order_charges(turnover, Side.SELL, key, costs).total)
    return total / turnover * 100
