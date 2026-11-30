"""Realistic small-account portfolio simulator for daily strategies.

Rules:
  * signal decided at day t's close -> order at day t+1's open (no look-ahead)
  * at most `max_positions` holdings, each sized at equity / max_positions
  * whole shares only — with ₹10,000 many stocks (e.g. ₹12,000/share) simply can't be bought
  * when more names qualify than free slots, the most liquid (20-day traded value) are taken
  * delivery charges per order (STT, stamp, exchange, SEBI, GST, brokerage) + DP charge per sale
    + slippage on every fill
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..broker.costs import order_charges
from ..config import CostConfig
from ..models import Side


@dataclass(frozen=True)
class PortfolioConfig:
    capital: float = 10_000.0
    max_positions: int = 3
    slippage_pct: float = 0.05       # per fill, vs open price
    dp_charge: float = 20.0          # depository charge per scrip sold (INR, incl. GST approx.)
    costs: CostConfig = field(default_factory=CostConfig)


@dataclass
class SimResult:
    equity: pd.Series
    trades: list[dict]
    open_positions: list[dict]
    metrics: dict


def _charges(turnover: float, side: Side, cfg: PortfolioConfig) -> float:
    c = order_charges(turnover, side, "EQ_DELIVERY", cfg.costs).total
    return c + (cfg.dp_charge if side is Side.SELL else 0.0)


def simulate(data: dict[str, pd.DataFrame], positions: pd.DataFrame, cfg: PortfolioConfig,
             start: pd.Timestamp | None = None, end: pd.Timestamp | None = None) -> SimResult:
    syms = [s for s in positions.columns if s in data]
    idx = positions.index
    for s in syms:
        idx = idx.union(data[s].index)
    if start is not None:
        idx = idx[idx >= start]
    if end is not None:
        idx = idx[idx < end]
    if len(idx) < 2 or not syms:
        empty = pd.Series([cfg.capital], index=idx[:1] if len(idx) else pd.DatetimeIndex([start or 0]))
        return SimResult(empty, [], [], compute_metrics(empty, [], cfg.capital))

    opens = pd.DataFrame({s: data[s]["open"] for s in syms}).reindex(idx).to_numpy()
    closes = pd.DataFrame({s: data[s]["close"] for s in syms}).reindex(idx).ffill().to_numpy()
    liq = pd.DataFrame({s: (data[s]["close"] * data[s]["volume"]).rolling(20).mean() for s in syms})
    liq = liq.reindex(idx).shift(1).fillna(0).to_numpy()
    # position decided at previous close (positions use the full history, then sliced)
    full_sig = positions[syms].reindex(positions.index.union(idx)).ffill().fillna(0)
    sig_prev = full_sig.shift(1).reindex(idx).fillna(0).to_numpy()

    slip = cfg.slippage_pct / 100
    k = cfg.max_positions
    cash = cfg.capital
    held: dict[int, dict] = {}
    trades: list[dict] = []
    equity = np.empty(len(idx))

    for i in range(len(idx)):
        o, c, sp = opens[i], closes[i], sig_prev[i]
        # exits
        for j in [j for j in held if sp[j] <= 0 and np.isfinite(o[j])]:
            h = held.pop(j)
            px = o[j] * (1 - slip)
            turnover = px * h["qty"]
            ch = _charges(turnover, Side.SELL, cfg)
            cash += turnover - ch
            trades.append({
                "symbol": syms[j], "entry_date": h["date"], "entry_price": h["price"],
                "exit_date": idx[i], "exit_price": px, "qty": h["qty"],
                "charges": round(h["charges"] + ch, 2),
                "pnl": round((px - h["price"]) * h["qty"] - h["charges"] - ch, 2),
                "hold_days": (idx[i] - h["date"]).days,
            })
        # entries
        free = k - len(held)
        if free > 0:
            cands = [j for j in np.flatnonzero(sp > 0) if j not in held and np.isfinite(o[j])]
            cands.sort(key=lambda j: -liq[i, j])
            held_value = sum(h["qty"] * (o[j] if np.isfinite(o[j]) else c[j]) for j, h in held.items())
            slot = (cash + held_value) / k
            for j in cands:
                if free == 0:
                    break
                px = o[j] * (1 + slip)
                budget = min(slot, cash)
                qty = math.floor(budget / (px * 1.002))     # leave room for charges
                if qty < 1:
                    continue
                turnover = px * qty
                ch = _charges(turnover, Side.BUY, cfg)
                if turnover + ch > cash:
                    continue
                cash -= turnover + ch
                held[j] = {"qty": qty, "price": px, "date": idx[i], "charges": ch}
                free -= 1
        equity[i] = cash + sum(h["qty"] * c[j] for j, h in held.items())

    eq = pd.Series(equity, index=idx, name="equity")
    open_pos = [{"symbol": syms[j], "qty": h["qty"], "entry_price": h["price"],
                 "entry_date": h["date"], "last_close": closes[-1][j]} for j, h in held.items()]
    return SimResult(eq, trades, open_pos, compute_metrics(eq, trades, cfg.capital))


def compute_metrics(equity: pd.Series, trades: list[dict], capital: float) -> dict:
    final = float(equity.iloc[-1])
    days = max(1, (equity.index[-1] - equity.index[0]).days)
    years = days / 365.25
    rets = equity.pct_change().dropna()
    sd = rets.std()
    sharpe = float(rets.mean() / sd * np.sqrt(252)) if sd and sd > 0 else 0.0
    downside = rets[rets < 0].std()
    sortino = float(rets.mean() / downside * np.sqrt(252)) if downside and downside > 0 else 0.0
    peak = equity.cummax()
    max_dd = float(((equity - peak) / peak).min() * 100)
    cagr = ((final / capital) ** (1 / years) - 1) * 100 if final > 0 and years > 0.1 else 0.0
    pnl = [t["pnl"] for t in trades]
    return {
        "start": str(equity.index[0].date()),
        "end": str(equity.index[-1].date()),
        "final_value": round(final, 2),
        "total_return_pct": round((final / capital - 1) * 100, 2),
        "cagr_pct": round(cagr, 2),
        "sharpe": round(sharpe, 3),
        "sortino": round(sortino, 3),
        "max_drawdown_pct": round(max_dd, 2),
        "calmar": round(cagr / abs(max_dd), 3) if max_dd < 0 else 0.0,
        "trades": len(trades),
        "trades_per_year": round(len(trades) / years, 1) if years > 0 else 0.0,
        "win_rate_pct": round(sum(p > 0 for p in pnl) / len(pnl) * 100, 1) if pnl else 0.0,
        "avg_trade_pnl": round(float(np.mean(pnl)), 2) if pnl else 0.0,
        "avg_hold_days": round(float(np.mean([t["hold_days"] for t in trades])), 1) if trades else 0.0,
        "total_charges": round(sum(t["charges"] for t in trades), 2),
        "exposure_pct": round(float((equity.diff().fillna(0) != 0).mean() * 100), 1),
        # raw daily stats for the deflated Sharpe ratio
        "_daily_sr": float(rets.mean() / sd) if sd and sd > 0 else 0.0,
        "_skew": float(rets.skew()) if len(rets) > 2 else 0.0,
        "_kurt": float(rets.kurt() + 3) if len(rets) > 3 else 3.0,
        "_n": int(len(rets)),
    }
