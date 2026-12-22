"""Day-by-day simulation of the bot's intraday model on NIFTY / SENSEX futures and options.

What is real and what is modelled:
  * Signals, entries, exits, stop-loss/target and square-off come from the real engine run
    on 5-minute INDEX candles (free data).
  * Futures P&L = index points x lot size (futures basis ignored — it barely moves intraday).
  * Option prices are NOT market prices: they are Black-Scholes estimates for the at-the-money
    weekly option, using India VIX as implied volatility. Real premiums, skew and bid/ask
    differ, especially near expiry. Use this to understand the model, not as exact P&L.

Instruments: long signal -> buy ATM CE, short signal -> buy ATM PE (option BUYING only).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from datetime import date, datetime, time, timedelta
from pathlib import Path

import pandas as pd

from ..backtest.runner import run_backtest
from ..broker.costs import order_charges
from ..config import CostConfig, RiskConfig, Settings
from ..models import Instrument, Side
from ..strategies.registry import create_strategy


@dataclass(frozen=True)
class IndexSpec:
    name: str
    lot: int
    strike_step: int
    expiry_weekday: int      # 0=Mon ... 4=Fri


# Lot sizes and expiry days change from time to time — verify against the exchange circulars.
NIFTY = IndexSpec("NIFTY", lot=65, strike_step=50, expiry_weekday=1)     # NSE weekly expiry: Tuesday
SENSEX = IndexSpec("SENSEX", lot=20, strike_step=100, expiry_weekday=3)  # BSE weekly expiry: Thursday
RISK_FREE = 0.065
OPTION_SLIPPAGE_PCT = 0.5      # per fill, % of premium (bid/ask + impact)
FUT_SLIPPAGE_PCT = 0.02        # per fill, % of price


def _ncdf(x: float) -> float:
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def bs_price(spot: float, strike: float, t_years: float, vol: float, call: bool, r: float = RISK_FREE) -> float:
    t = max(t_years, 5 / (365 * 24 * 60))          # floor at 5 minutes
    vol = max(vol, 0.01)
    d1 = (math.log(spot / strike) + (r + vol * vol / 2) * t) / (vol * math.sqrt(t))
    d2 = d1 - vol * math.sqrt(t)
    if call:
        return spot * _ncdf(d1) - strike * math.exp(-r * t) * _ncdf(d2)
    return strike * math.exp(-r * t) * _ncdf(-d2) - spot * _ncdf(-d1)


def expiry_for(d: date, spec: IndexSpec, trading_days: set[date], last_day: date | None = None) -> date:
    """Next weekly expiry on/after d; a holiday expiry moves to the previous trading day."""
    e = d + timedelta(days=(spec.expiry_weekday - d.weekday()) % 7)
    if not trading_days or e > (last_day or max(trading_days)):
        return e                      # beyond our data: can't know about holidays, keep schedule
    probe = e
    while probe not in trading_days and probe > d:
        probe -= timedelta(days=1)
    return probe if probe in trading_days else e


def load_5m(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, index_col="timestamp", parse_dates=True)


def signal_trades(candles: pd.DataFrame, settings: Settings, spec: IndexSpec) -> pd.DataFrame:
    """Run the configured strategy through the real engine, cost-free, to get trade timing."""
    s = replace(settings, product="INTRADAY", capital=1e12,
                risk=RiskConfig(risk_per_trade_pct=1.0, max_daily_loss=1e15,
                                max_trades_per_day=settings.risk.max_trades_per_day,
                                max_open_positions=1, max_position_value_pct=100),
                costs=CostConfig(brokerage_per_order=0, slippage_pct=0, multiplier=0))
    strat = create_strategy(settings.strategy.name, settings.strategy.params)
    res = run_backtest(candles, strat, s, Instrument(spec.name, "0", segment="FUT", tick_size=0.05))
    return res.trades_frame()


def price_trades(trades: pd.DataFrame, vix: pd.Series, spec: IndexSpec, trading_days: set[date],
                 costs: CostConfig) -> pd.DataFrame:
    rows = []
    for t in trades.itertuples():
        side = 1 if t.direction == "LONG" else -1
        lot = spec.lot
        # futures, 1 lot
        fut_slip = (t.entry_price + t.exit_price) * FUT_SLIPPAGE_PCT / 100
        fut_gross = (t.exit_price - t.entry_price) * side * lot - fut_slip * lot
        b, s_ = (Side.BUY, Side.SELL) if side > 0 else (Side.SELL, Side.BUY)
        fut_ch = (order_charges(t.entry_price * lot, b, "FUT", costs).total
                  + order_charges(t.exit_price * lot, s_, "FUT", costs).total)
        # ATM option bought, 1 lot
        entry_dt = pd.Timestamp(t.entry_time).to_pydatetime()
        exit_dt = pd.Timestamp(t.exit_time).to_pydatetime()
        exp = expiry_for(entry_dt.date(), spec, trading_days)
        exp_dt = datetime.combine(exp, time(15, 30))
        strike = round(t.entry_price / spec.strike_step) * spec.strike_step
        call = side > 0
        iv_in = float(vix.asof(pd.Timestamp(entry_dt))) / 100
        iv_out = float(vix.asof(pd.Timestamp(exit_dt))) / 100
        yr = 365 * 24 * 3600
        prem_in = bs_price(t.entry_price, strike, (exp_dt - entry_dt).total_seconds() / yr, iv_in, call)
        prem_out = bs_price(t.exit_price, strike, (exp_dt - exit_dt).total_seconds() / yr, iv_out, call)
        buy_px = prem_in * (1 + OPTION_SLIPPAGE_PCT / 100)
        sell_px = max(prem_out * (1 - OPTION_SLIPPAGE_PCT / 100), 0.05)
        opt_gross = (sell_px - buy_px) * lot
        opt_ch = (order_charges(buy_px * lot, Side.BUY, "OPT", costs).total
                  + order_charges(sell_px * lot, Side.SELL, "OPT", costs).total)
        rows.append({
            "index": spec.name, "date": entry_dt.date(), "direction": t.direction,
            "entry_time": entry_dt.strftime("%H:%M"), "exit_time": exit_dt.strftime("%H:%M"),
            "index_entry": round(t.entry_price, 2), "index_exit": round(t.exit_price, 2),
            "index_points": round((t.exit_price - t.entry_price) * side, 2), "exit_reason": t.exit_reason,
            "fut_pnl": round(fut_gross - fut_ch, 2), "fut_charges": round(fut_ch, 2),
            "fut_notional": round(t.entry_price * lot, 0),
            "option": f"{strike}{'CE' if call else 'PE'} exp {exp:%d-%b}",
            "iv_pct": round(iv_in * 100, 2),
            "premium_in": round(buy_px, 2), "premium_out": round(sell_px, 2),
            "opt_cost_1lot": round(buy_px * lot, 0),
            "opt_pnl": round(opt_gross - opt_ch, 2), "opt_charges": round(opt_ch, 2),
        })
    return pd.DataFrame(rows)


def account_path(trades: pd.DataFrame, capital: float, compounding: bool, lot: int) -> pd.DataFrame:
    """Options-buying account. Fixed = 1 lot when affordable; compounding = as many lots as
    the current balance can pay for (all-in), which is what 'increase money when we win' means."""
    bal = capital
    rows = []
    for t in trades.sort_values(["date", "entry_time"]).itertuples():
        cost_1 = t.opt_cost_1lot + t.opt_charges / 2
        lots = math.floor(bal / cost_1) if compounding else (1 if bal >= cost_1 else 0)
        pnl = t.opt_pnl * lots
        bal += pnl
        rows.append({"date": t.date, "time": t.entry_time, "lots": lots, "pnl": round(pnl, 2),
                     "balance": round(bal, 2), "skipped": lots == 0})
    return pd.DataFrame(rows)
