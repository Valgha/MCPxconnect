"""Run a strategy over historical candles through the real engine + MockBroker."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from ..broker.mock import MockBroker
from ..config import Settings
from ..execution.engine import TradingEngine
from ..models import Instrument, Trade
from ..risk.kill_switch import KillSwitch
from ..risk.manager import RiskManager
from ..storage.journal import Journal
from ..strategies.base import Strategy


@dataclass
class BacktestResult:
    trades: list[Trade]
    equity: pd.Series
    capital: float
    metrics: dict = field(default_factory=dict)

    def trades_frame(self) -> pd.DataFrame:
        return trades_to_frame(self.trades)

    def daily_pnl(self) -> pd.Series:
        return daily_pnl(self.trades)

    def monthly_pnl(self) -> pd.Series:
        d = self.daily_pnl()
        if d.empty:
            return d
        return d.groupby(d.index.to_period("M")).sum().rename("net_pnl")

    def save(self, out_dir: str | Path) -> Path:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        self.trades_frame().to_csv(out / "trades.csv", index=False)
        self.equity.to_csv(out / "equity.csv", header=["equity"], index_label="timestamp")
        self.daily_pnl().to_csv(out / "daily_pnl.csv", header=["net_pnl"], index_label="day")
        return out


def trades_to_frame(trades: list[Trade]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "symbol": t.symbol,
                "direction": t.direction,
                "quantity": t.quantity,
                "entry_time": t.entry_time,
                "entry_price": t.entry_price,
                "exit_time": t.exit_time,
                "exit_price": t.exit_price,
                "exit_reason": t.exit_reason,
                "hold_seconds": (t.exit_time - t.entry_time).total_seconds(),
                "gross_pnl": round(t.gross_pnl, 2),
                "charges": t.charges,
                "net_pnl": round(t.net_pnl, 2),
            }
            for t in trades
        ]
    )


def daily_pnl(trades: list[Trade]) -> pd.Series:
    if not trades:
        return pd.Series(dtype=float, name="net_pnl")
    s = pd.Series(
        [t.net_pnl for t in trades],
        index=pd.DatetimeIndex([pd.Timestamp(t.exit_time).normalize() for t in trades]),
    )
    return s.groupby(level=0).sum().rename("net_pnl")


def compute_metrics(trades: list[Trade], equity: pd.Series, capital: float) -> dict:
    net = [t.net_pnl for t in trades]
    wins = [p for p in net if p > 0]
    losses = [p for p in net if p <= 0]
    gross_profit = sum(wins)
    gross_loss = -sum(losses)
    if gross_loss > 0:
        profit_factor = gross_profit / gross_loss
    else:
        profit_factor = math.inf if gross_profit > 0 else 0.0

    if equity.empty:
        max_dd = max_dd_pct = 0.0
    else:
        peak = equity.cummax()
        dd = equity - peak
        max_dd = float(dd.min())
        max_dd_pct = float((dd / peak).min() * 100)

    total = sum(net)
    total_gross = sum(t.gross_pnl for t in trades)
    total_charges = sum(t.charges for t in trades)
    exit_reasons: dict[str, int] = {}
    for t in trades:
        key = t.exit_reason.split(":")[0]
        exit_reasons[key] = exit_reasons.get(key, 0) + 1

    holds = [(t.exit_time - t.entry_time).total_seconds() for t in trades]
    breakevens = [t.charges / (t.entry_price * t.quantity) * 100 for t in trades
                  if t.entry_price * t.quantity > 0]

    days = daily_pnl(trades)
    if len(days) > 1 and days.std() > 0:
        sharpe = float(days.mean() / days.std() * math.sqrt(252))
    else:
        sharpe = 0.0

    return {
        "trades": len(trades),
        "net_pnl": round(total, 2),
        "gross_pnl": round(total_gross, 2),
        "total_charges": round(total_charges, 2),
        "charges_pct_of_gross": round(total_charges / total_gross * 100, 1) if total_gross > 0 else None,
        "return_pct": round(total / capital * 100, 2),
        "win_rate_pct": round(len(wins) / len(trades) * 100, 1) if trades else 0.0,
        "expectancy": round(total / len(trades), 2) if trades else 0.0,
        "avg_win": round(gross_profit / len(wins), 2) if wins else 0.0,
        "avg_loss": round(-gross_loss / len(losses), 2) if losses else 0.0,
        "profit_factor": round(profit_factor, 2) if math.isfinite(profit_factor) else profit_factor,
        "max_drawdown": round(max_dd, 2),
        "max_drawdown_pct": round(max_dd_pct, 2),
        "avg_hold_minutes": round(sum(holds) / len(holds) / 60, 1) if holds else 0.0,
        "avg_breakeven_move_pct": round(sum(breakevens) / len(breakevens), 4) if breakevens else 0.0,
        "trading_days": int(len(days)),
        "profitable_days_pct": round(float((days > 0).mean() * 100), 1) if len(days) else 0.0,
        "best_day": round(float(days.max()), 2) if len(days) else 0.0,
        "worst_day": round(float(days.min()), 2) if len(days) else 0.0,
        "sharpe_daily_annualized": round(sharpe, 2),
        "exit_reasons": exit_reasons,
    }


def run_backtest(
    candles: pd.DataFrame,
    strategy: Strategy,
    settings: Settings,
    instrument: Instrument | None = None,
    journal: Journal | None = None,
) -> BacktestResult:
    if candles.empty:
        raise ValueError("No candles to backtest")
    instrument = instrument or Instrument(symbol="SYNTH", token="0", exchange=settings.exchange)

    broker = MockBroker(settings.costs)
    risk = RiskManager(settings.risk, settings.capital, KillSwitch(path=None))
    engine = TradingEngine(broker, strategy, risk, settings, instrument, journal=journal)

    prepared = strategy.prepare(candles.sort_index())
    warmup = strategy.warmup
    days = prepared.index.normalize()
    last_of_day = list(days[1:] != days[:-1]) + [False]   # final candle -> engine.finish()
    for i, (ts, bar) in enumerate(prepared.iterrows()):
        engine.on_bar(ts.to_pydatetime(), bar, signals_enabled=i >= warmup)
        if last_of_day[i]:
            engine.end_of_day(ts.to_pydatetime(), float(bar["close"]))

    last_ts = prepared.index[-1].to_pydatetime()
    engine.finish(last_ts, float(prepared["close"].iloc[-1]))

    equity = pd.Series(
        [v for _, v in engine.equity_curve],
        index=pd.DatetimeIndex([t for t, _ in engine.equity_curve]),
        name="equity",
    )
    if engine.trades and engine.trades[-1].exit_reason == "end_of_data":
        equity.iloc[-1] = settings.capital + engine.realized_pnl

    result = BacktestResult(engine.trades, equity, settings.capital)
    result.metrics = compute_metrics(engine.trades, equity, settings.capital)
    return result
