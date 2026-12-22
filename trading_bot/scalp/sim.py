"""Fast intraday trade simulator (one position at a time) + futures/options P&L per lot.

Timing (no look-ahead): signal on bar i's close -> entry at bar i+1's open. Exits:
stop-loss / take-profit intrabar (stop checked first; gaps fill at the open), time stop,
ATR trailing stop, and square-off at the open of the first bar at/after 15:15.
No new entries after 15:00.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd

from ..broker.costs import order_charges, order_charges_array
from ..config import CostConfig
from ..models import Side
from ..research.index_derivatives import RISK_FREE, IndexSpec, expiry_for
from .data import Bars

ENTRY_CUTOFF_MIN = 15 * 60
SQUARE_OFF_MIN = 15 * 60 + 15


@dataclass(frozen=True)
class ExitCfg:
    kind: str                    # "sl_tp" | "time" | "trail" | "pct"
    sl: float = 1.0              # ATR multiple (pct for kind="pct")
    tp: float | None = None      # ATR multiple (pct for kind="pct"); None = no target
    bars: int = 0                # time stop length (kind="time")
    reverse: bool = False        # exit (and reverse) when the opposite signal appears

    @property
    def label(self) -> str:
        if self.kind == "sl_tp":
            return f"sl{self.sl:g}_tp{self.tp:g}atr"
        if self.kind == "time":
            return f"time{self.bars}_sl{self.sl:g}atr"
        if self.kind == "trail":
            return f"trail{self.sl:g}atr"
        return f"sl{self.sl:g}_tp{self.tp:g}pct"


@dataclass(frozen=True)
class Rules:
    """Loss-reduction rules (all off by default)."""
    max_trades_per_day: int = 10
    cooldown_bars_after_loss: int = 0
    daily_loss_limit_pts: float | None = None
    min_target_vs_cost: float = 0.0     # skip if expected target distance < k x round-trip cost
    skip_first_minutes: int = 0
    regime_min_er: float | None = None  # skip if efficiency ratio below (choppy market)
    warmup_bars: int = 21               # no signals until indicators have this many bars

    def label(self) -> str:
        parts = []
        if self.max_trades_per_day != 10:
            parts.append(f"max{self.max_trades_per_day}/day")
        if self.cooldown_bars_after_loss:
            parts.append(f"cooldown{self.cooldown_bars_after_loss}")
        if self.daily_loss_limit_pts:
            parts.append(f"dayloss{self.daily_loss_limit_pts:g}pts")
        if self.min_target_vs_cost:
            parts.append(f"target>={self.min_target_vs_cost:g}xcost")
        if self.skip_first_minutes:
            parts.append(f"skipfirst{self.skip_first_minutes}m")
        if self.regime_min_er is not None:
            parts.append(f"er>={self.regime_min_er:g}")
        return "+".join(parts) or "baseline"


@dataclass
class TradeSet:
    entry: np.ndarray        # bar index of entry
    exit: np.ndarray         # bar index of exit
    side: np.ndarray         # +1 / -1
    entry_px: np.ndarray
    exit_px: np.ndarray
    reason: list[str] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.entry)

    @property
    def points(self) -> np.ndarray:
        return (self.exit_px - self.entry_px) * self.side


def round_trip_cost_points(price: float, lot: int, costs: CostConfig, slip_pct: float) -> float:
    ch = (order_charges(price * lot, Side.BUY, "FUT", costs).total
          + order_charges(price * lot, Side.SELL, "FUT", costs).total)
    return ch / lot + 2 * price * slip_pct / 100


def simulate(b: Bars, long_sig: np.ndarray, short_sig: np.ndarray, ex: ExitCfg,
             rules: Rules = Rules(), cost_pts: float = 0.0) -> TradeSet:
    n = len(b)
    sig = np.where(long_sig, 1, np.where(short_sig, -1, 0)).astype(np.int8)
    cand = np.flatnonzero(sig != 0)
    ent, exi, sides, epx, xpx, reasons = [], [], [], [], [], []
    day_trades: dict[int, int] = {}
    day_pts: dict[int, float] = {}
    blocked_until = -1
    pos = 0
    # first bar index of each day and the square-off bar of each day
    while pos < len(cand):
        i = cand[pos]
        pos += 1
        j = i + 1
        if j >= n or i < blocked_until or b.day[j] != b.day[i]:
            continue
        d = b.day[i]
        if i < rules.warmup_bars or b.minute[j] >= ENTRY_CUTOFF_MIN:
            continue                         # indicators warming up / entry at or after 15:00
        if rules.skip_first_minutes and b.minute[i] < 9 * 60 + 15 + rules.skip_first_minutes:
            continue
        if day_trades.get(d, 0) >= rules.max_trades_per_day:
            continue
        if rules.daily_loss_limit_pts and day_pts.get(d, 0.0) <= -rules.daily_loss_limit_pts:
            continue
        if rules.regime_min_er is not None and not (b.er[i] >= rules.regime_min_er):
            continue
        atr = b.atr[i]
        if not np.isfinite(atr) or atr <= 0:
            continue
        if rules.min_target_vs_cost and cost_pts > 0:
            tgt = (ex.tp if ex.tp else ex.sl) * (atr if ex.kind != "pct" else b.c[i] / 100)
            if tgt < rules.min_target_vs_cost * cost_pts:
                continue
        side = int(sig[i])
        k, px, why = _exit(b, j, side, ex, atr, sig if ex.reverse else None)
        ent.append(j); exi.append(k); sides.append(side); epx.append(b.o[j]); xpx.append(px); reasons.append(why)
        pts = (px - b.o[j]) * side - cost_pts
        day_trades[d] = day_trades.get(d, 0) + 1
        day_pts[d] = day_pts.get(d, 0.0) + pts
        # signals formed on/after the exit bar's close may open the next trade
        if pts < 0 and rules.cooldown_bars_after_loss:
            blocked_until = k + rules.cooldown_bars_after_loss
        elif why == "reverse":
            blocked_until = k - 1            # the opposite signal (bar k-1) opens the new trade at bar k
        else:
            blocked_until = k
        # skip signals that occur while in the trade
        while pos < len(cand) and cand[pos] < blocked_until:
            pos += 1
    return TradeSet(np.array(ent, int), np.array(exi, int), np.array(sides, int),
                    np.array(epx, float), np.array(xpx, float), reasons)


def _exit(b: Bars, j: int, side: int, ex: ExitCfg, atr: float,
          sig: np.ndarray | None = None) -> tuple[int, float, str]:
    cut = np.searchsorted(b.boundaries, j, side="right")       # j itself is before 15:00, so never a boundary
    end = int(b.boundaries[cut]) if cut < len(b.boundaries) else len(b)
    if sig is not None:
        # an opposite signal on bar r closes the trade at bar r+1's open (if before square-off)
        opp = np.flatnonzero(sig[j:end - 1] == -side)
        if len(opp):
            r = j + int(opp[0])
            k, px, why = _exit(b, j, side, ex, atr, None)
            if k <= r:                       # stop/target/time hit first
                return k, px, why
            return r + 1, float(b.o[r + 1]), "reverse"
    # bars j..end-1 are tradable; square-off at open of `end` if it is the same day, else last close
    o, h, l, c = b.o[j:end], b.h[j:end], b.l[j:end], b.c[j:end]
    entry = b.o[j]
    if ex.kind == "pct":
        dist_sl = entry * ex.sl / 100
        dist_tp = entry * ex.tp / 100 if ex.tp else None
    else:
        dist_sl = ex.sl * atr
        dist_tp = ex.tp * atr if ex.tp else None
    stop = entry - side * dist_sl
    if ex.kind == "trail":
        # trailing stop from the best close so far (previous bars only)
        best = np.maximum.accumulate(c * side) * side
        prev_best = np.r_[entry, best[:-1]]
        stops = prev_best - side * dist_sl
        hit = (l <= stops) if side > 0 else (h >= stops)
        if hit.any():
            k = int(np.argmax(hit))
            px = min(o[k], stops[k]) if side > 0 else max(o[k], stops[k])
            return j + k, float(px), "trail_stop"
        return _square_off(b, j, end)
    hit_sl = (l <= stop) if side > 0 else (h >= stop)
    if dist_tp is not None:
        target = entry + side * dist_tp
        hit_tp = (h >= target) if side > 0 else (l <= target)
    else:
        hit_tp = np.zeros(len(o), bool)
    limit = len(o)
    if ex.kind == "time":
        limit = min(limit, ex.bars)
    k_sl = int(np.argmax(hit_sl[:limit])) if hit_sl[:limit].any() else None
    k_tp = int(np.argmax(hit_tp[:limit])) if hit_tp[:limit].any() else None
    if k_sl is not None and (k_tp is None or k_sl <= k_tp):
        px = min(o[k_sl], stop) if side > 0 else max(o[k_sl], stop)
        return j + k_sl, float(px), "stop_loss"
    if k_tp is not None:
        px = max(o[k_tp], target) if side > 0 else min(o[k_tp], target)
        return j + k_tp, float(px), "target"
    if ex.kind == "time" and ex.bars < len(o):
        k = j + ex.bars
        return k, float(b.o[k]), "time_stop"
    return _square_off(b, j, end)


def _square_off(b: Bars, j: int, end: int) -> tuple[int, float, str]:
    if end < len(b) and b.day[end] == b.day[j]:
        return end, float(b.o[end]), "square_off"
    return end - 1, float(b.c[end - 1]), "day_end"


# ---- money -----------------------------------------------------------------
OPT_SLIP_PCT = 0.5
FUT_SLIP_PCT = 0.02
INTRADAY_VARIANCE_SHARE = 0.61       # measured on NIFTY and SENSEX 1-min data, 2021-2026


def futures_pnl(b: Bars, t: TradeSet, lot: int, costs: CostConfig, slip_pct: float = FUT_SLIP_PCT,
                charge_mult: float = 1.0) -> np.ndarray:
    if len(t) == 0:
        return np.zeros(0)
    gross = t.points * lot - (t.entry_px + t.exit_px) * slip_pct / 100 * lot
    ch = (order_charges_array(t.entry_px * lot, Side.BUY, "FUT", costs)
          + order_charges_array(t.exit_px * lot, Side.SELL, "FUT", costs)) * charge_mult
    return gross - ch


def options_pnl(b: Bars, t: TradeSet, spec: IndexSpec, costs: CostConfig, trading_days: set[date],
                slip_pct: float = OPT_SLIP_PCT, charge_mult: float = 1.0) -> np.ndarray:
    """Buy the ATM weekly CE (long) / PE (short); Black-Scholes with India VIX, trading-time decay (estimate)."""
    if len(t) == 0:
        return np.zeros(0)
    ets, xts = b.ts[t.entry], b.ts[t.exit]
    dates, inv = np.unique(ets.normalize(), return_inverse=True)
    last_day = max(trading_days) if trading_days else None
    position = {d: n for n, d in enumerate(sorted(trading_days))}
    sessions = np.array([_sessions_to_expiry(pd.Timestamp(d).date(), spec, trading_days, last_day, position)
                         for d in dates])[inv]
    k = np.round(t.entry_px / spec.strike_step) * spec.strike_step
    iv_e = np.where(np.isfinite(b.vix[t.entry]), b.vix[t.entry] / 100, 0.15)
    iv_x = np.where(np.isfinite(b.vix[t.exit]), b.vix[t.exit] / 100, iv_e)
    call = t.side > 0
    p_in = bs_price_array(t.entry_px, k, _trading_years(sessions, ets), iv_e, call) \
        * (1 + slip_pct / 100)
    p_out = np.maximum(bs_price_array(t.exit_px, k, _trading_years(sessions, xts), iv_x, call)
                       * (1 - slip_pct / 100), 0.05)
    ch = (order_charges_array(p_in * spec.lot, Side.BUY, "OPT", costs)
          + order_charges_array(p_out * spec.lot, Side.SELL, "OPT", costs)) * charge_mult
    return (p_out - p_in) * spec.lot - ch


def _sessions_to_expiry(d: date, spec: IndexSpec, trading_days: set[date], last_day: date | None,
                        position: dict[date, int]) -> int:
    e = expiry_for(d, spec, trading_days, last_day)
    if d in position and e in position:
        return position[e] - position[d]
    return int(np.busday_count(d, e))


def _trading_years(sessions: np.ndarray, ts: pd.DatetimeIndex) -> np.ndarray:
    """Time to expiry on a trading-time clock.

    A calendar clock charges a 6-hour intraday hold only 1/4 day of decay although most of the day's
    movement happens in it, so even coin-flip option buying looks profitable. Here each session
    carries INTRADAY_VARIANCE_SHARE of a day's variance and the night before it the rest."""
    left = (15 * 60 + 30 - (ts.hour * 60 + ts.minute).to_numpy()) / 375
    return (sessions + INTRADAY_VARIANCE_SHARE * left) / 250


def _ncdf(x: np.ndarray) -> np.ndarray:
    return 0.5 * (1 + np.fromiter(map(math.erf, x / math.sqrt(2)), float, len(x)))


def bs_price_array(spot, strike, t_years, vol, call, r: float = RISK_FREE) -> np.ndarray:
    """index_derivatives.bs_price for arrays."""
    t = np.maximum(t_years, 5 / (365 * 24 * 60))
    vol = np.maximum(vol, 0.01)
    d1 = (np.log(spot / strike) + (r + vol * vol / 2) * t) / (vol * np.sqrt(t))
    disc = strike * np.exp(-r * t)
    call_px = spot * _ncdf(d1) - disc * _ncdf(d1 - vol * np.sqrt(t))
    return np.where(call, call_px, call_px - spot + disc)      # put-call parity


def daily_series(b: Bars, t: TradeSet, pnl: np.ndarray, n_days: int) -> np.ndarray:
    s = np.zeros(n_days)
    if len(t):
        np.add.at(s, b.day[t.exit], pnl)
    return s
