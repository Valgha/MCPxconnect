"""1000 scalping candidates = 10 signal families x 5 filters x 4 exits x 5 timeframes.

Every family is a published/common intraday idea with ONE fixed parameter set (no tuning on
our data). The candidates only PROPOSE trades; validation (and later the ML filter) decides
which, if any, are real. Signals use information up to the bar's close only.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from itertools import product

import numpy as np
import pandas as pd

from .data import Bars
from .sim import ExitCfg


def _ema(x: np.ndarray, n: int) -> np.ndarray:
    return pd.Series(x).ewm(span=n, adjust=False).mean().to_numpy()


def _cross_up(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a > b) & (np.r_[False, a[:-1] <= b[:-1]])


def _cross_dn(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a < b) & (np.r_[False, a[:-1] >= b[:-1]])


def _rsi(c: np.ndarray, n: int) -> np.ndarray:
    d = np.diff(c, prepend=c[0])
    up = pd.Series(np.clip(d, 0, None)).ewm(alpha=1 / n, adjust=False).mean()
    dn = pd.Series(np.clip(-d, 0, None)).ewm(alpha=1 / n, adjust=False).mean()
    return (100 - 100 / (1 + up / dn.replace(0, np.nan))).fillna(50).to_numpy()


def _same_day_shift(x: np.ndarray, b: Bars, k: int = 1) -> np.ndarray:
    y = np.r_[np.full(k, np.nan), x[:-k]]
    same = np.r_[np.zeros(k, bool), b.day[k:] == b.day[:-k]]
    return np.where(same, y, np.nan)


# ---- signal families: (long, short) boolean arrays ---------------------------
def orb(b: Bars):
    """Opening-range breakout (Crabel 1990): first 15 minutes (or first bar) high/low."""
    or_min = max(15, b.minutes)
    in_or = b.minute < 9 * 60 + 15 + or_min
    grp = pd.Series(b.day)
    hi = pd.Series(np.where(in_or, b.h, -np.inf)).groupby(grp).cummax().to_numpy()
    lo = pd.Series(np.where(in_or, b.l, np.inf)).groupby(grp).cummin().to_numpy()
    after = ~in_or
    return after & _cross_up(b.c, hi), after & _cross_dn(b.c, lo)


def vwap_reversion(b: Bars):
    """Fade 2-sigma stretches from the session average price."""
    z = np.where(b.twap_sd > 0, (b.c - b.twap) / np.where(b.twap_sd > 0, b.twap_sd, 1), 0)
    ok = b.minute >= 9 * 60 + 45
    return ok & _cross_dn(z, np.full_like(z, -2.0)), ok & _cross_up(z, np.full_like(z, 2.0))


def vwap_trend(b: Bars):
    """Cross of the session average in the direction of a rising/falling EMA(20)."""
    e = _ema(b.c, 20)
    slope = e - np.r_[e[0], e[:-1]]
    return _cross_up(b.c, b.twap) & (slope > 0), _cross_dn(b.c, b.twap) & (slope < 0)


def ema_cross(b: Bars):
    """EMA 9/21 crossover (the bot's current model)."""
    f, s = _ema(b.c, 9), _ema(b.c, 21)
    return _cross_up(f, s), _cross_dn(f, s)


def momentum_burst(b: Bars):
    """3-bar move larger than 1.5 ATR, follow it."""
    move = b.c - _same_day_shift(b.c, b, 3)
    return move > 1.5 * b.atr, move < -1.5 * b.atr


def bb_reversion(b: Bars):
    """Bollinger(20, 2) close outside the band -> fade."""
    s = pd.Series(b.c)
    m, sd = s.rolling(20).mean().to_numpy(), s.rolling(20).std(ddof=0).to_numpy()
    return _cross_dn(b.c, m - 2 * sd), _cross_up(b.c, m + 2 * sd)


def donchian_breakout(b: Bars):
    """Close beyond the prior 20-bar high/low."""
    hh = pd.Series(b.h).rolling(20).max().shift(1).to_numpy()
    ll = pd.Series(b.l).rolling(20).min().shift(1).to_numpy()
    return b.c > hh, b.c < ll


def gap_fade(b: Bars):
    """Gap > 0.3%: fade it after the first bar."""
    first = b.first_of_day                               # signal on the first bar's close -> enter 2nd bar
    return first & (b.gap < -0.003), first & (b.gap > 0.003)


def gap_go(b: Bars):
    """Gap > 0.3% and the first bar closes in the gap's direction: follow it."""
    first = b.first_of_day
    up_bar, dn_bar = b.c > b.o, b.c < b.o
    return first & (b.gap > 0.003) & up_bar, first & (b.gap < -0.003) & dn_bar


def rsi_extreme(b: Bars):
    """RSI(7) below 20 / above 80 -> fade (short-horizon mean reversion)."""
    r = _rsi(b.c, 7)
    return _cross_dn(r, np.full_like(r, 20.0)), _cross_up(r, np.full_like(r, 80.0))


FAMILIES: dict[str, Callable] = {
    "orb": orb, "vwap_reversion": vwap_reversion, "vwap_trend": vwap_trend, "ema_cross": ema_cross,
    "momentum_burst": momentum_burst, "bb_reversion": bb_reversion, "donchian": donchian_breakout,
    "gap_fade": gap_fade, "gap_go": gap_go, "rsi_extreme": rsi_extreme,
}


# ---- filters: boolean mask of bars where entries are allowed -----------------
def _f_none(b: Bars):
    return np.ones(len(b), bool)


def _f_trend(b: Bars):
    return b.er >= 0.4


def _f_chop(b: Bars):
    return b.er < 0.3


def _f_vix(b: Bars):
    v = b.vix
    return np.where(np.isfinite(v), (v >= 11) & (v <= 20), True)


def _f_midday(b: Bars):
    return (b.minute >= 9 * 60 + 45) & (b.minute <= 14 * 60 + 30)


FILTERS: dict[str, Callable] = {"none": _f_none, "trend_er": _f_trend, "chop_er": _f_chop,
                                "vix_11_20": _f_vix, "0945_1430": _f_midday}

EXITS: dict[str, ExitCfg] = {
    "sl1_tp1.5": ExitCfg("sl_tp", sl=1.0, tp=1.5),
    "sl1_tp2.5": ExitCfg("sl_tp", sl=1.0, tp=2.5),
    "time6_sl1.5": ExitCfg("time", sl=1.5, bars=6),
    "trail1.5": ExitCfg("trail", sl=1.5),
}

TIMEFRAMES = {1: (1, 3, 5, 10, 15), 5: (5, 10, 15, 25, 30)}


@dataclass(frozen=True)
class Candidate:
    family: str
    filter: str
    exit: str
    minutes: int

    @property
    def id(self) -> str:
        return f"{self.family}|{self.filter}|{self.exit}|{self.minutes}m"


def generate(base_minutes: int, timeframes: tuple[int, ...] | None = None) -> list[Candidate]:
    return [Candidate(f, flt, ex, m) for f, flt, ex, m in
            product(FAMILIES, FILTERS, EXITS, timeframes or TIMEFRAMES[base_minutes])]


def signals(b: Bars, cand: Candidate) -> tuple[np.ndarray, np.ndarray]:
    lg, sh = FAMILIES[cand.family](b)
    mask = FILTERS[cand.filter](b)
    lg = np.nan_to_num(lg, nan=0).astype(bool) & mask
    sh = np.nan_to_num(sh, nan=0).astype(bool) & mask
    return lg, sh
