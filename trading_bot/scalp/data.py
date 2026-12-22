"""Intraday bars -> resampled timeframes -> causal per-bar features (numpy arrays)."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd

MAX_GAP_DAYS = 5                     # longer than this between sessions = missing data, not an overnight gap
VIX_MAX_AGE = pd.Timedelta(days=4)   # an older VIX reading counts as unavailable
SESSION_START_MIN = 9 * 60 + 15      # 09:15
SESSION_END_MIN = 15 * 60 + 30       # 15:30 (bars starting at/after this are dropped)


def load_bars(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    df.columns = [c.lower() for c in df.columns]
    if "volume" not in df:
        df["volume"] = 0.0
    m = df.index.hour * 60 + df.index.minute
    df = df[(m >= SESSION_START_MIN) & (m < SESSION_END_MIN)]
    return df[["open", "high", "low", "close", "volume"]].astype(float).sort_index()


def resample(df: pd.DataFrame, minutes: int) -> pd.DataFrame:
    """Session-aligned bars (09:15, 09:15+m, ...). Partial last bucket kept."""
    m = df.index.hour * 60 + df.index.minute - SESSION_START_MIN
    bucket = df.index.normalize() + pd.to_timedelta(SESSION_START_MIN + (m // minutes) * minutes, unit="min")
    g = df.groupby(bucket)
    out = pd.DataFrame({"open": g["open"].first(), "high": g["high"].max(), "low": g["low"].min(),
                        "close": g["close"].last(), "volume": g["volume"].sum()})
    out.index.name = "timestamp"
    return out


def _wilder(x: np.ndarray, n: int) -> np.ndarray:
    out = np.full(len(x), np.nan)
    if len(x) < n:
        return out
    out[n - 1] = np.nanmean(x[:n])
    a = 1.0 / n
    for i in range(n, len(x)):
        out[i] = out[i - 1] + a * (x[i] - out[i - 1])
    return out


@dataclass
class Bars:
    """Column arrays for one instrument at one timeframe."""
    name: str
    minutes: int
    ts: pd.DatetimeIndex
    o: np.ndarray
    h: np.ndarray
    l: np.ndarray
    c: np.ndarray
    day: np.ndarray          # int day id
    minute: np.ndarray       # minutes since midnight of the bar START
    first_of_day: np.ndarray
    atr: np.ndarray          # ATR(14) in points (continuous across days)
    er: np.ndarray           # Kaufman efficiency ratio over 10 bars (0 chop .. 1 trend)
    twap: np.ndarray         # session average of typical price (VWAP stand-in without volume)
    twap_sd: np.ndarray      # session std of (close - twap)
    gap: np.ndarray          # day open / previous day close - 1 (same for whole day)
    vix: np.ndarray          # India VIX aligned (nan if unavailable)

    @cached_property
    def boundaries(self) -> np.ndarray:
        """Indices where an open trade must end: first bar of a day, or a bar at/after 15:15."""
        return np.flatnonzero(self.first_of_day | (self.minute >= 15 * 60 + 15))

    def __len__(self) -> int:
        return len(self.c)

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame({"open": self.o, "high": self.h, "low": self.l, "close": self.c}, index=self.ts)


def build_bars(df: pd.DataFrame, name: str, minutes: int, vix: pd.Series | None = None) -> Bars:
    o, h, l, c = (df[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    ts = df.index
    day_dates = ts.normalize()
    _, day = np.unique(day_dates, return_inverse=True)
    minute = (ts.hour * 60 + ts.minute).to_numpy()
    first = np.r_[True, day[1:] != day[:-1]]
    prev_c = np.r_[c[0], c[:-1]]
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev_c), np.abs(l - prev_c)))
    atr = _wilder(tr, 14)
    n = 10
    change = np.abs(c - np.r_[np.full(n, np.nan), c[:-n]])
    vol = pd.Series(np.abs(np.diff(c, prepend=c[0]))).rolling(n).sum().to_numpy()
    er = np.divide(change, vol, out=np.zeros(len(c)), where=(vol > 0) & np.isfinite(change))
    tp = (h + l + c) / 3
    s = pd.Series(tp)
    grp = pd.Series(day)
    twap = s.groupby(grp).cumsum().to_numpy() / (grp.groupby(grp).cumcount().to_numpy() + 1)
    dev = pd.Series(c - twap)
    twap_sd = dev.groupby(grp).expanding().std(ddof=0).reset_index(level=0, drop=True).sort_index().to_numpy()
    day_open = pd.Series(o).groupby(grp).transform("first").to_numpy()
    starts = np.flatnonzero(first)
    day_close = c[np.r_[starts[1:], len(c)] - 1]
    age = np.diff(day_dates[starts].values) / np.timedelta64(1, "D")
    prev_by_day = np.r_[np.nan, np.where(age <= MAX_GAP_DAYS, day_close[:-1], np.nan)]
    prev_day_close = prev_by_day[day]
    gap = day_open / prev_day_close - 1
    vix_arr = np.full(len(c), np.nan)
    if vix is not None and len(vix):
        vix_arr = vix.reindex(ts, method="ffill", tolerance=VIX_MAX_AGE).to_numpy(float)
    return Bars(name, minutes, ts, o, h, l, c, day, minute, first, atr, er, twap,
                np.nan_to_num(twap_sd), gap, vix_arr)


def load_instrument(data_dir: Path, name: str, base_minutes: int) -> tuple[pd.DataFrame, pd.Series | None]:
    """Find <name>_1m.csv / <name>_ONE_MINUTE.csv / <name>_5m.csv; returns (base bars, vix close)."""
    candidates = {1: [f"{name}_1m.csv", f"{name}_ONE_MINUTE.csv"], 5: [f"{name}_5m.csv", f"{name}_FIVE_MINUTE.csv"]}
    for fname in candidates[base_minutes]:
        p = Path(data_dir) / fname
        if p.exists():
            df = load_bars(p)
            break
    else:
        raise FileNotFoundError(f"No {base_minutes}-min file for {name} in {data_dir}")
    vix = None
    for fname in (f"INDIAVIX_{base_minutes}m.csv", "INDIAVIX_5m.csv"):
        p = Path(data_dir) / fname
        if p.exists():
            vix = load_bars(p)["close"]
            vix = vix[(vix > 5) & (vix < 100)]           # the feed has a few corrupt readings (e.g. 0.25)
            break
    return df, vix
