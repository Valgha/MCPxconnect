"""Vectorised indicators (pandas). All use data up to and including the current bar only."""

from __future__ import annotations

import numpy as np
import pandas as pd


def sma(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n, min_periods=n).mean()


def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False, min_periods=n).mean()


def wilder(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def rsi(close: pd.Series, n: int) -> pd.Series:
    d = close.diff()
    up = wilder(d.clip(lower=0), n)
    down = wilder(-d.clip(upper=0), n)
    rs = up / down.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(100.0).where(up.notna())


def true_range(df: pd.DataFrame) -> pd.Series:
    pc = df["close"].shift(1)
    return pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(),
                      (df["low"] - pc).abs()], axis=1).max(axis=1)


def atr(df: pd.DataFrame, n: int) -> pd.Series:
    return wilder(true_range(df), n)


def bollinger(close: pd.Series, n: int, k: float):
    mid = sma(close, n)
    sd = close.rolling(n, min_periods=n).std(ddof=0)
    return mid - k * sd, mid, mid + k * sd


def adx(df: pd.DataFrame, n: int):
    up = df["high"].diff()
    down = -df["low"].diff()
    plus_dm = np.where((up > down) & (up > 0), up, 0.0)
    minus_dm = np.where((down > up) & (down > 0), down, 0.0)
    tr = wilder(true_range(df), n)
    plus_di = 100 * wilder(pd.Series(plus_dm, index=df.index), n) / tr
    minus_di = 100 * wilder(pd.Series(minus_dm, index=df.index), n) / tr
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return wilder(dx, n), plus_di, minus_di


def supertrend(df: pd.DataFrame, n: int, mult: float) -> pd.Series:
    """Returns +1 (up-trend) / -1 (down-trend)."""
    hl2 = (df["high"] + df["low"]) / 2
    a = atr(df, n).to_numpy()
    upper_basic = (hl2 + mult * a).to_numpy()
    lower_basic = (hl2 - mult * a).to_numpy()
    close = df["close"].to_numpy()
    upper = np.full(len(df), np.nan)
    lower = np.full(len(df), np.nan)
    trend = np.zeros(len(df))
    for i in range(len(df)):
        if np.isnan(a[i]):
            continue
        if i == 0 or np.isnan(upper[i - 1]):
            upper[i], lower[i], trend[i] = upper_basic[i], lower_basic[i], 1
            continue
        upper[i] = upper_basic[i] if (upper_basic[i] < upper[i - 1] or close[i - 1] > upper[i - 1]) else upper[i - 1]
        lower[i] = lower_basic[i] if (lower_basic[i] > lower[i - 1] or close[i - 1] < lower[i - 1]) else lower[i - 1]
        if trend[i - 1] == -1 and close[i] > upper[i - 1]:
            trend[i] = 1
        elif trend[i - 1] == 1 and close[i] < lower[i - 1]:
            trend[i] = -1
        else:
            trend[i] = trend[i - 1] or 1
    return pd.Series(trend, index=df.index)


def psar(df: pd.DataFrame, step: float, max_step: float) -> pd.Series:
    """Parabolic SAR direction: +1 long / -1 short."""
    high, low = df["high"].to_numpy(), df["low"].to_numpy()
    n = len(df)
    out = np.zeros(n)
    if n < 2:
        return pd.Series(out, index=df.index)
    up, af = True, step
    ep, sar = high[0], low[0]
    for i in range(1, n):
        sar = sar + af * (ep - sar)
        if up:
            sar = min(sar, low[i - 1], low[i - 2] if i > 1 else low[i - 1])
            if low[i] < sar:
                up, sar, ep, af = False, ep, low[i], step
            elif high[i] > ep:
                ep, af = high[i], min(af + step, max_step)
        else:
            sar = max(sar, high[i - 1], high[i - 2] if i > 1 else high[i - 1])
            if high[i] > sar:
                up, sar, ep, af = True, ep, high[i], step
            elif low[i] < ep:
                ep, af = low[i], min(af + step, max_step)
        out[i] = 1 if up else -1
    return pd.Series(out, index=df.index)


def wma(s: pd.Series, n: int) -> pd.Series:
    w = np.arange(1, n + 1, dtype=float)
    return s.rolling(n, min_periods=n).apply(lambda x: float(np.dot(x, w) / w.sum()), raw=True)


def hma(s: pd.Series, n: int) -> pd.Series:
    return wma(2 * wma(s, n // 2) - wma(s, n), max(1, int(np.sqrt(n))))


def kama(close: pd.Series, n: int = 10, fast: int = 2, slow: int = 30) -> pd.Series:
    change = (close - close.shift(n)).abs()
    vol = close.diff().abs().rolling(n).sum()
    er = (change / vol.replace(0, np.nan)).fillna(0)
    sc = (er * (2 / (fast + 1) - 2 / (slow + 1)) + 2 / (slow + 1)) ** 2
    c, s = close.to_numpy(), sc.to_numpy()
    out = np.full(len(c), np.nan)
    for i in range(n, len(c)):
        prev = out[i - 1] if not np.isnan(out[i - 1]) else c[i - 1]
        out[i] = prev + s[i] * (c[i] - prev)
    return pd.Series(out, index=close.index)


def stochastic(df: pd.DataFrame, n: int, d: int):
    ll = df["low"].rolling(n).min()
    hh = df["high"].rolling(n).max()
    k = 100 * (df["close"] - ll) / (hh - ll).replace(0, np.nan)
    return k, k.rolling(d).mean()


def williams_r(df: pd.DataFrame, n: int) -> pd.Series:
    hh = df["high"].rolling(n).max()
    ll = df["low"].rolling(n).min()
    return -100 * (hh - df["close"]) / (hh - ll).replace(0, np.nan)


def cci(df: pd.DataFrame, n: int) -> pd.Series:
    tp = (df["high"] + df["low"] + df["close"]) / 3
    m = sma(tp, n)
    md = tp.rolling(n).apply(lambda x: float(np.mean(np.abs(x - x.mean()))), raw=True)
    return (tp - m) / (0.015 * md.replace(0, np.nan))


def mfi(df: pd.DataFrame, n: int) -> pd.Series:
    tp = (df["high"] + df["low"] + df["close"]) / 3
    flow = tp * df["volume"]
    pos = flow.where(tp > tp.shift(1), 0.0).rolling(n).sum()
    neg = flow.where(tp < tp.shift(1), 0.0).rolling(n).sum()
    return 100 - 100 / (1 + pos / neg.replace(0, np.nan))


def obv(df: pd.DataFrame) -> pd.Series:
    return (np.sign(df["close"].diff()).fillna(0) * df["volume"]).cumsum()


def cmf(df: pd.DataFrame, n: int) -> pd.Series:
    rng = (df["high"] - df["low"]).replace(0, np.nan)
    mfm = ((df["close"] - df["low"]) - (df["high"] - df["close"])) / rng
    return (mfm.fillna(0) * df["volume"]).rolling(n).sum() / df["volume"].rolling(n).sum().replace(0, np.nan)


def ibs(df: pd.DataFrame) -> pd.Series:
    rng = (df["high"] - df["low"]).replace(0, np.nan)
    return ((df["close"] - df["low"]) / rng).fillna(0.5)


def heikin_ashi_close_open(df: pd.DataFrame):
    ha_close = (df["open"] + df["high"] + df["low"] + df["close"]) / 4
    o = df["open"].to_numpy().copy()
    hc = ha_close.to_numpy()
    for i in range(1, len(o)):
        o[i] = (o[i - 1] + hc[i - 1]) / 2
    return ha_close, pd.Series(o, index=df.index)


# ---- position helpers ---------------------------------------------------
def hold_between(entry: pd.Series, exit_: pd.Series) -> pd.Series:
    """1 from an entry bar until (and excluding the bar after) an exit bar."""
    state = pd.Series(np.nan, index=entry.index)
    state[exit_.fillna(False).astype(bool)] = 0.0
    state[entry.fillna(False).astype(bool) & ~exit_.fillna(False).astype(bool)] = 1.0
    return state.ffill().fillna(0.0)


def hold_for(entry: pd.Series, days: int, exit_: pd.Series | None = None) -> pd.Series:
    """1 for `days` bars after each entry (or until exit_)."""
    e = entry.fillna(False).to_numpy(bool)
    x = exit_.fillna(False).to_numpy(bool) if exit_ is not None else np.zeros(len(e), bool)
    out = np.zeros(len(e))
    left = 0
    for i in range(len(e)):
        if left > 0 and x[i]:
            left = 0
        if e[i] and left == 0:
            left = days
        if left > 0:
            out[i] = 1.0
            left -= 1
    return pd.Series(out, index=entry.index)
