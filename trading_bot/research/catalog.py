"""Catalog of published, rule-based daily strategies (long-only, cash equity / ETFs).

Each strategy returns the desired position as of each day's CLOSE (1 = hold, 0 = flat);
the backtester trades it at the NEXT day's open, so there is no look-ahead.

Long-only because Indian cash equities can't be held short overnight (shorts need F&O).

These are public ideas from books and academic papers, NOT proprietary fund models —
those are not public. Sources are given per family so each rule can be checked.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from . import indicators as ind

SingleFn = Callable[..., pd.Series]
PanelFn = Callable[..., pd.DataFrame]


@dataclass(frozen=True)
class StrategySpec:
    id: str
    family: str
    category: str          # trend | mean_reversion | breakout | volume | calendar | cross_sectional
    source: str
    fn: Callable
    params: dict[str, Any] = field(default_factory=dict)
    panel: bool = False    # True: fn(data: dict[str, DataFrame]) -> DataFrame of positions
    universe: str = "stocks"   # stocks | etfs

    def positions(self, data: dict[str, pd.DataFrame]) -> pd.DataFrame:
        if self.panel:
            return self.fn(data, **self.params)
        return pd.DataFrame({s: self.fn(df, **self.params) for s, df in data.items()})


def _b(x: pd.Series) -> pd.Series:
    return x.fillna(False).astype(bool)


def _pos(x: pd.Series) -> pd.Series:
    return _b(x).astype(float)


# ---------------------------------------------------------------- trend ---
def sma_cross(df, fast, slow):
    c = df["close"]
    return _pos(ind.sma(c, fast) > ind.sma(c, slow))


def ema_cross(df, fast, slow):
    c = df["close"]
    return _pos(ind.ema(c, fast) > ind.ema(c, slow))


def above_sma(df, n):
    return _pos(df["close"] > ind.sma(df["close"], n))


def macd_signal(df, fast, slow, signal, zero_filter=False):
    c = df["close"]
    m = ind.ema(c, fast) - ind.ema(c, slow)
    cond = m > ind.ema(m, signal)
    if zero_filter:
        cond &= m > 0
    return _pos(cond)


def donchian(df, entry, exit):
    hh = df["high"].rolling(entry).max().shift(1)
    ll = df["low"].rolling(exit).min().shift(1)
    return ind.hold_between(df["close"] > hh, df["close"] < ll)


def tsmom(df, lookback):
    return _pos(df["close"].pct_change(lookback) > 0)


def adx_trend(df, n, threshold):
    a, p, m = ind.adx(df, n)
    return _pos((a > threshold) & (p > m))


def supertrend_follow(df, n, mult):
    return _pos(ind.supertrend(df, n, mult) > 0)


def psar_follow(df, step, max_step):
    return _pos(ind.psar(df, step, max_step) > 0)


def ichimoku(df, tenkan=9, kijun=26, senkou=52):
    h, l, c = df["high"], df["low"], df["close"]
    t = (h.rolling(tenkan).max() + l.rolling(tenkan).min()) / 2
    k = (h.rolling(kijun).max() + l.rolling(kijun).min()) / 2
    a = ((t + k) / 2).shift(kijun)
    b = ((h.rolling(senkou).max() + l.rolling(senkou).min()) / 2).shift(kijun)
    return _pos((c > a) & (c > b) & (t > k))


def aroon(df, n, up_level, down_level):
    up = df["high"].rolling(n + 1).apply(lambda x: float(np.argmax(x)) / n * 100, raw=True)
    down = df["low"].rolling(n + 1).apply(lambda x: float(np.argmin(x)) / n * 100, raw=True)
    return _pos((up > up_level) & (down < down_level))


def keltner_breakout(df, n, mult):
    mid = ind.ema(df["close"], n)
    upper = mid + mult * ind.atr(df, n)
    return ind.hold_between(df["close"] > upper, df["close"] < mid)


def bollinger_breakout(df, n, k):
    lo, mid, up = ind.bollinger(df["close"], n, k)
    return ind.hold_between(df["close"] > up, df["close"] < mid)


def hma_slope(df, n):
    h = ind.hma(df["close"], n)
    return _pos(h > h.shift(1))


def kama_trend(df, n, fast, slow):
    k = ind.kama(df["close"], n, fast, slow)
    return _pos((df["close"] > k) & (k > k.shift(1)))


def trix(df, n, signal):
    e = ind.ema(ind.ema(ind.ema(df["close"], n), n), n)
    t = e.pct_change() * 100
    return _pos((t > 0) & (t > ind.ema(t, signal)))


def roc_momentum(df, n, threshold=0.0):
    return _pos(df["close"].pct_change(n) * 100 > threshold)


def near_52w_high(df, pct):
    hh = df["high"].rolling(252, min_periods=200).max()
    return ind.hold_between(df["close"] >= hh * (1 - pct / 100),
                            df["close"] < hh * (1 - 2 * pct / 100))


def ma_alignment(df, a, b, c):
    s = df["close"]
    return _pos((ind.sma(s, a) > ind.sma(s, b)) & (ind.sma(s, b) > ind.sma(s, c)) & (s > ind.sma(s, a)))


def heikin_ashi(df, streak):
    hc, ho = ind.heikin_ashi_close_open(df)
    green = (hc > ho).astype(int)
    run = green.groupby((green != green.shift()).cumsum()).cumsum() * green
    return ind.hold_between(run >= streak, hc < ho)


def chandelier(df, n, mult):
    hh = df["high"].rolling(n).max()
    stop = hh - mult * ind.atr(df, n)
    entry = df["close"] >= df["high"].rolling(n).max().shift(1)
    return ind.hold_between(entry, df["close"] < stop.shift(1))


def low_vol_trend(df, ma, vol_n):
    r = df["close"].pct_change()
    vol = r.rolling(vol_n).std()
    return _pos((df["close"] > ind.sma(df["close"], ma)) & (vol < vol.rolling(252, min_periods=126).median()))


# -------------------------------------------------------- mean reversion ---
def rsi2_connors(df, n, entry, exit_ma, trend=200):
    c = df["close"]
    r = ind.rsi(c, n)
    return ind.hold_between((c > ind.sma(c, trend)) & (r < entry), c > ind.sma(c, exit_ma))


def rsi_oversold(df, n, entry, exit):
    r = ind.rsi(df["close"], n)
    return ind.hold_between(r < entry, r > exit)


def bollinger_reversion(df, n, k, trend=None):
    c = df["close"]
    lo, mid, up = ind.bollinger(c, n, k)
    entry = c < lo
    if trend:
        entry &= c > ind.sma(c, trend)
    return ind.hold_between(entry, c > mid)


def ibs_reversion(df, entry, exit, trend=None):
    v = ind.ibs(df)
    e = v < entry
    if trend:
        e &= df["close"] > ind.sma(df["close"], trend)
    return ind.hold_between(e, v > exit)


def down_days(df, n, trend=200):
    c = df["close"]
    down = (c < c.shift(1)).astype(int)
    streak = down.rolling(n).sum() == n
    return ind.hold_between(streak & (c > ind.sma(c, trend)), c > c.shift(1))


def double_seven(df, n=7, trend=200):
    c = df["close"]
    return ind.hold_between((c <= c.rolling(n).min()) & (c > ind.sma(c, trend)),
                            c >= c.rolling(n).max())


def zscore_reversion(df, n, entry, exit=0.0):
    c = df["close"]
    z = (c - ind.sma(c, n)) / c.rolling(n).std(ddof=0)
    return ind.hold_between(z < entry, z > exit)


def williams_r_rev(df, n, entry, exit, trend=200):
    w = ind.williams_r(df, n)
    c = df["close"]
    return ind.hold_between((w < entry) & (c > ind.sma(c, trend)), w > exit)


def stochastic_rev(df, n, d, entry, exit):
    k, dd = ind.stochastic(df, n, d)
    return ind.hold_between((k < entry) & (k > dd), k > exit)


def cci_rev(df, n, entry, exit):
    v = ind.cci(df, n)
    return ind.hold_between(v < entry, v > exit)


def short_term_reversal(df, n, drop_pct, hold):
    return ind.hold_for(df["close"].pct_change(n) * 100 < -drop_pct, hold)


def cumulative_rsi(df, n, days, entry, exit, trend=200):
    c = df["close"]
    r = ind.rsi(c, n)
    cum = r.rolling(days).sum()
    return ind.hold_between((cum < entry) & (c > ind.sma(c, trend)), r > exit)


def mfi_rev(df, n, entry, exit):
    v = ind.mfi(df, n)
    return ind.hold_between(v < entry, v > exit)


def turtle_soup(df, n, hold):
    prev_low = df["low"].rolling(n).min().shift(1)
    entry = (df["low"] < prev_low) & (df["close"] > prev_low)
    return ind.hold_for(entry, hold)


# -------------------------------------------------------------- breakout ---
def nr7_breakout(df, n, hold):
    rng = df["high"] - df["low"]
    nr = rng <= rng.rolling(n).min()
    entry = nr.shift(1, fill_value=False) & (df["close"] > df["high"].shift(1))
    return ind.hold_for(entry, hold)


def inside_day_breakout(df, hold):
    inside = (df["high"] < df["high"].shift(1)) & (df["low"] > df["low"].shift(1))
    entry = inside.shift(1, fill_value=False) & (df["close"] > df["high"].shift(1))
    return ind.hold_for(entry, hold)


def squeeze_breakout(df, n, k, lookback):
    lo, mid, up = ind.bollinger(df["close"], n, k)
    width = (up - lo) / mid
    squeezed = width <= width.rolling(lookback, min_periods=lookback // 2).min() * 1.1
    entry = squeezed.shift(1, fill_value=False) & (df["close"] > up)
    return ind.hold_between(entry, df["close"] < mid)


def gap_continuation(df, hold):
    entry = (df["open"] > df["high"].shift(1)) & (df["close"] > df["open"])
    return ind.hold_for(entry, hold)


# ---------------------------------------------------------------- volume ---
def obv_trend(df, n, ma):
    o = ind.obv(df)
    return _pos((o > ind.sma(o, n)) & (df["close"] > ind.sma(df["close"], ma)))


def cmf_trend(df, n, threshold):
    return _pos(ind.cmf(df, n) > threshold)


# -------------------------------------------------------------- calendar ---
def turn_of_month(df, before, after):
    idx = df.index
    month = pd.Series(idx.to_period("M"), index=idx)
    pos_in_month = month.groupby(month).cumcount()
    from_end = month.groupby(month).cumcount(ascending=False)
    # position as of close: hold from close of the `before`-th last day through `after` days
    hold = (from_end < before) | (pos_in_month < after - 1)
    return _pos(hold)


def halloween(df, start_month=11, end_month=4):
    m = pd.Series(df.index.month, index=df.index)
    nxt = m.shift(-1).fillna(m)   # decide at close for the next day
    return _pos((nxt >= start_month) | (nxt <= end_month))


# ------------------------------------------------------- cross-sectional ---
def _month_end_mask(index: pd.DatetimeIndex) -> pd.Series:
    p = pd.Series(index.to_period("M"), index=index)
    return p != p.shift(-1)


def _panel(data, col="close"):
    return pd.DataFrame({s: d[col] for s, d in data.items()}).sort_index()


def _rebalance(scores: pd.DataFrame, top: int, every: str = "M", eligible=None) -> pd.DataFrame:
    """Hold the `top` highest-score names, re-chosen at each period end."""
    mask = _month_end_mask(scores.index) if every == "M" else \
        pd.Series(scores.index.dayofweek == 4, index=scores.index)
    pos = pd.DataFrame(np.nan, index=scores.index, columns=scores.columns)
    for dt in scores.index[mask.to_numpy()]:
        row = scores.loc[dt]
        if eligible is not None:
            row = row.where(eligible.loc[dt])
        chosen = row.dropna().nlargest(top).index
        pos.loc[dt] = 0.0
        pos.loc[dt, chosen] = 1.0
    return pos.ffill().fillna(0.0)


def xs_momentum(data, lookback, skip, top):
    c = _panel(data)
    score = c.shift(skip) / c.shift(lookback) - 1
    return _rebalance(score, top)


def xs_low_vol(data, n, top):
    c = _panel(data)
    return _rebalance(-c.pct_change(fill_method=None).rolling(n).std(), top)


def xs_52w_high(data, top):
    c = _panel(data)
    hh = _panel(data, "high").rolling(252, min_periods=200).max()
    return _rebalance(c / hh, top)


def xs_reversal(data, n, top):
    c = _panel(data)
    eligible = c > c.rolling(200, min_periods=200).mean()
    return _rebalance(-c.pct_change(n, fill_method=None), top, every="W", eligible=eligible)


def dual_momentum(data, lookback, risk="NIFTYBEES", alt="GOLDBEES"):
    c = _panel(data)
    out = pd.DataFrame(0.0, index=c.index, columns=c.columns)
    if risk not in c or alt not in c:
        return out
    r = c.pct_change(lookback, fill_method=None)
    pick = pd.Series(np.nan, index=c.index, dtype=object)
    mask = _month_end_mask(c.index)
    for dt in c.index[mask.to_numpy()]:
        rr, ra = r.at[dt, risk], r.at[dt, alt]
        if np.isnan(rr) or np.isnan(ra):
            continue
        best, val = (risk, rr) if rr >= ra else (alt, ra)
        pick[dt] = best if val > 0 else "CASH"
    pick = pick.ffill()
    for sym in (risk, alt):
        out[sym] = (pick == sym).astype(float)
    return out


# ---------------------------------------------------------------- catalog ---
_SRC = {
    "ma": "Brock, Lakonishok & LeBaron (1992), J. Finance: simple technical trading rules",
    "faber": "Faber (2007), A Quantitative Approach to Tactical Asset Allocation (10-month SMA)",
    "macd": "Appel (1979), MACD",
    "turtle": "Faith (2007), Way of the Turtle; Donchian channel breakout",
    "tsmom": "Moskowitz, Ooi & Pedersen (2012), Time Series Momentum, JFE",
    "wilder": "Wilder (1978), New Concepts in Technical Trading Systems (ADX, Parabolic SAR)",
    "supertrend": "Seban, SuperTrend (ATR bands)",
    "ichimoku": "Hosoda, Ichimoku Kinko Hyo",
    "aroon": "Chande (1995), Aroon indicator",
    "keltner": "Keltner (1960) / Raschke ATR channels",
    "bollinger": "Bollinger (2001), Bollinger on Bollinger Bands",
    "hull": "Hull (2005), Hull Moving Average",
    "kama": "Kaufman (1995), Smarter Trading (adaptive moving average)",
    "trix": "Hutson (1983), TRIX",
    "roc": "Price rate-of-change momentum (Jegadeesh & Titman 1993 style)",
    "52w": "George & Hwang (2004), The 52-Week High and Momentum Investing, J. Finance",
    "alignment": "Triple moving-average trend alignment (practitioner rule)",
    "ha": "Heikin-Ashi candle trend (practitioner rule)",
    "chandelier": "LeBeau, Chandelier exit (ATR trailing stop)",
    "lowvol": "Moreira & Muir (2017), Volatility-Managed Portfolios (regime filter)",
    "connors": "Connors & Alvarez (2009), Short Term Trading Strategies That Work",
    "rsi": "Wilder (1978), RSI overbought/oversold",
    "ibs": "Pagonidis (2014), The IBS Effect: Mean Reversion in Equity ETFs",
    "zscore": "Statistical mean reversion (z-score of price vs moving average)",
    "williams": "Williams (1979), %R",
    "stoch": "Lane (1950s), Stochastic oscillator",
    "cci": "Lambert (1980), Commodity Channel Index",
    "reversal": "Jegadeesh (1990) / Lehmann (1990), short-term return reversal",
    "mfi": "Quong & Soudack (1989), Money Flow Index",
    "raschke": "Raschke & Connors (1995), Street Smarts (Turtle Soup)",
    "crabel": "Crabel (1990), Day Trading with Short Term Price Patterns (NR7, inside day)",
    "squeeze": "Bollinger squeeze / Carter (2012) TTM squeeze",
    "gap": "Gap-and-go continuation (practitioner rule)",
    "obv": "Granville (1963), On-Balance Volume",
    "cmf": "Chaikin Money Flow",
    "tom": "Ariel (1987); Lakonishok & Smidt (1988), turn-of-the-month effect",
    "halloween": "Bouman & Jacobsen (2002), The Halloween Indicator, AER",
    "xsmom": "Jegadeesh & Titman (1993), Returns to Buying Winners and Selling Losers",
    "xslowvol": "Blitz & van Vliet (2007); Baker, Bradley & Wurgler (2011), low-volatility anomaly",
    "dualmom": "Antonacci (2014), Dual Momentum Investing",
}


def _add(out, family, category, src, fn, variants, panel=False, universe="stocks"):
    for p in variants:
        suffix = "_".join(str(v).replace(".", "p").replace("-", "m") for v in p.values())
        out.append(StrategySpec(f"{family}_{suffix}" if suffix else family, family, category,
                                _SRC[src], fn, p, panel, universe))


def build_catalog() -> list[StrategySpec]:
    c: list[StrategySpec] = []
    # trend (~45)
    _add(c, "sma_cross", "trend", "ma", sma_cross,
         [dict(fast=f, slow=s) for f, s in [(10, 30), (20, 50), (50, 200), (20, 100)]])
    _add(c, "ema_cross", "trend", "ma", ema_cross,
         [dict(fast=f, slow=s) for f, s in [(9, 21), (12, 26), (20, 100)]])
    _add(c, "above_sma", "trend", "faber", above_sma, [dict(n=n) for n in (50, 100, 200, 210)])
    _add(c, "macd", "trend", "macd", macd_signal,
         [dict(fast=12, slow=26, signal=9), dict(fast=12, slow=26, signal=9, zero_filter=True),
          dict(fast=5, slow=35, signal=5)])
    _add(c, "donchian", "trend", "turtle", donchian,
         [dict(entry=20, exit=10), dict(entry=55, exit=20), dict(entry=100, exit=50)])
    _add(c, "tsmom", "trend", "tsmom", tsmom, [dict(lookback=n) for n in (63, 126, 252)])
    _add(c, "adx", "trend", "wilder", adx_trend,
         [dict(n=14, threshold=20), dict(n=14, threshold=25)])
    _add(c, "supertrend", "trend", "supertrend", supertrend_follow,
         [dict(n=10, mult=3), dict(n=7, mult=2), dict(n=14, mult=3)])
    _add(c, "psar", "trend", "wilder", psar_follow,
         [dict(step=0.02, max_step=0.2), dict(step=0.01, max_step=0.1)])
    _add(c, "ichimoku", "trend", "ichimoku", ichimoku, [dict()])
    _add(c, "aroon", "trend", "aroon", aroon, [dict(n=25, up_level=70, down_level=30)])
    _add(c, "keltner", "trend", "keltner", keltner_breakout, [dict(n=20, mult=2), dict(n=20, mult=1.5)])
    _add(c, "bb_breakout", "trend", "bollinger", bollinger_breakout, [dict(n=20, k=2)])
    _add(c, "hma", "trend", "hull", hma_slope, [dict(n=20), dict(n=55)])
    _add(c, "kama", "trend", "kama", kama_trend, [dict(n=10, fast=2, slow=30)])
    _add(c, "trix", "trend", "trix", trix, [dict(n=15, signal=9)])
    _add(c, "roc", "trend", "roc", roc_momentum, [dict(n=20), dict(n=60)])
    _add(c, "near_52w_high", "trend", "52w", near_52w_high, [dict(pct=5), dict(pct=10)])
    _add(c, "ma_align", "trend", "alignment", ma_alignment, [dict(a=10, b=20, c=50), dict(a=20, b=50, c=200)])
    _add(c, "heikin_ashi", "trend", "ha", heikin_ashi, [dict(streak=2), dict(streak=3)])
    _add(c, "chandelier", "trend", "chandelier", chandelier, [dict(n=22, mult=3)])
    _add(c, "lowvol_trend", "trend", "lowvol", low_vol_trend, [dict(ma=200, vol_n=20)])
    # mean reversion (~30)
    _add(c, "rsi2", "mean_reversion", "connors", rsi2_connors,
         [dict(n=2, entry=10, exit_ma=5), dict(n=2, entry=5, exit_ma=5), dict(n=3, entry=15, exit_ma=5)])
    _add(c, "rsi14", "mean_reversion", "rsi", rsi_oversold,
         [dict(n=14, entry=30, exit=50), dict(n=14, entry=25, exit=55)])
    _add(c, "bb_reversion", "mean_reversion", "bollinger", bollinger_reversion,
         [dict(n=20, k=2), dict(n=20, k=2.5), dict(n=20, k=2, trend=200)])
    _add(c, "ibs", "mean_reversion", "ibs", ibs_reversion,
         [dict(entry=0.2, exit=0.8), dict(entry=0.1, exit=0.7), dict(entry=0.2, exit=0.8, trend=200)])
    _add(c, "down_days", "mean_reversion", "connors", down_days, [dict(n=3), dict(n=4)])
    _add(c, "double_seven", "mean_reversion", "connors", double_seven, [dict(n=7), dict(n=5)])
    _add(c, "zscore", "mean_reversion", "zscore", zscore_reversion,
         [dict(n=20, entry=-2.0), dict(n=10, entry=-1.5)])
    _add(c, "williams_r", "mean_reversion", "williams", williams_r_rev, [dict(n=10, entry=-90, exit=-20)])
    _add(c, "stochastic", "mean_reversion", "stoch", stochastic_rev, [dict(n=14, d=3, entry=20, exit=80)])
    _add(c, "cci", "mean_reversion", "cci", cci_rev, [dict(n=20, entry=-100, exit=0)])
    _add(c, "st_reversal", "mean_reversion", "reversal", short_term_reversal,
         [dict(n=5, drop_pct=5, hold=5), dict(n=3, drop_pct=4, hold=3)])
    _add(c, "cum_rsi", "mean_reversion", "connors", cumulative_rsi, [dict(n=2, days=2, entry=35, exit=65)])
    _add(c, "mfi", "mean_reversion", "mfi", mfi_rev, [dict(n=14, entry=20, exit=50)])
    _add(c, "turtle_soup", "mean_reversion", "raschke", turtle_soup, [dict(n=20, hold=3)])
    # breakout / volatility
    _add(c, "nr7", "breakout", "crabel", nr7_breakout, [dict(n=7, hold=3), dict(n=4, hold=2)])
    _add(c, "inside_day", "breakout", "crabel", inside_day_breakout, [dict(hold=3)])
    _add(c, "squeeze", "breakout", "squeeze", squeeze_breakout, [dict(n=20, k=2, lookback=120)])
    _add(c, "gap_go", "breakout", "gap", gap_continuation, [dict(hold=3)])
    # volume
    _add(c, "obv", "volume", "obv", obv_trend, [dict(n=20, ma=50)])
    _add(c, "cmf", "volume", "cmf", cmf_trend, [dict(n=20, threshold=0.05)])
    # calendar
    _add(c, "turn_of_month", "calendar", "tom", turn_of_month, [dict(before=1, after=3), dict(before=2, after=4)])
    _add(c, "halloween", "calendar", "halloween", halloween, [dict()])
    # calendar + trend rules on index ETFs
    _add(c, "etf_above_sma", "trend", "faber", above_sma, [dict(n=200), dict(n=100)], universe="etfs")
    _add(c, "etf_rsi2", "mean_reversion", "connors", rsi2_connors, [dict(n=2, entry=10, exit_ma=5)], universe="etfs")
    _add(c, "etf_ibs", "mean_reversion", "ibs", ibs_reversion, [dict(entry=0.2, exit=0.8)], universe="etfs")
    _add(c, "etf_turn_of_month", "calendar", "tom", turn_of_month, [dict(before=1, after=3)], universe="etfs")
    _add(c, "etf_donchian", "trend", "turtle", donchian, [dict(entry=55, exit=20)], universe="etfs")
    _add(c, "etf_tsmom", "trend", "tsmom", tsmom, [dict(lookback=252)], universe="etfs")
    _add(c, "etf_supertrend", "trend", "supertrend", supertrend_follow, [dict(n=10, mult=3)], universe="etfs")
    _add(c, "etf_bb_reversion", "mean_reversion", "bollinger", bollinger_reversion,
         [dict(n=20, k=2)], universe="etfs")
    # cross-sectional (portfolio-level)
    _add(c, "xs_momentum", "cross_sectional", "xsmom", xs_momentum,
         [dict(lookback=252, skip=21, top=3), dict(lookback=126, skip=0, top=3),
          dict(lookback=63, skip=0, top=3), dict(lookback=252, skip=21, top=5)], panel=True)
    _add(c, "xs_low_vol_5", "cross_sectional", "xslowvol", xs_low_vol, [dict(n=126, top=5)], panel=True)
    _add(c, "xs_low_vol", "cross_sectional", "xslowvol", xs_low_vol, [dict(n=63, top=3)], panel=True)
    _add(c, "xs_52w_high", "cross_sectional", "52w", xs_52w_high, [dict(top=3)], panel=True)
    _add(c, "xs_reversal", "cross_sectional", "reversal", xs_reversal, [dict(n=5, top=3)], panel=True)
    _add(c, "dual_momentum", "cross_sectional", "dualmom", dual_momentum,
         [dict(lookback=252), dict(lookback=126)], panel=True, universe="etfs")
    return c


def get(strategy_id: str) -> StrategySpec:
    for s in build_catalog():
        if s.id == strategy_id:
            return s
    raise KeyError(strategy_id)
