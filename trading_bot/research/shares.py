"""Monthly share-picking lab: point-in-time universe, features, and an after-cost portfolio simulator.

Timing: rank at the close of the last session of a month, trade at the NEXT session's close.
Dead companies stay in: a holding that stops trading is sold at its last price, less an extra 50%
if it had already lost half its value from its one-year high (we probably could not get out).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

UNIVERSE = 500
SIDE_COST = 0.0038       # charges about 0.23% (STT, stamp, brokerage, GST on small orders) + 0.15% slippage
CASH_YIELD = 0.06


def company_columns(columns, isin: pd.DataFrame) -> list[str]:
    """Company shares only. Funds have an ISIN starting INF; companies that died before mid-2011 have none."""
    other = set(isin[~isin["isin"].str.startswith("INE")]["key"])
    funds = {k for k in columns if k.endswith(("BEES", "ETF")) or "GOLD" in k and "SHARE" in k}
    return sorted(set(columns) - other - funds)


def remove_demerger_gaps(close: pd.DataFrame, open_: pd.DataFrame, gap: float = -0.30, near: float = 0.20):
    """A fall of over 30% at the open that then holds is a business split off to shareholders, not a loss.
    (Real collapses such as Satyam or Yes Bank opened near the old price and fell during the day.)"""
    prev = close.ffill().shift(1)
    g = open_ / prev - 1
    hit = (g < gap) & ((close / open_ - 1).abs() < near)
    factor = (1 + g).where(hit, 1.0)
    later = factor[::-1].cumprod()[::-1].shift(-1).fillna(1.0)       # scale the history before each event
    return close * later, hit.stack()[lambda s: s].index


def month_ends(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    s = index.to_series()
    return pd.DatetimeIndex(s.groupby(index.to_period("M")).last())


def features(close, turnover, deliv, raw_close, ends) -> dict[str, pd.DataFrame]:
    px = close.ffill(limit=5)
    ret = px.pct_change(fill_method=None)
    at = lambda f: f.reindex(ends)                                               # noqa: E731
    mkt = ret.mean(axis=1)
    vol = ret.rolling(252, min_periods=150).std()
    f = {"mom1": at(px / px.shift(21) - 1), "mom3": at(px / px.shift(63) - 1), "mom6": at(px.shift(21) / px.shift(126) - 1),
         "mom12": at(px.shift(21) / px.shift(252) - 1), "mom_old": at(px.shift(252) / px.shift(756) - 1),
         "vol1": at(ret.rolling(21, min_periods=15).std()), "vol12": at(vol),
         "max1": at(ret.rolling(21, min_periods=15).max()),
         "high52": at(px / px.rolling(252, min_periods=150).max()),
         "ma200": at(px / px.rolling(200, min_periods=120).mean()),
         "size": at(turnover.rolling(126, min_periods=100).median()),
         "act": at(turnover.rolling(21, min_periods=10).mean() / turnover.rolling(252, min_periods=150).mean()),
         "price": at(raw_close.ffill(limit=5)),
         "deliv": at(deliv.rolling(63, min_periods=30).mean()),
         "deliv_chg": at(deliv.rolling(21, min_periods=10).mean() - deliv.rolling(252, min_periods=120).mean())}
    cov = (ret.mul(mkt, axis=0)).rolling(252, min_periods=150).mean() - ret.rolling(252, min_periods=150).mean().mul(
        mkt.rolling(252).mean(), axis=0)
    f["beta"] = at(cov.div(mkt.rolling(252).var(), axis=0))
    f["mom_adj"] = f["mom12"] / f["vol12"]
    monthly = at(px).pct_change(fill_method=None)
    f["season"] = sum(monthly.shift(12 * k - 1).fillna(0) for k in (1, 2, 3)) / 3       # same calendar month
    return f


def universe(close, turnover, ends, size: int = UNIVERSE) -> pd.DataFrame:
    """The most traded companies over the past six months, as anyone could have listed them on the day."""
    med = turnover.rolling(126, min_periods=100).median().reindex(ends)
    recent = close.notna().rolling(5, min_periods=1).sum().reindex(ends) >= 4
    return med.where(recent).rank(axis=1, ascending=False) <= size


def forward_returns(close, ends, delay: int = 1) -> pd.DataFrame:
    pos = close.index.get_indexer(ends) + delay
    ok = pos < len(close)
    px = close.ffill()
    last = close.apply(pd.Series.last_valid_index)
    dead = last < close.index[-1] - pd.Timedelta(days=30)
    crashed = pd.Series({k: px[k].loc[:last[k]].iloc[-1] < 0.5 * px[k].loc[:last[k]].iloc[-252:].max() for k in dead[dead].index},
                        dtype=bool)
    entry = px.iloc[pos[ok]]
    fwd = entry.shift(-1) / entry - 1
    days = entry.index
    for k in crashed[crashed].index:
        i = days.searchsorted(last[k], side="right") - 1        # the holding month in which trading stopped
        if 0 <= i < len(days) - 1:
            fwd.iloc[i, fwd.columns.get_loc(k)] = (1 + fwd.iloc[i][k]) * 0.5 - 1
    fwd.index = ends[ok]
    return fwd.iloc[:-1]


def rank01(f: pd.DataFrame, member: pd.DataFrame) -> pd.DataFrame:
    return f.where(member).rank(axis=1, pct=True) - 0.5


def simulate(score: pd.DataFrame, member: pd.DataFrame, fwd: pd.DataFrame, n: int = 30, keep: int = 60,
             side_cost: float = SIDE_COST, invested: pd.Series | None = None) -> pd.DataFrame:
    """Equal-weight top n, monthly. A holding is kept while it still ranks in the top `keep`."""
    held: dict = {}
    rows = []
    for d in fwd.index.intersection(score.index):
        s = score.loc[d].where(member.loc[d]).dropna().sort_values(ascending=False, kind="stable")
        share = 1.0 if invested is None else float(invested.loc[d])
        good = set(s.index[:keep])
        names = [k for k in held if k in good][:n]
        names += [k for k in s.index[:n] if k not in names][:n - len(names)]
        want = dict.fromkeys(names, share / n) if share > 0 else {}
        traded = sum(abs(want.get(k, 0) - held.get(k, 0)) for k in set(want) | set(held))
        r = fwd.loc[d]
        grow = {k: w * (1 + (r[k] if np.isfinite(r[k]) else 0.0)) for k, w in want.items()}
        cash = (1 - sum(want.values())) * (1 + CASH_YIELD / 12)
        total = sum(grow.values()) + cash
        rows.append((d, total - 1, total - 1 - traded * side_cost, traded / 2))
        held = {k: v / total for k, v in grow.items()}
    return pd.DataFrame(rows, columns=["date", "gross", "net", "turnover"]).set_index("date")


def stats(r: pd.Series, bench: pd.Series | None = None) -> dict:
    curve = (1 + r).cumprod()
    out = {"CAGR%": round((curve.iloc[-1] ** (12 / len(r)) - 1) * 100, 1),
           "vol%": round(r.std() * 12 ** 0.5 * 100, 1),
           "maxDD%": round((curve / np.maximum(curve.cummax(), 1) - 1).min() * 100, 1)}
    if bench is not None:
        x = (r - bench.reindex(r.index)).dropna()
        out |= {"excess%/yr": round(x.mean() * 1200, 1), "t": round(x.mean() / x.std() * len(x) ** 0.5, 2)}
    return out
