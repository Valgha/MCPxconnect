"""Which kinds of strategy work in rising, sideways and falling markets? (NIFTY, held for days)

python -m trading_bot.research.regimes

Market type is known at each day's close only: 100-day return divided by its expected random size
(daily volatility x sqrt(100)); above +0.5 = bull, below -0.5 = bear, else sideways.
Only closes are used (ETF opens/highs/lows contain bad prints): a signal at one close is filled
at the NEXT close, a full day later. All parameters are common published values,
fixed before looking at results. Returns are measured over the 6.5% a year that cash would earn,
which is also what a futures position pays in carry.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import ROOT
from .evaluate import deflated_sharpe, expected_max_sharpe

CASH = 0.065 / 250
FUT_COST = 0.0005            # per side: STT 0.05% on sells (half per side), charges, 0.02% slippage
ETF_COST = 0.0016            # per side: delivery STT 0.1%, stamp, exchange, 0.05% slippage
ROLL_COST = 2 * FUT_COST / 21      # futures are rolled monthly


def market_type(c: pd.Series) -> pd.Series:
    r = np.log(c).diff()
    z = np.log(c / c.shift(100)) / (r.rolling(100).std() * 10)
    return pd.Series(np.select([z.isna(), z > 0.5, z < -0.5], ["", "bull", "bear"], "sideways"), c.index)


def rsi(c: pd.Series, n: int) -> pd.Series:
    d = c.diff()
    up, dn = (x.ewm(alpha=1 / n, adjust=False).mean() for x in (d.clip(lower=0), -d.clip(upper=0)))
    return 100 * up / (up + dn).replace(0, np.nan)


def hold(enter: pd.Series, leave: pd.Series) -> pd.Series:
    """1 from `enter` until `leave` (leave wins)."""
    s = pd.Series(np.nan, enter.index)
    s[enter] = 1.0
    s[leave] = 0.0
    return s.ffill().fillna(0.0)


def positions(c: pd.Series) -> dict[str, pd.Series]:
    """Wanted position after each close: +1 long, -1 short, 0 out."""
    kind, sma = market_type(c), {n: c.rolling(n).mean() for n in (5, 50, 200)}
    up = c > sma[200]
    known = sma[200].notna()
    p = {"trend: above 200-day average": (up & known).astype(float),
         "trend: 50 above 200-day average": ((sma[50] > sma[200]) & known).astype(float)}
    for n in (63, 126, 252):
        p[f"trend: {n}-day return positive"] = (c > c.shift(n)).astype(float)
    p["trend: 55-day breakout, 20-day exit"] = hold(c > c.rolling(55).max().shift(), c < c.rolling(20).min().shift())
    down = hold(c < c.rolling(55).min().shift(), c > c.rolling(20).max().shift())
    r2 = rsi(c, 2)
    dip, rip = hold(r2 < 10, c > sma[5]), hold(r2 > 90, c < sma[5])
    p["dip: buy 2-day oversold"] = dip
    p["dip: buy 2-day oversold, above 200-day"] = hold((r2 < 10) & up, c > sma[5])
    p["dip: buy after 3 falls, sell after a rise"] = hold((c.diff() < 0).rolling(3).sum() == 3, c.diff() > 0)
    p["short: 55-day breakdown, 20-day exit"] = -down
    p["short: below 200-day average"] = -((~up) & known).astype(float)
    p["short: sell 2-day overbought, below 200-day"] = -hold((r2 > 90) & ~up & known, c < sma[5])
    p["both: above/below 200-day average"] = p["trend: above 200-day average"] + p["short: below 200-day average"]
    p["both: 2-day reversal"] = dip - rip
    month_end = pd.Series(c.index.to_period("M"), c.index)
    left = month_end.groupby(month_end).cumcount(ascending=False)
    n_in = month_end.groupby(month_end).cumcount()
    p["calendar: turn of month"] = ((left <= 1) | (n_in <= 1)).astype(float)   # month length is known in advance
    p["bull only: hold"] = (kind == "bull").astype(float)
    p["bull or sideways: hold"] = kind.isin(["bull", "sideways"]).astype(float)
    p["sideways only: 2-day reversal"] = (dip - rip).where(kind == "sideways", 0.0)
    p["bear only: short"] = -(kind == "bear").astype(float)
    p["switch: long in bull, reversal in sideways, out in bear"] = pd.Series(
        np.select([kind == "bull", kind == "sideways"], [1.0, dip - rip], 0.0), c.index)
    p["switch: long in bull, reversal in sideways, short in bear"] = pd.Series(
        np.select([kind == "bull", kind == "sideways", kind == "bear"], [1.0, dip - rip, -1.0], 0.0), c.index)
    p["BENCHMARK: buy and hold"] = pd.Series(1.0, c.index)
    return p


def excess_returns(c: pd.Series, want: pd.Series, cost: float, roll: float = 0.0) -> pd.Series:
    """Daily return over cash; a position decided at a close is taken at the following close."""
    held, before = want.shift(2).fillna(0.0), want.shift(3).fillna(0.0)
    return held * (c.pct_change().fillna(0.0) - CASH) - (held - before).abs() * cost - held.abs() * roll


def summary(r: pd.Series) -> dict:
    eq = (1 + r).cumprod()
    return {"yr%": (eq.iloc[-1] ** (250 / len(r)) - 1) * 100, "sharpe": r.mean() / r.std() * math.sqrt(250) if r.std() else 0,
            "maxDD%": (eq / eq.cummax() - 1).min() * 100}


def study(c: pd.Series, cost: float = FUT_COST, roll: float = ROLL_COST, start: int = 252) -> pd.DataFrame:
    kind = market_type(c).shift(1)          # yesterday's label: what you'd have known
    P = positions(c)
    R = {n: excess_returns(c, w, cost, roll).iloc[start:] for n, w in P.items()}
    daily = {n: r.mean() / r.std() if r.std() else 0.0 for n, r in R.items()}
    bar = expected_max_sharpe(float(np.var(list(daily.values()))), len(R))
    rows = []
    for n, r in R.items():
        half = len(r) // 2
        k = kind.loc[r.index]
        a = r.to_numpy()
        z = (a - a.mean()) / a.std() if a.std() else a
        rows.append({"strategy": n, **summary(r), "1st half": summary(r.iloc[:half])["sharpe"],
                     "2nd half": summary(r.iloc[half:])["sharpe"],
                     **{f"{m}%/yr": r[k == m].mean() * 25000 for m in ("bull", "sideways", "bear")},
                     "changes/yr": P[n].diff().abs().iloc[start:].sum() / len(r) * 250,
                     "p_real": deflated_sharpe(daily[n], bar, len(r), float((z ** 3).mean()), float((z ** 4).mean()))})
    return pd.DataFrame(rows).sort_values("sharpe", ascending=False)


def rotation(closes: pd.DataFrame, cost: float = ETF_COST) -> dict[str, pd.Series]:
    """Monthly ETF switching; plain daily returns, cash earns nothing. Decided at month-end, traded a day later."""
    r = closes.pct_change().fillna(0.0)
    last = closes.index.to_series().groupby(closes.index.to_period("M")).last()
    out = {}
    for n in (63, 126, 252):
        mom = (closes / closes.shift(n) - 1).loc[last]
        best = mom.fillna(-1).idxmax(axis=1)
        w = pd.DataFrame({k: (best == k) & (mom[k] > 0) for k in closes}, dtype=float)
        out[f"hold strongest ETF by {n}-day return, cash if all falling"] = w
    out["half Nifty, half gold, rebalanced monthly"] = pd.DataFrame(
        {k: 0.5 if k in ("NIFTYBEES", "GOLDBEES") else 0.0 for k in closes}, index=last)
    out["Nifty above 200-day average, else gold"] = pd.DataFrame(
        {k: ((closes["NIFTYBEES"] > closes["NIFTYBEES"].rolling(200).mean()).loc[last] == (k == "NIFTYBEES"))
         .astype(float) if k in ("NIFTYBEES", "GOLDBEES") else 0.0 for k in closes}, index=last)
    res = {}
    for name, w in out.items():
        held = w.reindex(closes.index).ffill().shift(2).fillna(0.0)
        res[name] = (held * r).sum(axis=1) - held.diff().abs().sum(axis=1).fillna(0.0) * cost
    for k in closes:
        res[f"BENCHMARK: hold {k}"] = r[k]
    return res


def main() -> None:
    from .daily_data import load_daily

    pd.set_option("display.width", 250)
    data = load_daily()
    c = data["NIFTYBEES"]["close"]
    k = market_type(c)
    nxt = c.pct_change().shift(-1)
    print("Market types", k[k != ""].value_counts(normalize=True).round(2).to_dict())
    print("Next-day return %/yr", (nxt.groupby(k).mean() * 25000).round(1).to_dict(),
          "volatility %", (nxt.groupby(k).std() * 1581).round(1).to_dict())
    print(f"\nNIFTY as futures, {c.index[252].date()} to {c.index[-1].date()}, return over cash, after costs")
    print(study(c).round(2).to_string(index=False))
    closes = pd.DataFrame({n: data[n]["close"] for n in ("NIFTYBEES", "JUNIORBEES", "BANKBEES", "GOLDBEES")}).dropna()
    rows = []
    for name, r in rotation(closes).items():
        r = r.iloc[252:]
        half = len(r) // 2
        x = r - CASH
        rows.append({"ETF plan": name, **summary(r), "sharpe over cash": summary(x)["sharpe"],
                     "1st half yr%": summary(r.iloc[:half])["yr%"], "2nd half yr%": summary(r.iloc[half:])["yr%"]})
    print("\nETFs bought with cash (delivery), after costs")
    print(pd.DataFrame(rows).drop(columns="sharpe").round(2).to_string(index=False))


if __name__ == "__main__":
    main()
