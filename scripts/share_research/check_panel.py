"""Checks the share panel against independent prices. python scripts/share_research/check_panel.py <mcpx-data folder>"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(sys.argv[1]); P = root / "share-panel"
c = pd.read_parquet(P / "close.parquet").astype(float)
tv = pd.read_parquet(P / "turnover.parquet")
isin = pd.read_parquet(P / "isin.parquet")
eq = sorted(set(isin[isin["isin"].str.startswith("INE")]["key"]))
print("company shares (ISIN INE...)", len(eq), "of", c.shape[1])
c, tv = c[eq], tv[eq]
# 1. against the prices we already had
rows = []
for f in sorted(Path("data/daily").glob("*.csv")):
    k = f.stem
    if k in c:
        d = pd.read_csv(f, index_col=0, parse_dates=True); d.columns = [x.lower() for x in d.columns]
        d.index = pd.to_datetime(d.index).tz_localize(None).normalize()
        a, b = c[k].dropna().pct_change(), d["close"].astype(float).pct_change()
        j = pd.concat([a, b], axis=1, keys=["a", "b"]).dropna()
        rows.append((k, len(j), j.corr().iloc[0, 1], (j["a"] - j["b"]).abs().gt(0.02).sum()))
r = pd.DataFrame(rows, columns=["key", "days", "corr", "days_off_2pct"]).set_index("key")
print("\ncompared", len(r), "shares; median return correlation", round(r["corr"].median(), 4), "\nworst:\n", r.sort_values("corr").head(6).to_string())
# 2. universe and jumps inside it
med = tv.rolling(126, min_periods=100).median()
month = c.index.to_series().groupby(c.index.to_period("M")).last()
rank = med.loc[month].rank(axis=1, ascending=False)
top = (rank <= 500)
print("\ncompanies ranked per year", {y: int(g.sum(axis=1).median()) for y, g in top.groupby(top.index.year)})
member = top.reindex(c.index, method="ffill").fillna(False).astype(bool)
ret = c.ffill().pct_change().where(c.notna())
big = ret.where(member).stack()
big = big[(big > 0.45) | (big < -0.40)]
print("\nmoves beyond +45%/-40% inside the top 500:", len(big), "\n", big.sort_values().round(2).to_string()[:2600])
# 3. dead companies
last = c.apply(pd.Series.last_valid_index)
dead = last[last < c.index[-1] - pd.Timedelta(days=30)]
was = top.any()
print("\nstopped trading:", len(dead), "| of those once in the top 500:", int(was[dead.index].sum()))
for k in ("DHFL", "RCOM", "JETAIRWAYS", "SATYAMCOMP", "VIDEOIND", "HDFC", "MINDTREE"):
    if k in c: s = c[k].dropna(); print(f"  {k:11} peak {s.max():9.1f} last {s.iloc[-1]:8.2f} on {s.index[-1].date()}")
# 4. against the official Nifty 500 lists
iv = pd.read_csv(root / "index-members/broad/intervals/NIFTY500.csv", parse_dates=["start", "end"])
for d in ("2016-06-30", "2020-06-30", "2025-06-30"):
    d = pd.Timestamp(d); m = set(iv[(iv["start"] <= d) & (iv["end"].isna() | (iv["end"] > d))]["current_symbol"])
    t = top.loc[:d].iloc[-1]; t = set(t[t].index)
    print(d.date(), "official", len(m), "| have prices for", len(m & set(c.columns)), "| in our top 500", len(m & t), "| missing e.g.", sorted(m - set(c.columns))[:6])
