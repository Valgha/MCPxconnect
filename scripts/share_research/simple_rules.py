"""Eight fixed, well-known share rules, 30 shares, monthly, after costs - against Nifty, the average share and
random portfolios. python scripts/share_research/simple_rules.py <mcpx-data folder>"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from trading_bot.research import shares as S                                      # noqa: E402


def load(root):
    m = pd.read_parquet(Path(root) / "share-panel" / "monthly.parquet")
    m = m[m["mom12"].notna()]
    W = {c: m[c].unstack() for c in m}
    member = W["price"].notna()
    fwd = W.pop("fwd").dropna(how="all")
    keep = member.sum(axis=1)[lambda s: s > 200].index
    return {k: S.rank01(v, member).loc[keep] for k, v in W.items()}, member.loc[keep], fwd.loc[fwd.index.intersection(keep)]


def index_returns(root, name, fwd):
    x = pd.read_parquet(Path(root) / "nse-daily/data/indices" / f"{name}.parquet")
    x["date"] = pd.to_datetime(x["date"])
    c = x.drop_duplicates("date").set_index("date").sort_index()["close"].astype(float)
    days = pd.read_parquet(Path(root) / "share-panel/close.parquet", columns=["RELIANCE"]).index
    e = pd.DatetimeIndex([days[days.get_loc(d) + 1] for d in fwd.index])
    v = c.reindex(e, method="ffill", limit=3).to_numpy()
    nxt = days[days.get_loc(S.month_ends(days)[S.month_ends(days).get_loc(fwd.index[-1]) + 1]) + 1]
    v = np.r_[v, c.reindex([nxt], method="ffill", limit=3).to_numpy()]
    return pd.Series(v[1:] / v[:-1] - 1, fwd.index)


def rules(R):
    z = lambda k, s=1: R[k].fillna(0) * s                                         # noqa: E731
    return {"strong 12m": z("mom12"), "strong 6m": z("mom6"), "strong 12m, steady": z("mom_adj"),
            "near 1y high": z("high52"), "low risk": z("vol12", -1), "strong + low risk": z("mom_adj") + z("vol12", -1),
            "last month's losers": z("mom1", -1), "small (least traded)": z("size", -1)}


def rand(a):
    member, fwd, seed = a
    r = np.random.default_rng(seed)
    base = pd.Series(r.random(member.shape[1]), member.columns)
    sc = pd.DataFrame(np.cumsum(r.normal(0, 0.12, member.shape), 0) + base.to_numpy(), member.index, member.columns)
    return S.simulate(sc, member, fwd)["net"]


if __name__ == "__main__":
    root = sys.argv[1]
    R, member, fwd = load(root)
    ew = fwd.where(member).mean(axis=1)
    out, series = [], {}
    for k, sc in rules(R).items():
        s = S.simulate(sc, member, fwd)
        series[k] = s["net"]
        dbl = S.simulate(sc, member, fwd, side_cost=2 * S.SIDE_COST)["net"]
        out.append({"rule": k, **S.stats(s["net"], ew), "2006-15": S.stats(s["net"][:"2015"])["CAGR%"],
                    "2016-26": S.stats(s["net"]["2016":])["CAGR%"], "turn/mo%": round(s["turnover"].mean() * 100),
                    "CAGR 2x cost": S.stats(dbl)["CAGR%"]})
    with ProcessPoolExecutor(6) as p:
        rn = list(p.map(rand, [(member, fwd, i) for i in range(200)], chunksize=10))
    c = np.array([S.stats(x)["CAGR%"] for x in rn])
    print("months", len(fwd), fwd.index[0].date(), fwd.index[-1].date())
    t = pd.DataFrame(out).set_index("rule")
    t["beats random%"] = [round((c < v).mean() * 100) for v in t["CAGR%"]]
    print(t.to_string())
    print("random 30-share portfolios: median", np.median(c), "5-95%", np.percentile(c, [5, 95]).round(1))
    print("average share, no costs", S.stats(ew), "2016-26", S.stats(ew["2016":]))
    for n in ("nifty_50", "nifty_500", "nifty200_momentum_30", "nifty500_momentum_50"):
        try:
            x = index_returns(root, n, fwd).dropna()
            print(f"{n:24} from {x.index[0].date()}", S.stats(x), "2016-26", S.stats(x["2016":])["CAGR%"] if len(x["2016":]) > 120 else "")
        except (FileNotFoundError, KeyError) as e:
            print(n, "unavailable", e)
    pd.DataFrame(series).to_parquet(Path(root) / "share-panel/simple_net.parquet")
