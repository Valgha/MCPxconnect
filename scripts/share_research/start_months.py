"""Start the share portfolio fresh in every month and hold it 1, 2 and 3 years: how often does it lose money or
trail the Nifty 500? python scripts/share_research/start_months.py <mcpx-data folder>

Each start buys everything new, pays all trading costs plus the fixed fee per share sold on Rs 3 lakh, and sells
everything at the end. Uses the live model's scores (no delivery data). Before tax; dividends left out of both sides.
Windows overlap heavily: 3-year results since 2012 hold fewer than five separate periods."""
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from simple_rules import S, index_returns, load                                   # noqa: E402

warnings.simplefilter("ignore")
CAPITAL, FEE, N, YEARS = 300_000.0, 23.6, 30, (1, 2, 3)
G = {}


def init(root):
    R, member, fwd = load(root)
    ml = pd.read_pickle(Path(root) / "share-panel/ml_scores_nodeliv.pkl")
    G.update(member=member, fwd=fwd, sc={"Learning model": ml, "Simple rule": R["mom_adj"].loc[fwd.index]})


def with_fees(r: pd.DataFrame) -> pd.Series:
    """Take off the fixed fee per share sold, which weighs more on a small portfolio."""
    value, out = CAPITAL, []
    for i, (net, turnover) in enumerate(zip(r["net"], r["turnover"])):
        sold = 0 if i == 0 else turnover * N                # the first month only buys
        x = net - sold * FEE / value
        value *= 1 + x
        out.append(x)
    return pd.Series(out, r.index)


def job(a):
    name, i = a
    f = G["fwd"].loc[G["sc"][name].index.intersection(G["fwd"].index)].iloc[i:i + 36]
    r = with_fees(S.simulate(G["sc"][name], G["member"], f))
    curve = CAPITAL * (1 + r).cumprod()
    row = {"rule": name, "start": f.index[0]}
    for y in YEARS:
        if len(r) >= 12 * y:
            c = curve.iloc[:12 * y]
            row[f"r{y}"] = (c.iloc[-1] * (1 - S.SIDE_COST) - N * FEE) / CAPITAL - 1
            row[f"low{y}"] = min(c.min() / CAPITAL - 1, 0)
    return row


def rolling(x: pd.Series, months: int) -> pd.Series:
    v = np.log1p(x).rolling(months).sum().shift(1 - months)
    return np.expm1(v)


def longest(bad: pd.Series) -> tuple[int, str]:
    """Longest run of months below an earlier high, and when it began."""
    best, run, start, when = 0, 0, None, None
    for d, b in bad.items():
        run, start = (run + 1, start if run else d) if b else (0, None)
        if run > best:
            best, when = run, start
    return best, f"{when:%b %Y}" if when is not None else "-"


if __name__ == "__main__":
    root = sys.argv[1]
    init(root)
    fwd, member = G["fwd"], G["member"]
    n500, ew = index_returns(root, "nifty_500", fwd), fwd.where(member).mean(axis=1)
    jobs = [(k, i) for k, s in G["sc"].items() for i in range(len(s.index.intersection(fwd.index)) - 11)]
    with ProcessPoolExecutor(6, initializer=init, initargs=(root,)) as pool:
        T = pd.DataFrame(pool.map(job, jobs, chunksize=8))
    ml0 = G["sc"]["Learning model"].index[0]
    for label, a in {"Learning model, starts from 2012": ("Learning model", ml0),
                     "Simple rule, starts from 2012": ("Simple rule", ml0),
                     "Simple rule, all starts": ("Simple rule", fwd.index[0]),
                     "Learning model, starts from 2020": ("Learning model", pd.Timestamp("2020-01-01"))}.items():
        t = T[(T["rule"] == a[0]) & (T["start"] >= a[1])].set_index("start")
        print(f"\n{label} ({t.index[0]:%b %Y} on)")
        out = {}
        for y in YEARS:
            r = t[f"r{y}"].dropna()
            b, e = rolling(n500, 12 * y).reindex(r.index), rolling(ew, 12 * y).reindex(r.index)
            ok = b.notna()
            out[f"{y}y"] = {"starts": len(r), "lost money %": 100 * (r < 0).mean(), "with index": ok.sum(),
                            "trailed Nifty 500 %": 100 * (r < b)[ok].mean(), "index lost money %": 100 * (b < 0)[ok].mean(),
                            "trailed average share %": 100 * (r < e).mean(),
                            "median total %": 100 * r.median(), "index median %": 100 * b.median(),
                            "worst 10% %": 100 * r.quantile(.1), "worst %": 100 * r.min(), "index worst %": 100 * b.min(),
                            "worst gap to index": 100 * (r - b).min(),
                            "deepest fall below start %": 100 * t[f"low{y}"].min()}
            print(f"  {y}y worst start {r.idxmin():%b %Y}, worst gap start {(r - b).idxmin():%b %Y}")
        print(pd.DataFrame(out).round(0).astype("Int64").to_string())
    print()
    for k, s in G["sc"].items():
        r = with_fees(S.simulate(s, member, fwd))[ml0:]
        c, rel = (1 + r).cumprod(), ((1 + r) / (1 + n500.reindex(r.index))).cumprod()
        print(k, S.stats(r), "| longest below its own high (months)", longest(c < np.maximum(c.cummax(), 1)),
              "| longest behind the index after a lead", longest(rel < np.maximum(rel.cummax(), 1)),
              "| now below high", round((c.iloc[-1] / c.max() - 1) * 100), "%")
        # check: a fresh start should track the same months of one continuous run
        f = T[T["rule"] == k].set_index("start")["r1"].dropna()
        j = pd.concat([f, rolling(r, 12)], axis=1).dropna()
        print("   fresh start vs continuous run, 1y: correlation", round(j.corr().iloc[0, 1], 3), "average gap", round((j.iloc[:, 0] - j.iloc[:, 1]).mean() * 100, 1))
    print("Nifty 500", S.stats(n500[ml0:]), "| average share, no costs", S.stats(ew[ml0:]), "| last month", fwd.index[-1].date())
    r1 = T[T["rule"] == "Learning model"].set_index("start")["r1"].dropna()
    b = rolling(n500, 12).reindex(r1.index)
    g = pd.DataFrame({"lost": r1 < 0, "trailed": r1 < b})
    print("\nLearning model, 1-year results by year of start (%)\n", (g.groupby(g.index.year).mean() * 100).round(0).astype(int).T.to_string())
