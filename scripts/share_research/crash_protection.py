"""Can the share portfolios be protected from a 2008-size fall without giving up most of the gain?
python scripts/share_research/crash_protection.py <mcpx-data folder>

FIXED ON 24 DEC 2026, BEFORE ANY RESULT WAS SEEN
Versions   A  hold shares only if the Nifty 50 closed the month above its 200-day average, else cash
           B  half in the learning model, half in the simple rule (30 shares each, monthly)
           C  A and B together
Pass marks against the same portfolio unprotected (B and C: against the simple rule, which has the 2008 loss)
           1. at least 80% of its yearly gain   2. worst fall smaller by at least a third
           3. yearly gain above the Nifty 500 (2012 on; before that the Nifty 50)
Periods    A on the simple rule must pass both from 2006 and from 2012; the rest from 2012 (no earlier model)
Signal     known at the month's last close, traded at the next session's close. Cash earns 6% a year before tax.
Costs      0.38% a side plus Rs 23.6 per share sold, on Rs 3 lakh. No tax, no dividends.
Checks that cannot change the verdict: 150/250-day averages, cash earning nothing, trading later, and the
same number of cash months placed at random (in the same runs), to see whether the timing is better than luck."""
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from simple_rules import S, index_returns, load                                   # noqa: E402

warnings.simplefilter("ignore")
N, KEEP, CAPITAL, FEE = 30, 60, 300_000.0, 23.6
G = {}


def nifty(root) -> tuple[pd.Series, float]:
    """Daily Nifty 50; before February 2012 the fund that tracks it (NIFTYBEES), scaled to join up."""
    x = pd.read_parquet(Path(root) / "nse-daily/data/indices/nifty_50.parquet")
    x["date"] = pd.to_datetime(x["date"])
    idx = x.drop_duplicates("date").set_index("date").sort_index()["close"].astype(float)
    etf = pd.read_parquet(Path(root) / "share-panel/close.parquet", columns=["NIFTYBEES"])["NIFTYBEES"].astype(float).dropna()
    both = pd.concat([idx, etf], axis=1, keys=["i", "e"]).dropna()[:"2014"]
    match = both.resample("ME").last().pct_change().corr().iloc[0, 1]
    old = etf[:idx.index[0]].iloc[:-1] * both["i"].iloc[0] / both["e"].iloc[0]
    return pd.concat([old, idx]), match


def in_market(px: pd.Series, dates, days: int = 200) -> pd.Series:
    return (px > px.rolling(days).mean()).reindex(dates, method="ffill")


def simulate(scores: list, member, fwd, invested=None, cash_yield=S.CASH_YIELD) -> pd.Series:
    """Net monthly returns of equal parts in each score's best 30 shares, trading only the combined difference."""
    held, names, value, rows = {}, [[] for _ in scores], CAPITAL, []
    for d in fwd.index:
        want: dict = {}
        if invested is None or invested.loc[d]:
            for i, sc in enumerate(scores):
                s = sc.loc[d].where(member.loc[d]).dropna().sort_values(ascending=False, kind="stable")
                good = set(s.index[:KEEP])
                keep = [k for k in names[i] if k in good][:N]
                names[i] = keep + [k for k in s.index[:N] if k not in keep][:N - len(keep)]
                for k in names[i]:
                    want[k] = want.get(k, 0) + 1 / N / len(scores)
        else:
            names = [[] for _ in scores]
        change = {k: want.get(k, 0) - held.get(k, 0) for k in set(want) | set(held)}
        sales = sum(-c for c in change.values() if c < 0) * N * len(scores)
        r = fwd.loc[d]
        grow = {k: w * (1 + (r[k] if np.isfinite(r[k]) else 0.0)) for k, w in want.items()}
        total = sum(grow.values()) + (1 - sum(want.values())) * (1 + cash_yield / 12)
        net = total - 1 - sum(map(abs, change.values())) * S.SIDE_COST - sales * FEE / value
        value *= 1 + net
        rows.append(net)
        held = {k: v / total for k, v in grow.items()}
    return pd.Series(rows, fwd.index)


def init(root):
    R, member, fwd = load(root)
    ml = pd.read_pickle(Path(root) / "share-panel/ml_scores_nodeliv.pkl")
    px, match = nifty(root)
    G.update(member=member, fwd=fwd, px=px, match=match, t=ml.index.intersection(fwd.index),
             sc={"L": [ml], "S": [R["mom_adj"]], "B": [ml, R["mom_adj"]]})


def job(a):
    label, key, start, days, cash, seed = a
    fwd = G["fwd"].loc[start:]
    if key != "S":
        fwd = fwd.loc[fwd.index.intersection(G["t"])]
    inv = None
    if days:
        inv = in_market(G["px"], fwd.index, days)
        if seed is not None:                                # same runs of months, moved to a random place
            inv = pd.Series(np.roll(inv.to_numpy(), int(np.random.default_rng(seed).integers(1, len(inv)))), inv.index)
    r = simulate(G["sc"][key], G["member"], fwd, inv, cash)
    return label, r, inv


def show(r):
    x = S.stats(r)
    return float(x["CAGR%"]), float(x["maxDD%"])


if __name__ == "__main__":
    root = sys.argv[1]
    init(root)
    fwd, px = G["fwd"], G["px"]
    print(f"NIFTYBEES against the index, 2012-14: monthly correlation {G['match']:.4f}; history from {px.index[0].date()}")
    Y = S.CASH_YIELD
    main = [("simple 2006", "S", "2006", 0, Y, None), ("A simple 2006", "S", "2006", 200, Y, None),
            ("simple 2012", "S", "2012", 0, Y, None), ("A simple 2012", "S", "2012", 200, Y, None),
            ("learning 2012", "L", "2012", 0, Y, None), ("A learning 2012", "L", "2012", 200, Y, None),
            ("B 2012", "B", "2012", 0, Y, None), ("C 2012", "B", "2012", 200, Y, None)]
    side = [(f"{n} {what}", k, st, d, c, None) for n, k, st in (("A simple 2006", "S", "2006"), ("A learning 2012", "L", "2012"), ("C 2012", "B", "2012"))
            for what, d, c in (("150 days", 150, Y), ("250 days", 250, Y), ("cash earns 0", 200, 0.0))]
    luck = [(n, k, st, 200, Y, i) for n, k, st in (("A simple 2006", "S", "2006"), ("C 2012", "B", "2012")) for i in range(60)]
    with ProcessPoolExecutor(6, initializer=init, initargs=(root,)) as pool:
        res = list(pool.map(job, main + side + luck, chunksize=3))
    X = {n: r for n, r, _ in res[:len(main) + len(side)]}
    n500 = index_returns(root, "nifty_500", fwd).dropna()
    days = px.index
    entry = [px.iloc[min(days.searchsorted(d) + 1, len(days) - 1)] for d in fwd.index]
    n50 = (pd.Series(entry, fwd.index).shift(-1) / pd.Series(entry, fwd.index) - 1).dropna()
    bench = {"2006": n50["2006":], "2012": n500["2012":]}
    print("\nIndex:", {k: show(v) for k, v in bench.items()})
    print(f"\n{'':18}{'gain/yr':>9}{'worst fall':>12}{'keeps':>8}{'fall cut':>10}  verdict")
    base = {"A simple 2006": "simple 2006", "A simple 2012": "simple 2012", "A learning 2012": "learning 2012",
            "B 2012": "simple 2012", "C 2012": "simple 2012"}
    for n, *_ in main:
        g, f = show(X[n])
        line = f"{n:18}{g:9.1f}{f:12.1f}"
        if n in base:
            g0, f0 = show(X[base[n]])
            ok = g >= 0.8 * g0, f >= f0 * 2 / 3, g > show(bench[n[-4:]])[0]
            line += f"{g / g0:8.0%}{1 - f / f0:10.0%}  {'PASS' if all(ok) else 'FAIL'} {dict(zip(('gain', 'fall', 'index'), ok))}"
        print(line)
    print("\nChecks that do not change the verdict")
    for n, *_ in side:
        print(f"  {n:32}", show(X[n]))
    for n in ("A simple 2006", "C 2012"):
        v = np.array([show(r) for m, r, _ in res[len(main) + len(side):] if m == n])
        g, f = show(X[n])
        print(f"  {n}: random timing gain {np.median(v[:, 0]):.1f}, fall {np.median(v[:, 1]):.1f}; the rule beats {np.mean(v[:, 0] < g):.0%} on gain, {np.mean(v[:, 1] < f):.0%} on fall")
    inv = next(i for n, _, i in res if n == "A simple 2006")
    print(f"\nIn cash {1 - inv.mean():.0%} of months; switches a year {inv.astype(int).diff().abs().sum() / len(inv) * 12:.1f}")
    T = pd.DataFrame(X | {"Nifty 500": n500})[[n for n, *_ in main] + ["Nifty 500"]]
    print((T.groupby(T.index.year).apply(lambda x: (1 + x).prod(min_count=1) - 1) * 100).round(0).to_string())
