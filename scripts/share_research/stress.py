"""Try to break the learning model and the best simple rule. python scripts/share_research/stress.py <mcpx-data folder>"""
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from simple_rules import S, index_returns, load                                   # noqa: E402

warnings.simplefilter("ignore")
root = Path(sys.argv[1]); P = root / "share-panel"
R, member, fwd = load(root)
sc = pd.read_pickle(P / "ml_scores.pkl")
t = sc.index
member, fwd = member.loc[t], fwd.loc[t]
M = {"ML retrained": sc["retrained blend"], "ML self-correcting": sc["self-correcting"], "ML frozen": sc["frozen blend"],
     "strong+steady": sc["rule: strong 12m, steady"]}
n50, n500 = index_returns(root, "nifty_50", fwd), index_returns(root, "nifty_500", fwd)
read = lambda n, c=None: pd.read_parquet(P / f"{n}.parquet", columns=c).astype("float64")     # noqa: E731
cols = list(member.columns)
close, _ = S.remove_demerger_gaps(read("close", cols), read("open", cols))
ends = S.month_ends(close.index)
with ThreadPoolExecutor(3) as ex:
    late = dict(zip((3, 6, 11), ex.map(lambda k: S.forward_returns(close, ends, k), (3, 6, 11))))
sim = lambda k, m=member, f=fwd, **a: S.simulate(M[k], m, f, **a)                 # noqa: E731
big = {n: member & (R["size"].loc[t].where(member).rank(axis=1, ascending=False) <= n) for n in (200, 100)}
tests = {"base": {}, "15 shares": dict(n=15, keep=30), "50 shares": dict(n=50, keep=100), "no buffer": dict(keep=30),
         "largest 200 only": dict(m=big[200]), "largest 100 only": dict(m=big[100]),
         "3x costs": dict(side_cost=3 * S.SIDE_COST)}
tests |= {f"trade {k - 1} sessions later": dict(f=v.reindex(t).dropna(how="all")) for k, v in late.items()}
print("CAGR% (worst fall%) by test, Jan 2012 - Sep 2026")
tab = {}
for name, a in tests.items():
    tab[name] = {k: "{CAGR%} ({maxDD%})".format(**S.stats(sim(k, **a)["net"])) for k in M}
print(pd.DataFrame(tab).T.to_string())
base = {k: sim(k)["net"] for k in M}
A = pd.DataFrame(base | {"Nifty 50": n50, "Nifty 500": n500})
print("\nyear by year %\n", (A.groupby(A.index.year).apply(lambda x: (1 + x).prod() - 1) * 100).round(0).astype("Int64").to_string())
c = A.dropna()
print("\nsame months from", c.index[0].date(), {k: S.stats(c[k])["CAGR%"] for k in c})
for m in (12, 24, 36):
    print(f"last {m} months total%", ((1 + A.tail(m)).prod() - 1).mul(100).round(1).to_dict())
rng = np.random.default_rng(0)
L = np.log1p(c)
def boot(d, block=6):
    n = len(d); st = rng.integers(0, n - block, (4000, n // block + 1))
    return d.to_numpy()[(st[..., None] + np.arange(block)).reshape(4000, -1)[:, :n]].mean(1) * 1200
print("\nedge per year (95% range, chance it is above zero)")
for a, b in (("ML retrained", "Nifty 500"), ("strong+steady", "Nifty 500"), ("ML retrained", "ML frozen"), ("ML self-correcting", "ML retrained"), ("ML retrained", "strong+steady")):
    for lab, d in (("all", L[a] - L[b]), ("since 2020", (L[a] - L[b])["2020":])):
        x = boot(d); print(f"  {a} minus {b:14} {lab:10} {d.mean()*1200:5.1f}  [{np.percentile(x,2.5):.1f}, {np.percentile(x,97.5):.1f}]  {np.mean(x>0):.0%}")
print("\nafter tax (20% on each year's gains, losses carried; index 12.5% once at the end)")
for k in A:
    y = c[k].groupby(c.index.year).apply(lambda x: (1 + x).prod() - 1); v, loss = 1.0, 0.0
    if k.startswith("Nifty"):
        v = (1 + y).prod(); v -= 0.125 * (v - 1)
    else:
        for g in y:
            gain = v * g; tax = 0.2 * max(0, gain - loss); loss = max(0, loss - gain); v += gain - tax
    print(f"  {k:20} {100 * (v ** (12 / len(c)) - 1):.1f}%")
mom = index_returns(root, "nifty200_momentum_30", fwd).dropna()
print("\ncorrelation with the official momentum index", {k: round(base[k].reindex(mom.index).corr(mom), 2) for k in base},
      "| same months CAGR", {k: S.stats(base[k].reindex(mom.index))["CAGR%"] for k in base} | {"index": S.stats(mom)["CAGR%"]})
turn = sim("ML retrained")["turnover"].mean()
print("\nfixed fees: about", round(turn * 30, 1), "sales a month x Rs 24 depository charge =", {f"Rs {c:,}": f"{turn*30*24*12/c*100:.1f}%/yr" for c in (10000, 50000, 100000, 300000, 1000000)})
