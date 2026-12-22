"""Official Nifty 500 members only, and capped winners. python scripts/share_research/final_checks.py <mcpx-data folder>"""
import sys
import warnings
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from simple_rules import S, index_returns, load                                   # noqa: E402

warnings.simplefilter("ignore")
root = Path(sys.argv[1])
_, member, fwd = load(root)
sc = pd.read_pickle(root / "share-panel/ml_scores.pkl")
iv = pd.read_csv(root / "index-members/broad/intervals/NIFTY500.csv", parse_dates=["start", "end"])
t = sc.index[sc.index >= "2015-01-01"]
off = pd.DataFrame(False, t, member.columns)
for r in iv.itertuples():
    if r.current_symbol in off:
        off.loc[(t >= r.start) & (pd.isna(r.end) | (t < r.end)), r.current_symbol] = True
m, f = member.loc[t], fwd.loc[t]
print("months from", t[0].date(), "| official members we can rank per month", int((off & m).sum(axis=1).median()))
print("Nifty 500", S.stats(index_returns(root, "nifty_500", f)), "Nifty 50", S.stats(index_returns(root, "nifty_50", f))["CAGR%"])
for k in ("retrained blend", "self-correcting", "frozen blend", "rule: strong 12m, steady"):
    print(k)
    for name, a in {"our top 500": (m, f), "official Nifty 500 only": (off & m, f), "monthly gains capped at 40%": (m, f.clip(upper=0.4))}.items():
        print("   ", name, S.stats(S.simulate(sc[k].loc[t], *a)["net"]))
