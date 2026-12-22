"""Run the paper-trading engine over past months and compare it with the backtest it is meant to follow.
python scripts/share_research/replay_paper.py <mcpx-data folder>"""
import sys
import warnings
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from simple_rules import S, load                                                   # noqa: E402
from trading_bot.config import load_settings                                       # noqa: E402
from trading_bot.execution import shares_paper as SP                               # noqa: E402

warnings.simplefilter("ignore")
root = Path(sys.argv[1]); P = root / "share-panel"
R, member, fwd = load(root)
ml = pd.read_pickle(P / "ml_scores_nodeliv.pkl")
t = ml.index[ml.index >= "2023-01-01"]
cols = list(member.columns)
rd = lambda n: pd.read_parquet(P / f"{n}.parquet", columns=cols).astype(float).loc["2022-12-01":]     # noqa: E731
close, open_ = rd("close"), rd("open")
px = close.ffill(limit=5)
costs = load_settings().costs
for name, sc in {"learning": ml.loc[t], "strong_steady": R["mom_adj"].loc[t]}.items():
    for cap in (300_000, 5_000_000):
        book, days = SP.Portfolio(cap, cap), []
        for d in t:
            f = close.index[close.index.get_loc(d) + 1]
            s = sc.loc[d].where(member.loc[d]).dropna()
            tg = SP.select(s, book.holdings, px.loc[d], book.value() / SP.SHARES)
            bars = {k: pd.DataFrame({"open": open_[k], "close": close[k], "volume": 1.0}).dropna() for k in set(tg) | set(book.holdings)}
            SP.roll_forward(book, bars, f)
            days.append((d, book.value()))
            SP.fill(book, tg, bars, f, costs)
        v = pd.Series(dict(days)); paper = v.shift(-1) / v - 1
        bt = S.simulate(sc, member.loc[t], fwd.loc[t])["net"]
        j = pd.concat([paper, bt], axis=1, keys=["paper", "backtest"]).dropna()
        print(f"{name:14} Rs {cap:>9,}  {len(j)} months  CAGR paper {S.stats(j['paper'])['CAGR%']}  backtest {S.stats(j['backtest'])['CAGR%']}"
              f"  monthly correlation {j.corr().iloc[0, 1]:.3f}  charges {sum(x['charges'] for x in book.trades) / cap * 12 / len(j):.1%}/yr"
              f"  trades/month {len(book.trades) / len(j):.0f}  cash left {book.cash / book.value():.1%}")
