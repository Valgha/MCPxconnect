"""Monthly features, universe and next-month returns. python scripts/share_research/build_features.py <mcpx-data folder>"""
import sys
import warnings
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from trading_bot.research import shares as S                                      # noqa: E402

warnings.simplefilter("ignore")
P = Path(sys.argv[1]) / "share-panel"
read = lambda n: pd.read_parquet(P / f"{n}.parquet").astype("float64")            # noqa: E731
close, open_, tv = read("close"), read("open"), read("turnover")
cols = S.company_columns(close.columns, pd.read_parquet(P / "isin.parquet"))
close, open_, tv = close[cols], open_[cols], tv[cols]
close, hits = S.remove_demerger_gaps(close, open_)
ends = S.month_ends(close.index)
member = S.universe(close, tv, ends)
print("companies", len(cols), "| split-off gaps removed", len(hits))
near = [(d.date().isoformat(), k) for d, k in hits if member[k].loc[:d].tail(1).any()]
print("in the universe:", near)
f = S.features(close, tv, read("deliv")[cols], read("raw_close")[cols], ends)
fwd = S.forward_returns(close, ends)
print("extra-loss deaths applied; worst months", fwd.where(member.reindex(fwd.index)).stack().nsmallest(8).round(2).to_dict())
long = pd.concat({k: v.where(member).stack() for k, v in f.items()}, axis=1)
long["fwd"] = fwd.where(member.reindex(fwd.index)).stack().reindex(long.index)
long.index.names = ["date", "key"]
long.to_parquet(P / "monthly.parquet")
print(long.shape, "months", long.index.get_level_values(0).nunique())
print(long.groupby(level=0).size().iloc[[0, 12, 60, -1]])
