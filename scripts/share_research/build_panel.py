"""Turn the per-company files into date x company tables (adjusted close/open, rupee turnover, delivery)
and check them. Run: python scripts/share_research/build_panel.py <mcpx-data folder>"""
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

root = Path(sys.argv[1])
src, out = root / "nse-daily" / "data", root / "share-panel"
out.mkdir(exist_ok=True)
t0 = time.time()
master = pd.read_parquet(src / "symbol_master.parquet")
print(master.head(2).T.to_string())
files = [f for f in sorted((src / "store").glob("*.parquet")) if not f.stem.endswith("_sme")]
COLS = ["date", "key", "isin", "series", "open", "high", "low", "close", "volume", "turnover", "deliv_pct", "adj_factor"]
have = pq.read_schema(files[0]).names
print("columns", have)
cols = [c for c in COLS if c in have]


def read(f):
    d = pq.read_table(f, columns=cols).to_pandas()
    d["key"] = f.stem.upper()
    return d


with ThreadPoolExecutor(6) as ex:
    df = pd.concat(ex.map(read, files), ignore_index=True)
df["date"] = pd.to_datetime(df["date"])
print("rows", len(df), "companies", df["key"].nunique(), df["date"].min().date(), df["date"].max().date(), f"{time.time()-t0:.0f}s")
print("duplicate company-days", int(df.duplicated(["key", "date"]).sum()),
      "| bad prices", int(((df["close"] <= 0) | (df["high"] < df["low"]) | (df["close"] > df["high"] * 1.001) | (df["close"] < df["low"] * 0.999)).sum()))
df = df.drop_duplicates(["key", "date"])
for name, s in {"close": df["close"] / df["adj_factor"], "open": df["open"] / df["adj_factor"],
                "raw_close": df["close"], "turnover": df["turnover"], "deliv": df["deliv_pct"]}.items():
    w = pd.DataFrame({"date": df["date"], "key": df["key"], "v": s.astype("float32")}).pivot(index="date", columns="key", values="v")
    w.to_parquet(out / f"{name}.parquet")
isin = df.dropna(subset=["isin"]).drop_duplicates(["key", "isin"])[["key", "isin"]]
isin.to_parquet(out / "isin.parquet")
print(f"saved {time.time()-t0:.0f}s")
