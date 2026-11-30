"""Rebuild the November index-derivatives simulation and its CSV outputs.

Usage: python -m trading_bot.research.nov_report <intraday data dir> <output dir>
"""

from __future__ import annotations

import logging
import sys
import warnings
from pathlib import Path

import pandas as pd

from ..config import load_settings
from .index_derivatives import NIFTY, SENSEX, account_path, load_5m, price_trades, signal_trades


def main(data_dir: str, out_dir: str, month_start: str = "2026-11-01", month_end: str = "2026-12-01") -> None:
    logging.disable(logging.WARNING)
    warnings.filterwarnings("ignore")
    D, out = Path(data_dir), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    settings = load_settings()
    vix = load_5m(D / "INDIAVIX_5m.csv")["close"]
    parts = []
    for spec in (NIFTY, SENSEX):
        c = load_5m(D / f"{spec.name}_5m.csv")
        tr = signal_trades(c, settings, spec)
        et = pd.to_datetime(tr["entry_time"])
        tr = tr[(et >= month_start) & (et < month_end)]
        parts.append(price_trades(tr, vix, spec, set(c.index.date), settings.costs))
    T = pd.concat(parts, ignore_index=True)
    T.to_csv(out / "trades.csv", index=False)

    piv = T.pivot_table(index="date", columns="index", values=["fut_pnl", "opt_pnl"], aggfunc="sum").fillna(0)
    piv.columns = [f"{i}_{k.split('_')[0]}" for k, i in piv.columns]
    n = T.groupby(["date", "index"]).size().unstack().fillna(0).astype(int).add_suffix("_trades")
    nifty = load_5m(D / "NIFTY_5m.csv")
    nifty = nifty[(nifty.index >= month_start) & (nifty.index < month_end)]
    g = nifty.groupby(nifty.index.date)
    day = pd.concat([n, piv[["NIFTY_fut", "NIFTY_opt", "SENSEX_fut", "SENSEX_opt"]].round(0)], axis=1)
    day.insert(0, "nifty_day_move", (g["close"].last() - g["open"].first()).round(0))
    day.loc["TOTAL"] = day.sum(numeric_only=True)
    day.to_csv(out / "day_by_day.csv")
    for spec in (NIFTY, SENSEX):
        sub = T[T["index"] == spec.name]
        for comp in (False, True):
            account_path(sub, 10_000, comp, spec.lot).to_csv(
                out / f"account_{spec.name}_{'compound' if comp else 'fixed'}.csv", index=False)
    print(f"Saved to {out}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
