"""Can machine learning trade the index after costs? Walk-forward test, all settings fixed in advance.

  hour   every 15-min bar: predict the next 60 minutes, trade when the forecast beats the cost
  day    every 15-min bar: the same, held to 15:15
  filter take only those trades of the 10 rule-based signals that the model expects to profit
  night  15:15 bar: predict to the next session's 15:15 (one futures lot held overnight)

Each test year (2023-2026) is predicted by a model trained only on earlier years. Controls: shuffled
answers (must find nothing) and a planted weak signal (must be found).

python scripts/ml_research/nifty_ml.py --data-dir data/intraday
"""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from trading_bot.config import load_settings                                    # noqa: E402
from trading_bot.research.ml import BoostedTrees, Ridge                          # noqa: E402
from trading_bot.scalp.candidates import EXITS, FAMILIES, _ema, _rsi             # noqa: E402
from trading_bot.scalp.lab import load                                           # noqa: E402
from trading_bot.scalp.sim import simulate                                       # noqa: E402

LOT_VALUE = 65 * 25500          # about one NIFTY lot today, to show results in rupees
YEARS = (2023, 2024, 2025, 2026)


def features(b) -> pd.DataFrame:
    s = pd.Series(b.c)
    day = pd.Series(b.day)
    atr = np.where(b.atr > 0, b.atr, np.nan)
    first_open = pd.Series(b.o).groupby(day).transform("first").to_numpy()
    hi = pd.Series(b.h).groupby(day).cummax().to_numpy()
    lo = pd.Series(b.l).groupby(day).cummin().to_numpy()
    close = s.groupby(day).last()
    vix_close = pd.Series(b.vix).groupby(day).last()
    prev = lambda x: x.shift(1).to_numpy()[b.day]                                # noqa: E731
    f = {f"ret{k}": (s - s.shift(k)).to_numpy() / atr for k in (1, 2, 4, 8, 16, 25)}
    f |= {"day_move": (b.c - first_open) / atr, "gap": b.gap, "er": b.er,
          "vs_avg": (b.c - b.twap) / atr, "z_avg": (b.c - b.twap) / np.where(b.twap_sd > 0, b.twap_sd, np.nan),
          "range_pos": (b.c - lo) / np.where(hi > lo, hi - lo, np.nan), "range": (hi - lo) / atr,
          "body": (b.c - b.o) / atr, "vol": atr / b.c, "minute": b.minute.astype(float),
          "weekday": b.ts.dayofweek.to_numpy(float), "rsi": _rsi(b.c, 7),
          "ema": (_ema(b.c, 9) - _ema(b.c, 21)) / atr, "vix": b.vix, "vix_chg": b.vix / prev(vix_close) - 1}
    for k in (1, 5, 20, 60):
        f[f"d{k}"] = prev(close / close.shift(k) - 1)
    f["d200"] = prev(close / close.rolling(200, min_periods=100).mean() - 1)
    return pd.DataFrame(f)


def rows_for(b, task) -> pd.DataFrame:
    """One row per possible trade: bar index, exit bar, side (0 = model decides), gross return."""
    n = len(b)
    i = np.arange(n - 1)
    same = b.day[i + 1] == b.day[i]
    if task in ("hour", "day"):
        i = i[same & (b.minute[i + 1] < 15 * 60) & (i > 100)]
        ends = np.r_[b.boundaries, n - 1]
        x = np.minimum(ends[np.searchsorted(ends, i + 1, side="right")], n - 1)
        if task == "hour":
            x = np.minimum(x, i + 5)
        ok = b.day[x] == b.day[i]
        i, x = i[ok], x[ok]
        return pd.DataFrame({"i": i, "x": x, "side": 0, "gross": b.o[x] / b.o[i + 1] - 1, "fam": ""})
    if task == "night":
        k = np.flatnonzero(b.minute == 15 * 60 + 15)
        gap = np.diff(b.ts[k].values) / np.timedelta64(1, "D")
        i, x = k[:-1][gap <= 5], k[1:][gap <= 5]
        # known at the 15:15 open: features come from the bar before
        return pd.DataFrame({"i": i - 1, "x": x, "side": 0, "gross": b.o[x] / b.o[i] - 1, "fam": ""})
    out = []
    for name, fn in FAMILIES.items():
        lg, sh = (np.nan_to_num(a, nan=0).astype(bool) for a in fn(b))
        t = simulate(b, lg, sh, EXITS["trail1.5"])
        out.append(pd.DataFrame({"i": t.entry - 1, "x": t.exit, "side": t.side,
                                 "gross": t.points / t.entry_px, "fam": name}))
    return pd.concat(out, ignore_index=True)


def run(job):
    data_dir, task, model, control = job
    costs = load_settings().costs
    insts = load(Path(data_dir), ["NIFTY", "SENSEX"], 1, costs, (15,))
    parts = []
    for name, inst in insts.items():
        b = inst.bars[15]
        r = rows_for(b, task)
        F = features(b).iloc[r["i"]].reset_index(drop=True)
        if task == "filter":                                 # point direction features along the trade
            for c in [c for c in F if c not in ("er", "range", "vol", "minute", "weekday", "vix", "z_avg")]:
                F[c] = (F[c] - (50 if c == "rsi" else 0.5 if c == "range_pos" else 0)) * r["side"]
            F["z_avg"] *= r["side"]
            F["long"] = (r["side"] > 0).astype(float)
            for fam in FAMILIES:
                F["is_" + fam] = (r["fam"] == fam).astype(float)
        r["ts"], r["xts"] = b.ts[r["i"]], b.ts[r["x"]]
        r["inst"] = name
        r["cost"] = inst.cost_pts / float(np.median(b.c))
        parts.append((r, F))
    r = pd.concat([p[0] for p in parts], ignore_index=True)
    X = pd.concat([p[1] for p in parts], ignore_index=True).to_numpy(float)
    y = r["gross"].to_numpy().copy()
    rng = np.random.default_rng(7)
    year = r["ts"].dt.year.to_numpy()
    if control == "shuffled":
        for yr in np.unique(year):
            k = np.flatnonzero(year == yr)
            y[k] = y[rng.permutation(k)]
    if control == "planted":                                  # a feature with a 0.15 correlation to the answer
        X = np.column_stack([X, 0.15 * y / y.std() + rng.normal(size=len(y))])
    pred = np.full(len(y), np.nan)
    for yr in YEARS:
        tr = (r["xts"] < pd.Timestamp(yr, 1, 1)).to_numpy()
        te = year == yr
        lim = np.percentile(np.abs(y[tr]), 99)
        m = Ridge() if model == "ridge" else BoostedTrees(min_leaf=max(30, int(tr.sum() * 0.01)))
        pred[te] = m.fit(X[tr], np.clip(y[tr], -lim, lim)).predict(X[te])
    r["pred"], r["y"] = pred, y
    o = r[np.isfinite(pred) & (r["inst"] == "NIFTY")].copy()
    ic = np.corrcoef(o["pred"], o["y"])[0, 1]
    if task == "filter":
        o["net"] = o["y"] - o["cost"]
        base = o["net"].mean()
        o = o[o["pred"] > o["cost"]]
    else:
        # always trading in the forecast direction shows raw skill before the cost hurdle
        o["net"] = np.sign(o["pred"]) * o["y"] - o["cost"]
        base = o["net"].mean()
        o = o[o["pred"].abs() > o["cost"]].sort_values("i")
        keep, free = [], -1
        for idx, i, x in zip(o.index, o["i"], o["x"]):       # one position at a time
            if i + 1 >= free:
                keep.append(idx)
                free = x
        o = o.loc[keep]
    d = o.groupby(o["ts"].dt.normalize())["net"].sum()
    t = d.mean() / d.std() * np.sqrt(len(d)) if len(d) > 2 else np.nan
    row = {"task": task, "model": model, "control": control or "-", "skill": round(ic, 3),
           "all_net%": round(base * 100, 3), "trades": len(o),
           "gross%": round((o["net"] + o["cost"]).mean() * 100, 3), "net%": round(o["net"].mean() * 100, 3),
           "Rs/trade": round(o["net"].mean() * LOT_VALUE) if len(o) else 0, "t": round(t, 1)}
    for yr in YEARS:
        v = o.loc[o["ts"].dt.year == yr, "net"]
        row[str(yr)] = f"{v.sum() * 100:.1f}%/{len(v)}"
    return row


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/intraday")
    ap.add_argument("--workers", type=int, default=5)
    a = ap.parse_args()
    jobs = [(a.data_dir, t, m, "") for t in ("hour", "day", "filter", "night") for m in ("ridge", "trees")]
    jobs += [(a.data_dir, t, "trees", c) for t in ("hour", "filter", "night") for c in ("shuffled", "planted")]
    with ProcessPoolExecutor(a.workers) as pool:
        out = pd.DataFrame(pool.map(run, jobs))
    print(out.to_string(index=False))
