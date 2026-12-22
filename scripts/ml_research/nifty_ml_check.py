"""Stress test of the one near-miss in nifty_ml.py: trees, hold to 15:15.

Several random seeds, whole-day resampling (bars of one day are not independent), each year alone,
SENSEX, the best days removed, and a control in which whole days swap answers.
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nifty_ml import YEARS, features, load, load_settings, rows_for                # noqa: E402
from trading_bot.research.ml import BoostedTrees                                    # noqa: E402


def dataset():
    insts = load(Path("data/intraday"), ["NIFTY", "SENSEX"], 1, load_settings().costs, (15,))
    R, X = [], []
    for name, inst in insts.items():
        b = inst.bars[15]
        r = rows_for(b, "day")
        X.append(features(b).iloc[r["i"]].to_numpy(float))
        r["date"], r["min"], r["inst"] = b.ts[r["i"]].normalize(), b.minute[r["i"]], name
        r["cost"] = inst.cost_pts / float(np.median(b.c))
        R.append(r)
    return pd.concat(R, ignore_index=True), np.vstack(X)


def fit(job):
    r, X, seed, swap = job
    y = r["gross"].to_numpy().copy()
    yr = r["date"].dt.year.to_numpy()
    if swap:                                   # a day gets the answers of another day of the same year
        rng = np.random.default_rng(100 + seed)
        days = pd.Series(r["date"].unique())
        other = days.groupby(days.dt.year).transform(lambda s: rng.permutation(s.values))
        m = dict(zip(days, other))
        look = pd.Series(y, index=pd.MultiIndex.from_arrays([r["inst"], r["date"], r["min"]]))
        y = look.reindex(pd.MultiIndex.from_arrays([r["inst"], r["date"].map(m), r["min"]])).fillna(0).to_numpy()
    p = np.full(len(y), np.nan)
    for v in YEARS:
        tr, te = yr < v, yr == v
        lim = np.percentile(np.abs(y[tr]), 99)
        mdl = BoostedTrees(min_leaf=max(30, int(tr.sum() * 0.01)), seed=seed)
        p[te] = mdl.fit(X[tr], np.clip(y[tr], -lim, lim)).predict(X[te])
    return p, y


def ic(p, y):
    return np.corrcoef(p, y)[0, 1]


def trades(o, y):
    o = o.assign(net=np.sign(o["p"]) * y - o["cost"])
    return o[o["p"].abs() > o["cost"]].sort_values("i").groupby("date").first()["net"]      # first trade of the day


if __name__ == "__main__":
    r, X = dataset()
    with ProcessPoolExecutor(6) as pool:
        res = list(pool.map(fit, [(r, X, s, w) for w in (False, True) for s in range(6)]))
    real, swap = res[:6], res[6:]
    y = real[0][1]
    ok = np.isfinite(real[0][0])
    rng = np.random.default_rng(1)
    for name in ("NIFTY", "SENSEX"):
        k = np.flatnonzero(ok & (r["inst"] == name))
        print(name, "skill per seed", [round(ic(p[k], y[k]), 3) for p, _ in real],
              "| swapped days", [round(ic(p[k], yy[k]), 3) for p, yy in swap])
    p = np.mean([q for q, _ in real], axis=0)
    for name in ("NIFTY", "SENSEX"):
        k = np.flatnonzero(ok & (r["inst"] == name))
        o = r.iloc[k].assign(p=p[k])
        yy = y[k]
        idx = list(o.groupby("date").indices.values())
        pv = o["p"].to_numpy()
        boot = [ic(pv[j], yy[j]) for j in (np.concatenate([idx[a] for a in rng.integers(0, len(idx), len(idx))])
                                           for _ in range(1000))]
        print(f"\n{name} average of seeds: skill {ic(pv, yy):.3f}, 95% range {np.percentile(boot, [2.5, 97.5]).round(3)}")
        print("  by year", {v: round(ic(pv[m], yy[m]), 3) for v in YEARS for m in [(o['date'].dt.year == v).to_numpy()]})
        n = trades(o, yy)
        bt = [n.sample(frac=1, replace=True, random_state=s).mean() * 100 for s in range(1000)]
        print(f"  trades {len(n)}, net {n.mean()*100:.3f}% each, 95% range {np.percentile(bt, [2.5, 97.5]).round(3)}, "
              f"without best 5: {n.sort_values()[:-5].mean()*100:.3f}%")
        print("  net by year", {v: f"{n[n.index.year == v].mean()*100:.3f}%/{(n.index.year == v).sum()}" for v in YEARS})
