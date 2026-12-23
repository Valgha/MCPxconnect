"""Why does the live-ready futures model do worse than the first test? Change one thing at a time.
python scripts/ml_research/why_different.py"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from trading_bot.research import learning_day as D                                 # noqa: E402
from trading_bot.research.ml import BoostedTrees                                   # noqa: E402
from trading_bot.scalp.data import VIX_MAX_AGE, load_instrument                     # noqa: E402

G = {}
CASES = {"live VIX, yearly, 32 bins (first test)": (True, "Y", 32), "yesterday's VIX, yearly, 32 bins": (False, "Y", 32),
         "live VIX, yearly, 16 bins": (True, "Y", 16), "live VIX, quarterly, 32 bins": (True, "Q", 32)}


def data():
    E, X, _, vc = D.load_examples(Path("data/intraday"))
    vix = load_instrument(Path("data/intraday"), "NIFTY", 1)[1]
    ts = pd.DatetimeIndex(E["ts"])
    u = ts.unique().sort_values()
    now = vix.reindex(u, method="ffill", tolerance=VIX_MAX_AGE)
    X["vix_now"] = now.reindex(ts).to_numpy()
    X["vix_chg"] = X["vix_now"] / X["vix"] - 1
    return E, X


def init():
    G["E"], G["X"] = data()


def job(a):
    name, period, seed = a
    live, freq, bins = CASES[name]
    X = G["X"].drop(columns=["vix"] if live else ["vix_now", "vix_chg"]).to_numpy(float)
    q = G["E"]["date"].dt.to_period(freq)
    tr, te = (q < period).to_numpy(), (q == period).to_numpy()
    y = G["E"]["move"].to_numpy()[tr]
    lim = np.percentile(np.abs(y), 99)
    m = BoostedTrees(bins=bins, min_leaf=max(30, len(y) // 100), seed=seed).fit(X[tr], np.clip(y, -lim, lim))
    return name, np.flatnonzero(te), m.predict(X[te])


if __name__ == "__main__":
    E, _ = data()
    jobs = []
    for name, (_, freq, _) in CASES.items():
        ps = [p for p in E["date"].dt.to_period(freq).unique() if p.year >= 2023]
        jobs += [(name, p, s) for p in ps for s in range(1 if freq == "Q" else 3)]
    P = {n: np.zeros(len(E)) for n in CASES}
    cnt = {n: (1 if c[1] == "Q" else 3) for n, c in CASES.items()}
    with ProcessPoolExecutor(6, initializer=init) as pool:
        for n, k, p in pool.map(job, sorted(jobs, key=lambda j: str(j[1]), reverse=True)):
            P[n][k] += p / cnt[n]
    m = (E["inst"] == "NIFTY") & (E["date"].dt.year >= 2023)
    o = E[m]
    for n in CASES:
        p = P[n][m]
        t = o.assign(p=p)[np.abs(p) > 0.000992].groupby("date").first()
        net = np.sign(t["p"]) * t["move"] - 0.000992
        yr = {y: round(np.corrcoef(p[(o['date'].dt.year == y)], o["move"][o['date'].dt.year == y])[0, 1], 3) for y in range(2023, 2027)}
        print(f"{n:42} skill {np.corrcoef(p, o['move'])[0, 1]:.3f} {yr} trades {len(net)} net {net.mean() * 100:+.3f}%")
