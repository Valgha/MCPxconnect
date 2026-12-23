"""Backtest of the exact futures model that runs live: retrained every quarter, average of several seeds,
first forecast of the day that beats the cost, held to 15:15, with and without a 1% emergency stop.
python scripts/ml_research/learning_day_test.py"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from trading_bot.config import load_settings                                       # noqa: E402
from trading_bot.research import learning_day as D                                 # noqa: E402
from trading_bot.scalp.sim import round_trip_cost_points                           # noqa: E402

G = {}


def init():
    E, X, _, _ = D.load_examples(Path("data/intraday"))
    G.update(E=E, X=X.to_numpy(float), q=E["date"].dt.to_period("Q"))


def job(a):
    q, seed = a
    tr, te = (G["q"] < q).to_numpy(), (G["q"] == q).to_numpy()
    return q, np.flatnonzero(te), D.fit(G["X"][tr], G["E"]["move"].to_numpy()[tr], seed).predict(G["X"][te])


if __name__ == "__main__":
    E, X, bars, _ = D.load_examples(Path("data/intraday"))
    n_seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    qs = [q for q in E["date"].dt.to_period("Q").unique() if q.year >= 2023]
    P = np.zeros(len(E))
    with ProcessPoolExecutor(6, initializer=init) as pool:
        for q, k, p in pool.map(job, [(q, s) for q in sorted(qs, reverse=True) for s in range(n_seeds)]):
            P[k] += p / n_seeds
    price, lot = 25500.0, 65
    cost = round_trip_cost_points(price, lot, load_settings().costs, 0.02) / price
    E["p"] = np.where(E["date"].dt.year >= 2023, P, np.nan)
    E.assign(cost=cost).to_pickle(Path("data/research/learning_day_forecasts.pkl"))
    print(f"cost {cost:.4%} of price, Rs {cost * price * lot:,.0f} a lot")
    rng = np.random.default_rng(0)
    for name in ("NIFTY", "SENSEX"):
        o = E[(E["inst"] == name) & E["p"].notna()]
        b = bars[name]
        print(f"\n{name}: skill {np.corrcoef(o['p'], o['move'])[0, 1]:.3f}")
        for mult in (1, 2):
            t = o[o["p"].abs() > mult * cost].groupby("date").first()
            side = np.sign(t["p"].to_numpy())
            raw = side * t["move"].to_numpy()
            stopped = []
            for s, i, x, en, r in zip(side, t["i"], t["x"], t["entry"], raw):
                lo, hi, op = b.l[i + 1:x], b.h[i + 1:x], b.o[i + 1:x]
                lvl = en * (1 - 0.01 * s)
                hit = np.flatnonzero(lo <= lvl if s > 0 else hi >= lvl)
                stopped.append(s * ((min if s > 0 else max)(op[hit[0]], lvl) / en - 1) if len(hit) else r)
            for lab, g in (("no stop", raw), ("1% stop", np.array(stopped))):
                net = pd.Series(g - cost, t.index)
                bt = [rng.choice(net.to_numpy(), len(net)).mean() * 100 for _ in range(1000)]
                print(f"  forecast > {mult}x cost, {lab}: {len(net)} trades, win {np.mean(net > 0):.0%}, net {net.mean() * 100:+.3f}% "
                      f"= Rs {net.mean() * price * lot:+,.0f} a trade, range {np.percentile(bt, [2.5, 97.5]).round(3)}, worst {net.min() * 100:.1f}% | "
                      + " ".join(f"{y}: {g2.mean() * 100:+.3f}%/{len(g2)}" for y, g2 in net.groupby(net.index.year)))
