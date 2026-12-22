"""Does a model that learns from its mistakes pick better shares than fixed rules?

frozen     trained once on everything known at the end of 2011, never updated
retrained  trained again every quarter on every outcome known by then
recent     the same, but only on the latest five years
self-correcting  every month it scores its own advisers (models and simple rules) on how their past
           forecasts turned out, and gives the next vote to those that have been right
Control: "shuffled" = retrained on scrambled outcomes; it must not beat random portfolios.
All tested from January 2012. python scripts/share_research/learning_model.py <mcpx-data folder>
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from simple_rules import S, index_returns, load, rand, rules                      # noqa: E402
from trading_bot.research.ml import BoostedTrees, Ridge                            # noqa: E402

START = pd.Timestamp("2012-01-01")
G = {}


def init(root):
    R, member, fwd = load(root)
    m = member.loc[fwd.index]
    X = np.stack([R[k].loc[fwd.index].to_numpy() for k in sorted(R)], -1)
    y = S.rank01(fwd, m).to_numpy()
    ok = m.to_numpy() & np.isfinite(y)
    G.update(X=X, y=y, ok=ok, use=m.to_numpy(), dates=fwd.index)


def predict(job):
    kind, model, i0, i1 = job
    # the outcome of month i-1 is only known one session after month i's signal, so stop at i-2
    first = {"recent": max(0, i0 - 61)}.get(kind, 0)
    last = int(np.searchsorted(G["dates"], START)) - 1 if kind == "frozen" else i0 - 1
    t = np.arange(first, last)
    ok, y = G["ok"][t], G["y"][t].copy()
    if kind == "shuffled":
        r = np.random.default_rng(i0)
        for a in range(len(t)):
            k = np.flatnonzero(ok[a])
            y[a, k] = y[a, r.permutation(k)]
    X, y = G["X"][t][ok], y[ok]
    m = Ridge() if model == "ridge" else BoostedTrees(trees=100, bins=16, min_leaf=max(200, len(y) // 100), seed=i0)
    m.fit(X, y)
    out = np.full((i1 - i0, G["X"].shape[1]), np.nan)
    for a in range(i0, i1):
        u = G["use"][a]
        out[a - i0, u] = m.predict(X=G["X"][a][u])
    return job, out


def self_correcting(experts: dict, y: pd.DataFrame, member: pd.DataFrame, memory: int = 36, warmup: int = 12) -> tuple:
    """Weights follow each adviser's own record: mean / spread of its monthly skill over `memory` months."""
    E = {k: S.rank01(v, member) for k, v in experts.items()}
    ic = pd.DataFrame({k: v.corrwith(y, axis=1) for k, v in E.items()})
    past = ic.shift(2)                                          # last outcome fully known at the signal
    q = (past.rolling(memory, min_periods=warmup).mean() / past.rolling(memory, min_periods=warmup).std()).clip(lower=0)
    q = q.fillna(1.0)
    w = q.div(q.sum(axis=1).replace(0, np.nan), axis=0).fillna(1 / len(E))
    return sum(E[k].fillna(0).mul(w[k], axis=0) for k in E), w, ic


if __name__ == "__main__":
    root = sys.argv[1]
    R, member, fwd = load(root)
    d, i0 = fwd.index, int(np.searchsorted(fwd.index, START))
    jobs = [(k, m, i, min(i + 3, len(d))) for k in ("retrained", "recent", "shuffled") for m in ("ridge", "trees")
            for i in range(i0, len(d), 3)]
    jobs += [("frozen", m, i0, len(d)) for m in ("ridge", "trees")]
    P = {}
    with ProcessPoolExecutor(6, initializer=init, initargs=(root,)) as pool:
        for (k, m, a, b), o in pool.map(predict, jobs, chunksize=4):
            P.setdefault(f"{k} {m}", pd.DataFrame(np.nan, d, member.columns)).iloc[a:b] = o
        rnd = np.array([S.stats(x)["CAGR%"] for x in pool.map(rand, [(member.loc[d[i0:]], fwd.loc[d[i0:]], s) for s in range(100)], chunksize=5)])
    mem, f = member.loc[d], fwd
    y = S.rank01(f, mem)
    simple = {k: v.loc[d] for k, v in rules(R).items()}
    for k in ("frozen", "retrained", "recent", "shuffled"):
        P[f"{k} blend"] = S.rank01(P[f"{k} ridge"], mem) + S.rank01(P[f"{k} trees"], mem)
    adv = {k: P[k] for k in ("retrained ridge", "retrained trees", "recent ridge", "recent trees")} | simple
    P["self-correcting"], w, ic = self_correcting(adv, y, mem)
    P |= {"rule: strong 12m, steady": simple["strong 12m, steady"], "rule: strong + low risk": simple["strong + low risk"]}
    t0, rows, nets = d[i0:], [], {}
    ew = f.where(mem).mean(axis=1).loc[t0]
    for k, sc in P.items():
        s = S.simulate(sc.loc[t0], mem.loc[t0], f.loc[t0])
        n = nets[k] = s["net"]
        dbl = S.simulate(sc.loc[t0], mem.loc[t0], f.loc[t0], side_cost=2 * S.SIDE_COST)["net"]
        q = S.rank01(sc, mem).loc[t0].corrwith(y.loc[t0], axis=1)
        rows.append({"model": k, "skill": round(q.mean(), 3), "skill t": round(q.mean() / q.std() * len(q) ** .5, 1), **S.stats(n, ew),
                     **{p: S.stats(n[a:b])["CAGR%"] for p, a, b in (("12-16", "2012", "2016"), ("17-21", "2017", "2021"), ("22-26", "2022", "2026"))},
                     "turn/mo%": round(s["turnover"].mean() * 100), "2x cost": S.stats(dbl)["CAGR%"]})
    print("test months", len(t0), t0[0].date(), t0[-1].date())
    print(pd.DataFrame(rows).set_index("model").to_string())
    print("random portfolios median", np.median(rnd), "95%", np.percentile(rnd, 95).round(1), "| average share", S.stats(ew)["CAGR%"])
    print("adviser weights by period\n", w.loc[t0].groupby(t0.year // 5 * 5).mean().round(2).T.to_string())
    nets = pd.DataFrame(nets)
    nets.to_parquet(Path(root) / "share-panel/ml_net.parquet")
    pd.concat(P, axis=1).loc[t0].astype("float32").to_pickle(Path(root) / "share-panel/ml_scores.pkl")
