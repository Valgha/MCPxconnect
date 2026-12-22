"""Is the gap between 'with' and 'without delivery data' real? Same test, new random seeds (trees only).
python scripts/share_research/delivery_seeds.py <mcpx-data folder>"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import learning_model as L                                                          # noqa: E402

S = L.S


def job(a):
    deliv, seed, i0, i1 = a
    keys = sorted(L.G["names"])
    use = [i for i, k in enumerate(keys) if deliv or not k.startswith("deliv")]
    g = L.G
    ok, X = g["ok"][:i0 - 1], g["X"][:, :, use]
    y = g["y"][:i0 - 1][ok]
    m = L.BoostedTrees(trees=100, bins=16, min_leaf=max(200, len(y) // 100), seed=1000 * seed + i0).fit(X[:i0 - 1][ok], y)
    out = np.full((i1 - i0, X.shape[1]), np.nan)
    for t in range(i0, i1):
        out[t - i0, g["use"][t]] = m.predict(X[t][g["use"][t]])
    return a, out


def init(root):
    L.init(root)
    L.G["names"] = sorted(L.load(root)[0])


if __name__ == "__main__":
    root = sys.argv[1]
    R, member, fwd = L.load(root)
    d, s0 = fwd.index, int(np.searchsorted(fwd.index, L.START))
    P = {}
    with ProcessPoolExecutor(5, initializer=init, initargs=(root,)) as pool:
        for (dl, s, a, b), o in pool.map(job, [(dl, s, i, min(i + 3, len(d))) for s in (1, 2, 3) for dl in (True, False) for i in range(s0, len(d), 3)]):
            P.setdefault((dl, s), pd.DataFrame(np.nan, d, member.columns)).iloc[a:b] = o
    t, m = d[s0:], member.loc[d[s0:]]
    for k, v in sorted(P.items()):
        print("with delivery" if k[0] else "without", "seed", k[1], S.stats(S.simulate(v.loc[t], m, fwd.loc[t])["net"]), flush=True)
