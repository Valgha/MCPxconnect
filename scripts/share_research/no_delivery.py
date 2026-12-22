"""The retrained model without the delivery features (Angel One does not supply them).
python scripts/share_research/no_delivery.py <mcpx-data folder>"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import learning_model as L                                                          # noqa: E402

S = L.S


def init(root):
    L.init(root)
    keys = sorted(L.load(root)[0])
    L.G["X"] = L.G["X"][:, :, [i for i, k in enumerate(keys) if not k.startswith("deliv")]]


if __name__ == "__main__":
    root = sys.argv[1]
    R, member, fwd = L.load(root)
    d, i0 = fwd.index, int(np.searchsorted(fwd.index, L.START))
    P = {}
    with ProcessPoolExecutor(6, initializer=init, initargs=(root,)) as pool:
        jobs = [("retrained", m, i, min(i + 3, len(d))) for i in range(i0, len(d), 3)[::-1] for m in ("trees", "ridge")]
        for (k, m, a, b), o in pool.map(L.predict, jobs):
            P.setdefault(m, pd.DataFrame(np.nan, d, member.columns)).iloc[a:b] = o
    t, mem = d[i0:], member.loc[d]
    sc = (S.rank01(P["ridge"], mem) + S.rank01(P["trees"], mem)).loc[t]
    old = pd.read_pickle(Path(root) / "share-panel/ml_scores.pkl")["retrained blend"]
    for name, x in (("without delivery", sc), ("with delivery", old)):
        n = S.simulate(x, mem.loc[t], fwd.loc[t])["net"]
        print(name, S.stats(n), "2022-26", S.stats(n["2022":])["CAGR%"], "last 24m %", round(((1 + n.tail(24)).prod() - 1) * 100, 1))
    sc.to_pickle(Path(root) / "share-panel/ml_scores_nodeliv.pkl")
