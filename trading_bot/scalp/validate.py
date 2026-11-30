"""Overfitting-aware validation for many candidates.

* Walk-forward: first part of the days = in-sample (IS), rest = out-of-sample (OOS).
* PBO — Probability of Backtest Overfitting via CSCV (Bailey, Borwein, López de Prado & Zhu,
  2015): split days into S blocks; for every half/half combination pick the best IS candidate
  and see where it ranks OOS. PBO = share of combinations where the IS winner is below the
  OOS median. ~0.5 means "picking the best backtest is no better than picking at random".
* Deflated Sharpe ratio (Bailey & López de Prado 2014) per candidate, given N trials.
"""

from __future__ import annotations

import math
from itertools import combinations

import numpy as np

from ..research.evaluate import deflated_sharpe, expected_max_sharpe


def sharpe(x: np.ndarray) -> float:
    sd = x.std()
    return float(x.mean() / sd) if sd > 0 else 0.0


def col_sharpe(M: np.ndarray) -> np.ndarray:
    sd = M.std(axis=0)
    return np.where(sd > 0, M.mean(axis=0) / np.where(sd > 0, sd, 1), 0.0)


def pbo_cscv(M: np.ndarray, blocks: int = 8) -> dict:
    """M: days x candidates P&L matrix."""
    T, N = M.shape
    if N < 2 or T < blocks * 2:
        return {"pbo": float("nan"), "combinations": 0}
    edges = np.linspace(0, T, blocks + 1).astype(int)
    parts = [np.arange(edges[i], edges[i + 1]) for i in range(blocks)]
    logits, degr = [], []
    for is_blocks in combinations(range(blocks), blocks // 2):
        is_idx = np.concatenate([parts[i] for i in is_blocks])
        oos_idx = np.concatenate([parts[i] for i in range(blocks) if i not in is_blocks])
        is_perf = col_sharpe(M[is_idx])
        oos_perf = col_sharpe(M[oos_idx])
        best = int(np.argmax(is_perf))
        rank = (oos_perf < oos_perf[best]).sum() + 0.5 * ((oos_perf == oos_perf[best]).sum() - 1)
        w = (rank + 1) / (N + 1)
        logits.append(math.log(w / (1 - w)))
        degr.append((is_perf[best], oos_perf[best]))
    logits = np.array(logits)
    return {
        "pbo": float((logits <= 0).mean()),
        "combinations": len(logits),
        "median_logit": float(np.median(logits)),
        "is_best_sharpe_mean": float(np.mean([d[0] for d in degr])),
        "oos_of_is_best_sharpe_mean": float(np.mean([d[1] for d in degr])),
    }


def dsr_all(M: np.ndarray) -> np.ndarray:
    T, N = M.shape
    srs = np.array([sharpe(M[:, j]) for j in range(N)])
    sr0 = expected_max_sharpe(float(np.var(srs)), N)
    out = np.zeros(N)
    for j in range(N):
        x = M[:, j]
        if x.std() == 0:
            continue
        m, s = x.mean(), x.std()
        skew = float(((x - m) ** 3).mean() / s ** 3)
        kurt = float(((x - m) ** 4).mean() / s ** 4)
        out[j] = deflated_sharpe(srs[j], sr0, T, skew, kurt)
    return out


def split_days(n_days: int, is_fraction: float = 0.6) -> tuple[np.ndarray, np.ndarray]:
    cut = max(1, min(n_days - 1, int(round(n_days * is_fraction))))
    return np.arange(cut), np.arange(cut, n_days)
