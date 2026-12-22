"""Two small regressors in plain numpy: ridge (straight lines) and boosted trees (interactions).

Deliberately simple and strongly regularised: market data is almost all noise.
"""

from __future__ import annotations

import numpy as np


class Ridge:
    def __init__(self, alpha: float = 0.01):
        self.alpha = alpha                      # relative to the number of rows

    def fit(self, X: np.ndarray, y: np.ndarray) -> Ridge:
        self.lo, self.hi = np.nanpercentile(X, [1, 99], axis=0)
        Z = np.clip(X, self.lo, self.hi)
        self.mu, sd = np.nanmean(Z, axis=0), np.nanstd(Z, axis=0)
        self.sd = np.where(sd > 1e-12, sd, 1.0)
        Z = np.nan_to_num((Z - self.mu) / self.sd)
        self.b0 = float(y.mean())
        n, k = Z.shape
        self.w = np.linalg.solve(Z.T @ Z / n + self.alpha * np.eye(k), Z.T @ (y - self.b0) / n)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.b0 + np.nan_to_num((np.clip(X, self.lo, self.hi) - self.mu) / self.sd) @ self.w


class BoostedTrees:
    """Histogram gradient boosting, squared error, level-wise trees of fixed depth."""

    def __init__(self, trees: int = 150, depth: int = 3, rate: float = 0.05, bins: int = 32,
                 min_leaf: int = 200, l2: float = 50.0, subsample: float = 0.6, columns: float = 0.6, seed: int = 0):
        self.trees, self.depth, self.rate, self.bins = trees, depth, rate, bins
        self.min_leaf, self.l2, self.subsample, self.columns, self.seed = min_leaf, l2, subsample, columns, seed

    def _bin(self, X: np.ndarray) -> np.ndarray:
        out = np.empty(X.shape, np.int64)
        for j, e in enumerate(self.edges):
            out[:, j] = np.where(np.isnan(X[:, j]), 0, np.searchsorted(e, X[:, j], side="right") + 1)
        return out

    def fit(self, X: np.ndarray, y: np.ndarray) -> BoostedTrees:
        rng = np.random.default_rng(self.seed)
        q = np.linspace(0, 1, self.bins)[1:-1]
        self.edges = [np.unique(np.nanquantile(c, q)) if np.isfinite(c).any() else np.zeros(0) for c in X.T]
        B, (n, k), nb = self._bin(X), X.shape, self.bins + 1
        self.b0 = float(y.mean())
        pred = np.full(n, self.b0)
        self.model = []
        for _ in range(self.trees):
            rows = np.flatnonzero(rng.random(n) < self.subsample)
            cols = rng.choice(k, max(1, int(round(k * self.columns))), replace=False)
            b, g = B[rows], (y - pred)[rows]
            node = np.zeros(len(rows), np.int64)
            splits = []
            for level in range(self.depth):
                m = 2 ** level
                best = np.zeros(m)
                feat, cut = np.zeros(m, np.int64), np.full(m, nb)       # cut = nb: everything goes left
                for j in cols:
                    key = node * nb + b[:, j]
                    s = np.bincount(key, g, m * nb).reshape(m, nb).cumsum(1)
                    c = np.bincount(key, minlength=m * nb).reshape(m, nb).cumsum(1)
                    S, C = s[:, -1:], c[:, -1:]
                    gain = s ** 2 / (c + self.l2) + (S - s) ** 2 / (C - c + self.l2) - S ** 2 / (C + self.l2)
                    gain[(c < self.min_leaf) | (C - c < self.min_leaf)] = 0
                    at = gain.argmax(1)
                    top = gain[np.arange(m), at]
                    better = top > best
                    best[better], feat[better], cut[better] = top[better], j, at[better]
                splits.append((feat, cut))
                node = node * 2 + (b[np.arange(len(b)), feat[node]] > cut[node])
            leaves = 2 ** self.depth
            value = self.rate * np.bincount(node, g, leaves) / (np.bincount(node, minlength=leaves) + self.l2)
            self.model.append((splits, value))
            pred += self._tree(B, splits, value)
        return self

    @staticmethod
    def _tree(B: np.ndarray, splits: list, value: np.ndarray) -> np.ndarray:
        node, r = np.zeros(len(B), np.int64), np.arange(len(B))
        for feat, cut in splits:
            node = node * 2 + (B[r, feat[node]] > cut[node])
        return value[node]

    def predict(self, X: np.ndarray) -> np.ndarray:
        B = self._bin(X)
        return self.b0 + sum(self._tree(B, s, v) for s, v in self.model)
