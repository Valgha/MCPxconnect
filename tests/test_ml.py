import numpy as np

from trading_bot.research.ml import BoostedTrees, Ridge


def _corr(a, b):
    return np.corrcoef(a, b)[0, 1] if a.std() > 0 else 0.0


def _data(n=12000, seed=1):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, 6)), rng.normal(size=n)


def test_both_find_a_weak_straight_line():
    X, e = _data()
    y = 0.2 * X[:, 2] + e
    for m in (Ridge(), BoostedTrees()):
        assert _corr(m.fit(X[:9000], y[:9000]).predict(X[9000:]), y[9000:]) > 0.12


def test_trees_find_an_interaction_that_ridge_cannot():
    X, e = _data()
    y = 0.6 * np.sign(X[:, 0]) * np.sign(X[:, 1]) + e
    # give the first split something to hold on to
    y += 0.1 * np.sign(X[:, 0])
    tr, te = slice(0, 9000), slice(9000, None)
    assert _corr(BoostedTrees().fit(X[tr], y[tr]).predict(X[te]), y[te]) > 0.35
    assert _corr(Ridge().fit(X[tr], y[tr]).predict(X[te]), y[te]) < 0.2


def test_neither_finds_anything_in_noise_and_missing_values_are_fine():
    X, y = _data()
    X[::7, 3] = np.nan
    for m in (Ridge(), BoostedTrees()):
        p = m.fit(X[:9000], y[:9000]).predict(X[9000:])
        assert np.isfinite(p).all() and abs(_corr(p, y[9000:])) < 0.06


def test_predictions_do_not_depend_on_other_rows():
    X, e = _data(3000)
    m = BoostedTrees(trees=20).fit(X, X[:, 0] + e)
    assert np.allclose(m.predict(X)[:10], m.predict(X[:10]))
