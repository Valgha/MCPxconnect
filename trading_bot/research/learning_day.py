"""Futures model that learns: forecast the Nifty move from now to 15:15, retrained as each day's result arrives.

Inputs are the closed 15-minute candle, today so far, and daily facts known the evening before (returns over
1 to 200 days, last India VIX close). Trained on NIFTY and SENSEX index candles; used on the NIFTY future.
"""

from __future__ import annotations

import gzip
import json
import pickle
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from ..scalp.candidates import _ema, _rsi
from ..scalp.data import Bars, build_bars, load_instrument, resample
from .ml import BoostedTrees

MINUTES = 15
WINDOW = 150                        # candles needed for the indicators to settle
LAST_ENTRY = 15 * 60                # no entries from 15:00
DAILY = ["d1", "d5", "d20", "d60", "d200", "vix"]
SEEDS = 5


def intraday_features(b: Bars) -> pd.DataFrame:
    s, day = pd.Series(b.c), pd.Series(b.day)
    atr = np.where(b.atr > 0, b.atr, np.nan)
    first_open = pd.Series(b.o).groupby(day).transform("first").to_numpy()
    hi = pd.Series(b.h).groupby(day).cummax().to_numpy()
    lo = pd.Series(b.l).groupby(day).cummin().to_numpy()
    f = {f"ret{k}": (s - s.shift(k)).to_numpy() / atr for k in (1, 2, 4, 8, 16, 25)}
    f |= {"day_move": (b.c - first_open) / atr, "gap": b.gap, "er": b.er, "vs_avg": (b.c - b.twap) / atr,
          "z_avg": (b.c - b.twap) / np.where(b.twap_sd > 0, b.twap_sd, np.nan),
          "range_pos": (b.c - lo) / np.where(hi > lo, hi - lo, np.nan), "range": (hi - lo) / atr,
          "body": (b.c - b.o) / atr, "vol": atr / b.c, "minute": b.minute.astype(float),
          "weekday": b.ts.dayofweek.to_numpy(float), "rsi": _rsi(b.c, 7), "ema": (_ema(b.c, 9) - _ema(b.c, 21)) / atr}
    return pd.DataFrame(f, index=b.ts)


def daily_facts(close: pd.Series, vix: pd.Series | None) -> pd.DataFrame:
    """Row for day D = what is known after D's close (used on the NEXT session)."""
    f = {f"d{k}": close / close.shift(k) - 1 for k in (1, 5, 20, 60)}
    f["d200"] = close / close.rolling(200, min_periods=100).mean() - 1
    f["vix"] = vix.reindex(close.index) if vix is not None else np.nan
    return pd.DataFrame(f)[DAILY]


def examples(b: Bars, vix_close: pd.Series | None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(facts about each possible entry, features). Entry = next candle's open, exit = 15:15 open."""
    close = pd.Series(b.c, b.ts.normalize()).groupby(level=0).last()
    known = daily_facts(close, vix_close).shift(1)
    X = pd.concat([intraday_features(b).reset_index(drop=True),
                   known.reindex(b.ts.normalize()).reset_index(drop=True)], axis=1)
    n = len(b)
    i = np.arange(n - 1)
    i = i[(b.day[i + 1] == b.day[i]) & (b.minute[i + 1] < LAST_ENTRY) & (i > 100)]
    ends = np.r_[b.boundaries, n - 1]
    x = np.minimum(ends[np.searchsorted(ends, i + 1, side="right")], n - 1)
    ok = b.day[x] == b.day[i]
    i, x = i[ok], x[ok]
    e = pd.DataFrame({"i": i, "x": x, "ts": b.ts[i], "date": b.ts[i].normalize(), "entry": b.o[i + 1],
                      "move": b.o[x] / b.o[i + 1] - 1})
    return e, X.iloc[i].reset_index(drop=True)


def load_examples(data_dir: Path, names=("NIFTY", "SENSEX")):
    E, X, bars = [], [], {}
    for name in names:
        df, vix = load_instrument(Path(data_dir), name, 1)
        b = bars[name] = build_bars(resample(df, MINUTES), name, MINUTES, None)
        vc = vix.groupby(vix.index.normalize()).last() if vix is not None else None
        e, x = examples(b, vc)
        E.append(e.assign(inst=name))
        X.append(x)
    return pd.concat(E, ignore_index=True), pd.concat(X, ignore_index=True), bars, vc


def fit(X: np.ndarray, y: np.ndarray, seed: int, bins: int = 32) -> BoostedTrees:
    lim = np.percentile(np.abs(y), 99)
    return BoostedTrees(bins=bins, min_leaf=max(30, len(y) // 100), seed=seed).fit(X, np.clip(y, -lim, lim))


def _fit(job):
    return fit(*job)


@dataclass
class LearnedModel:
    mode: str                              # "daily" = relearns after every session, "yearly" = once a year
    trained_through: date                  # last session whose result it has learned from
    facts_date: date                       # the session after whose close `facts` were taken
    facts: dict[str, float]
    columns: list[str]
    trees: list[BoostedTrees]
    cost: float                            # round trip as a fraction of price: the hurdle a forecast must beat
    examples: int = 0

    def forecast(self, X: pd.DataFrame) -> np.ndarray:
        A = X.reindex(columns=self.columns).to_numpy(float)
        return np.mean([t.predict(A) for t in self.trees], axis=0)

    def save(self, path: Path) -> None:
        tmp = Path(path).with_suffix(".tmp")
        tmp.write_bytes(pickle.dumps(self))
        tmp.replace(path)

    @staticmethod
    def load(path: Path) -> LearnedModel:
        """Only ever a file this program wrote itself (pickle must never come from elsewhere)."""
        return pickle.loads(Path(path).read_bytes())


def model_path(home: Path, mode: str) -> Path:
    return Path(home) / f"{mode}.pkl"


def append_new_days(history: Path, intraday: Path, name: str) -> int:
    """Add downloaded days that are not in the 1-minute file yet. Returns how many days were added."""
    csv = Path(intraday) / f"{name}_1m.csv"
    with csv.open("rb") as fh:
        fh.seek(max(0, csv.stat().st_size - 400))
        last = fh.read().decode().strip().splitlines()[-1][:10]
    frames = []
    for f in sorted((Path(history) / name / "ONE_MINUTE" / "raw").glob("*.json.gz")):
        if f.name[:10] > last:
            rows = json.loads(gzip.decompress(f.read_bytes())).get("data") or []
            if rows:
                frames.append(pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"]))
    if not frames:
        return 0
    df = pd.concat(frames)
    ts = pd.to_datetime(df["timestamp"])
    df["timestamp"] = ts.dt.tz_convert("Asia/Kolkata").dt.tz_localize(None) if ts.dt.tz is not None else ts
    df = df[(df["high"] >= df["low"]) & (df["close"] > 0)].drop_duplicates("timestamp").sort_values("timestamp")
    df.to_csv(csv, mode="a", header=False, index=False)
    return len(frames)


def update_data(fetch, history: Path, intraday: Path, through: date, records=None, sleep=None) -> None:
    """Download any NIFTY, SENSEX and VIX minutes missing up to `through` (three requests on a normal day)."""
    from ..data.history import SCALP_PRESET, download
    from ..data.instruments import find_instrument
    for name, spec in SCALP_PRESET:
        csv = Path(intraday) / f"{name}_1m.csv"
        with csv.open("rb") as fh:
            fh.seek(max(0, csv.stat().st_size - 400))
            last = date.fromisoformat(fh.read().decode().strip().splitlines()[-1][:10])
        if last < through:
            exch, sym = spec.split(":")
            download(fetch, find_instrument(sym, exch, records), name, "ONE_MINUTE", last + timedelta(days=1), through,
                     Path(history), **({"sleep": sleep} if sleep else {}))
            append_new_days(history, intraday, name)


def first_trade(e: pd.DataFrame, p: np.ndarray, cost: float) -> dict | None:
    k = np.flatnonzero(np.abs(p) > cost)
    if not len(k):
        return None
    r, s = e.iloc[k[0]], np.sign(p[k[0]])
    return {"time": f"{r['ts'] + pd.Timedelta(minutes=MINUTES):%H:%M}", "side": "LONG" if s > 0 else "SHORT",
            "forecast_pct": round(abs(p[k[0]]) * 100, 3), "result_pct": round((s * r["move"] - cost) * 100, 3)}


def learn(intraday: Path, home: Path, modes: list[str], cost: float, workers: int = 5, say=print) -> dict[str, LearnedModel]:
    """Write down how each model did on the sessions it had not seen, then let it learn from them."""
    home = Path(home)
    home.mkdir(parents=True, exist_ok=True)
    E, X, bars, vix_close = load_examples(intraday)
    b = bars["NIFTY"]
    close = pd.Series(b.c, b.ts.normalize()).groupby(level=0).last()
    last = close.index[-1]
    facts = {k: float(v) for k, v in daily_facts(close, vix_close).iloc[-1].items()}
    A, y, dates = X.to_numpy(float), E["move"].to_numpy(), E["date"]
    out, diary = {}, []
    for mode in modes:
        path = model_path(home, mode)
        old = LearnedModel.load(path) if path.exists() else None
        if old is not None:
            new = ((E["inst"] == "NIFTY") & (dates > pd.Timestamp(old.facts_date))).to_numpy()
            for d, g in E[new].groupby("date"):
                p = old.forecast(X.loc[g.index])
                t = first_trade(g, p, old.cost) or {}
                diary.append({"date": d.date(), "model": mode, "learned_through": old.trained_through,
                              "avg_forecast_pct": round(p.mean() * 100, 3), "avg_move_pct": round(g["move"].mean() * 100, 3),
                              "right_direction_pct": round(np.mean(np.sign(p) == np.sign(g["move"])) * 100), **t})
        due = pd.Timestamp(last.year, 1, 1) if mode == "yearly" else last + pd.Timedelta(days=1)
        use = (dates < due).to_numpy()
        through = dates[use].max().date()
        if old is not None and old.trained_through == through and old.columns == list(X):
            trees = old.trees
        else:
            jobs = [(A[use], y[use], s) for s in range(SEEDS)]
            if workers > 1:
                with ProcessPoolExecutor(workers) as pool:
                    trees = list(pool.map(_fit, jobs))
            else:
                trees = [_fit(j) for j in jobs]
        out[mode] = LearnedModel(mode, through, last.date(), facts, list(X), trees, cost, int(use.sum()))
        out[mode].save(path)
        say(f"Learning model ({mode}): learned from {use.sum():,} examples up to {through}; ready for the session after {last.date()}")
    if diary:
        f = home / "diary.csv"
        d = pd.DataFrame(diary).reindex(columns=["date", "model", "learned_through", "avg_forecast_pct", "avg_move_pct",
                                                 "right_direction_pct", "time", "side", "forecast_pct", "result_pct"])
        d.to_csv(f, mode="a", header=not f.exists(), index=False)
        say("What it got right and wrong since it last learned:\n" + d.to_string(index=False))
    return out
