"""Keep the share panel current from Angel One daily candles, and rank shares with the learning model.

History up to the snapshot's last day comes from the downloaded panel; later days come from Angel One.
Each share is always re-read from SPLICE_FROM, so a split (which rescales the whole series at the broker)
shows up as a constant ratio in the overlap and the old history is rescaled to match.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from datetime import date, datetime
from datetime import time as dtime
from pathlib import Path

import numpy as np
import pandas as pd

from ..models import Instrument
from . import shares as S
from .ml import BoostedTrees, Ridge

log = logging.getLogger(__name__)

SPLICE_FROM = date(2026, 9, 1)
CANDIDATES = 700                 # refreshed each month; the 500 most traded are picked from these
REQUEST_GAP_SECONDS = 1.6        # official limit 40 a minute
FEATURES = ["act", "beta", "high52", "ma200", "max1", "mom1", "mom12", "mom3", "mom6", "mom_adj", "mom_old",
            "price", "season", "size", "vol1", "vol12"]          # no delivery data: Angel One has none
INDEX = {"NIFTY500": "Nifty 500", "NIFTY50": "Nifty 50"}
SEEDS = 5


def share_instruments(records: list[dict]) -> dict[str, Instrument]:
    from ..data.instruments import instrument_from_record
    out: dict[str, Instrument] = {}
    for suffix in ("-BZ", "-BE", "-EQ"):                          # EQ wins when a share has several series
        for r in records:
            if r.get("exch_seg") == "NSE" and r.get("symbol", "").endswith(suffix):
                out[r["symbol"][:-3].upper()] = instrument_from_record(r)
    for key, sym in INDEX.items():
        for r in records:
            if r.get("exch_seg") == "NSE" and r.get("symbol") == sym:
                out[key] = instrument_from_record(r)
    return out


class LiveBars:
    """Daily candles per share since SPLICE_FROM, one small file each, safe to interrupt and resume."""

    def __init__(self, root: Path):
        self.dir = Path(root)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.dir / "manifest.json"
        self.manifest = json.loads(self.manifest_path.read_text()) if self.manifest_path.exists() else {}

    def update(self, fetch: Callable, instruments: dict[str, Instrument], keys: list[str], through: date,
               gap: float = REQUEST_GAP_SECONDS, sleep=time.sleep, progress=None) -> dict[str, str]:
        """Fetch every key not yet read up to `through`. Returns {key: problem}."""
        from ..data.history import _is_rate_limited
        problems = {}
        todo = [k for k in keys if self.manifest.get(k, {}).get("through", "") < through.isoformat()]
        for n, k in enumerate(todo, 1):
            if k not in instruments:
                problems[k] = "not in Angel One's list"
                continue
            resp: dict = {}
            for attempt in range(5):
                try:
                    resp = fetch(instruments[k], "ONE_DAY", datetime.combine(SPLICE_FROM, dtime(9, 15)),
                                 datetime.combine(through, dtime(15, 30))) or {}
                except Exception as exc:  # noqa: BLE001 - rate limits arrive as plain-text exceptions
                    resp = {"status": False, "message": f"access rate / network: {exc}"}
                if resp.get("status") or not _is_rate_limited(resp):
                    break
                sleep(3.0 * (attempt + 1) ** 2)
            rows = [r for r in resp.get("data") or [] if str(r[0])[:10] <= through.isoformat() and r[4] and r[4] > 0]
            if not resp.get("status") or not rows:
                problems[k] = str(resp.get("message") or "no data")[:80] if not resp.get("status") else "no data"
            else:
                df = pd.DataFrame(rows, columns=["date", "open", "high", "low", "close", "volume"])
                df["date"] = pd.to_datetime(df["date"].astype(str).str[:10])
                tmp = self.dir / f"{k}.tmp"
                df.drop_duplicates("date").to_parquet(tmp)
                tmp.replace(self.dir / f"{k}.parquet")
                self.manifest[k] = {"through": through.isoformat(), "last": str(df["date"].iloc[-1].date())}
            if n % 25 == 0 or n == len(todo):
                self.manifest_path.write_text(json.dumps(self.manifest))
                if progress:
                    progress(f"prices: {n}/{len(todo)} shares, {len(problems)} problems")
            sleep(gap)
        self.manifest_path.write_text(json.dumps(self.manifest))
        return problems

    def bars(self, key: str) -> pd.DataFrame:
        f = self.dir / f"{key}.parquet"
        if not f.exists():
            return pd.DataFrame(columns=["open", "high", "low", "close", "volume"], index=pd.DatetimeIndex([]), dtype=float)
        return pd.read_parquet(f).set_index("date").astype(float).sort_index()

    def wide(self, keys) -> dict[str, pd.DataFrame]:
        b = {k: self.bars(k) for k in keys}
        b = {k: v for k, v in b.items() if len(v)}
        return {c: pd.DataFrame({k: v[c] for k, v in b.items()}).sort_index() for c in ("open", "close", "volume")}


def splice(panel: dict[str, pd.DataFrame], live: dict[str, pd.DataFrame]) -> tuple[dict[str, pd.DataFrame], dict[str, str]]:
    """Join the two price sources on their common days. Shares whose prices disagree are left out."""
    cut = panel["close"].index[-1]
    keys = [k for k in live["close"] if k in panel["close"]]
    both = panel["close"][keys].index.intersection(live["close"].index)
    ratio = live["close"].loc[both, keys] / panel["close"].loc[both, keys]
    mid = ratio.median()
    off = (ratio / mid - 1).abs().max()
    bad = {k: ("no common days" if not np.isfinite(mid[k]) else f"prices disagree by {off[k]:.0%}")
           for k in keys if not np.isfinite(mid[k]) or off[k] > 0.03}
    keys = [k for k in keys if k not in bad]
    new = {c: v.loc[v.index > cut].reindex(columns=keys) for c, v in live.items()}
    turnover = new["close"] * new["volume"]
    out = {"close": pd.concat([panel["close"][keys] * mid[keys], new["close"]]),
           "open": pd.concat([panel["open"][keys] * mid[keys], new["open"]]),
           "raw_close": pd.concat([panel["raw_close"][keys], new["close"]]),
           "turnover": pd.concat([panel["turnover"][keys], turnover])}
    return out, bad


def load_panel(root: Path, keys: list[str] | None = None, since: str = "2021-01-01") -> dict[str, pd.DataFrame]:
    p = Path(root) / "share-panel"
    out = {n: pd.read_parquet(p / f"{n}.parquet", columns=keys).astype(float).loc[since:]
           for n in ("close", "open", "raw_close", "turnover")}
    out["close"], _ = S.remove_demerger_gaps(out["close"], out["open"])
    return out


def candidates(root: Path, n: int = CANDIDATES) -> list[str]:
    p = Path(root) / "share-panel"
    tv = pd.read_parquet(p / "turnover.parquet").iloc[-126:]
    cols = S.company_columns(tv.columns, pd.read_parquet(p / "isin.parquet"))
    return list(tv[cols].median().dropna().nlargest(n).index)


def monthly_table(root: Path, spliced: dict[str, pd.DataFrame], sessions_end: pd.DatetimeIndex) -> pd.DataFrame:
    """Past months from the prepared table, later ones computed from the spliced prices."""
    old = pd.read_parquet(Path(root) / "share-panel" / "monthly.parquet")
    cut = load_cut(root)
    old_dates = old.index.get_level_values(0)
    old = old[old_dates < cut.to_period("M").start_time]                      # only complete months
    close, _ = S.remove_demerger_gaps(spliced["close"], spliced["open"])
    empty = close * np.nan
    f = S.features(close, spliced["turnover"], empty, spliced["raw_close"], sessions_end)
    member = S.universe(close, spliced["turnover"], sessions_end)
    fwd = S.forward_returns(close, sessions_end)
    last_old = old.index.get_level_values(0).max()
    new = pd.concat({k: v.where(member).stack() for k, v in f.items() if k in FEATURES}, axis=1)
    new.index.names = ["date", "key"]
    new["fwd"] = fwd.where(member.reindex(fwd.index)).stack().reindex(new.index)
    # the last prepared month had no outcome yet when the snapshot was taken
    gap = old["fwd"].isna() & old.index.isin(new.index)
    old.loc[gap, "fwd"] = new["fwd"].reindex(old.index[gap])
    new = new[new.index.get_level_values(0) > last_old]
    table = pd.concat([old[FEATURES + ["fwd"]], new[FEATURES + ["fwd"]]])
    return table[table["mom12"].notna()]


def load_cut(root: Path) -> pd.Timestamp:
    return pd.read_parquet(Path(root) / "share-panel" / "close.parquet", columns=["RELIANCE"]).index[-1]


def ranked(table: pd.DataFrame) -> pd.DataFrame:
    r = table.groupby(level=0).rank(pct=True) - 0.5
    return r


def learn_and_score(table: pd.DataFrame, when: pd.Timestamp, seeds: int = SEEDS) -> tuple[pd.DataFrame, dict]:
    """Train on every outcome known at `when`, then score that month's shares.

    The latest usable outcome is for the signal two months back: last month's holding period ends one
    session after today."""
    dates = table.index.get_level_values(0)
    months = dates.unique().sort_values()
    known = months[months < when][:-1]
    r = ranked(table)
    tr = r[dates.isin(known) & table["fwd"].notna()]
    now = r.loc[[when]].droplevel(0)
    X, y, Z = tr[FEATURES].to_numpy(float), tr["fwd"].to_numpy(float), now[FEATURES].to_numpy(float)
    line = Ridge().fit(X, y).predict(Z)
    trees = np.mean([BoostedTrees(trees=100, bins=16, min_leaf=max(200, len(y) // 100), seed=s).fit(X, y).predict(Z)
                     for s in range(seeds)], axis=0)
    pct = lambda v: pd.Series(v, now.index).rank(pct=True) - 0.5                   # noqa: E731
    out = pd.DataFrame({"learning": pct(line) + pct(trees), "strong_steady": now["mom_adj"]}).dropna(how="all")
    return out, {"months_learned": len(known), "examples": len(y), "last_outcome": str(known[-1].date())}
