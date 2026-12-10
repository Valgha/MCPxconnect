"""Bulk intraday history from Angel One: one request per trading day, saved raw, resumable.

Layout (under data/history/<NAME>/<INTERVAL>/):
  raw/<YYYY-MM-DD>.json.gz   untouched API response for that day
  manifest.json              per-day status: ok (rows) | empty (holiday/no data) | error
Merged, cleaned output for the research tools: data/intraday/<NAME>_<1m|5m|...>.csv

Re-running skips days already saved, so an interrupted download just continues.
"""

from __future__ import annotations

import gzip
import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd

from ..models import Instrument

log = logging.getLogger(__name__)

SUFFIX = {"ONE_MINUTE": "1m", "THREE_MINUTE": "3m", "FIVE_MINUTE": "5m", "TEN_MINUTE": "10m",
          "FIFTEEN_MINUTE": "15m", "THIRTY_MINUTE": "30m", "ONE_HOUR": "60m"}
BARS_PER_DAY = {"ONE_MINUTE": 375, "THREE_MINUTE": 125, "FIVE_MINUTE": 75, "TEN_MINUTE": 38,
                "FIFTEEN_MINUTE": 25, "THIRTY_MINUTE": 13, "ONE_HOUR": 7}

# Ready-made download for the scalping lab: (name, "EXCHANGE:Angel symbol").
# Symbols are as they appear in Angel One's instrument list; adjust if a lookup fails.
SCALP_PRESET = [("NIFTY", "NSE:Nifty 50"), ("SENSEX", "BSE:SENSEX"), ("INDIAVIX", "NSE:India VIX")]


@dataclass
class DownloadResult:
    name: str
    days_ok: int
    days_empty: int
    days_error: int
    rows: int
    csv: Path | None
    short_days: list[str]


def _weekdays(start: date, end: date):
    d = start
    while d <= end:
        if d.weekday() < 5:
            yield d
        d += timedelta(days=1)


def _is_rate_limited(resp: dict) -> bool:
    msg = str(resp.get("message", "")).lower()
    return "access rate" in msg or "rate limit" in msg or resp.get("errorcode") in ("AB1004", "AB1019")


def download(fetch: Callable[[Instrument, str, datetime, datetime], dict], instrument: Instrument,
             name: str, interval: str, start: date, end: date, root: Path,
             gap_seconds: float = 0.35, retries: int = 4, sleep=time.sleep,
             progress: Callable[[str], None] | None = None) -> dict:
    """Fetch each weekday not yet saved. `fetch` is AngelOneBroker.candles_raw (or a fake)."""
    base = Path(root) / name / interval
    raw = base / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    mpath = base / "manifest.json"
    manifest = json.loads(mpath.read_text()) if mpath.exists() else {}
    manifest.setdefault("_meta", {}).update(
        {"symbol": instrument.symbol, "token": instrument.token, "exchange": instrument.exchange,
         "interval": interval, "source": "Angel One SmartAPI getCandleData"})
    days = [d for d in _weekdays(start, end) if manifest.get(d.isoformat(), {}).get("status") not in ("ok", "empty")]
    for n, d in enumerate(days, 1):
        key = d.isoformat()
        resp: dict = {}
        for attempt in range(retries):
            try:
                resp = fetch(instrument, interval, datetime.combine(d, datetime.min.time()).replace(hour=9, minute=15),
                             datetime.combine(d, datetime.min.time()).replace(hour=15, minute=30))
            except Exception as exc:  # noqa: BLE001 — network hiccups: retry
                resp = {"status": False, "message": f"exception: {exc}"}
            if resp.get("status") or not _is_rate_limited(resp) and "exception" not in str(resp.get("message")):
                break
            sleep(min(30.0, 2.0 * (attempt + 1) ** 2))
        rows = resp.get("data") or []
        if resp.get("status"):
            (raw / f"{key}.json.gz").write_bytes(gzip.compress(json.dumps(resp).encode()))
            manifest[key] = {"status": "ok" if rows else "empty", "rows": len(rows),
                             "fetched_at": datetime.now().isoformat(timespec="seconds")}
        else:
            manifest[key] = {"status": "error", "message": str(resp.get("message"))[:200],
                             "fetched_at": datetime.now().isoformat(timespec="seconds")}
        if progress and (n % 50 == 0 or n == len(days)):
            progress(f"{name}: {n}/{len(days)} days fetched")
        if n % 25 == 0:
            mpath.write_text(json.dumps(manifest, indent=1))
        sleep(gap_seconds)
    mpath.write_text(json.dumps(manifest, indent=1))
    return manifest


def build_csv(name: str, interval: str, root: Path, out_dir: Path) -> DownloadResult:
    """Merge saved raw days into one cleaned CSV and report quality."""
    base = Path(root) / name / interval
    manifest = json.loads((base / "manifest.json").read_text())
    frames = []
    for f in sorted((base / "raw").glob("*.json.gz")):
        data = json.loads(gzip.decompress(f.read_bytes())).get("data") or []
        if data:
            frames.append(pd.DataFrame(data, columns=["timestamp", "open", "high", "low", "close", "volume"]))
    statuses = [v.get("status") for k, v in manifest.items() if not k.startswith("_")]
    expected = BARS_PER_DAY.get(interval)
    if not frames:
        return DownloadResult(name, statuses.count("ok"), statuses.count("empty"), statuses.count("error"),
                              0, None, [])
    df = pd.concat(frames, ignore_index=True)
    ts = pd.to_datetime(df["timestamp"])
    if ts.dt.tz is not None:
        ts = ts.dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    df["timestamp"] = ts
    df = df.drop_duplicates("timestamp").set_index("timestamp").sort_index()
    df = df[(df["high"] >= df["low"]) & (df["close"] > 0)]
    per_day = df.groupby(df.index.date).size()
    short = [str(d) for d, n in per_day.items() if expected and n < 0.9 * expected]
    out_dir.mkdir(parents=True, exist_ok=True)
    csv = out_dir / f"{name}_{SUFFIX.get(interval, interval)}.csv"
    df.to_csv(csv)
    (base / "quality.json").write_text(json.dumps(
        {"days": int(len(per_day)), "rows": int(len(df)), "expected_bars_per_day": expected,
         "short_days": short, "error_days": [k for k, v in manifest.items()
                                             if not k.startswith("_") and v.get("status") == "error"]},
        indent=1))
    return DownloadResult(name, statuses.count("ok"), statuses.count("empty"), statuses.count("error"),
                          int(len(df)), csv, short)
