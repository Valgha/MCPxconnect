"""Free 10-year daily OHLCV for NSE stocks/ETFs (Yahoo Finance chart endpoint), cached as CSV.

Prices are split/dividend adjusted (O/H/L scaled by adjclose/close).

Caveat — survivorship bias: the universe is TODAY's NIFTY 50, so stocks that dropped out
of the index over the decade (often the losers) are missing. Results will look somewhat
better than reality. Paid data with historical index membership fixes this later.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import logging
import os
import time
from datetime import datetime
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd

from ..config import ROOT

log = logging.getLogger(__name__)

# Research data can live outside the checkout (e.g. shared by several worktrees).
DATA_DIR = Path(os.environ.get("MCPX_DATA_DIR") or ROOT / "data")
DAILY_DIR = DATA_DIR / "daily"
_URL = ("https://query1.finance.yahoo.com/v8/finance/chart/{sym}"
        "?period1={p1}&period2={p2}&interval=1d&events=div%2Csplit")

# Index ETFs are tradable with small capital (one unit is a few hundred rupees).
ETFS = ["NIFTYBEES", "BANKBEES", "JUNIORBEES", "GOLDBEES"]

NIFTY50 = [
    "ADANIENT", "ADANIPORTS", "APOLLOHOSP", "ASIANPAINT", "AXISBANK", "BAJAJ-AUTO",
    "BAJFINANCE", "BAJAJFINSV", "BEL", "BHARTIARTL", "CIPLA", "COALINDIA", "DRREDDY",
    "EICHERMOT", "ETERNAL", "GRASIM", "HCLTECH", "HDFCBANK", "HDFCLIFE", "HEROMOTOCO",
    "HINDALCO", "HINDUNILVR", "ICICIBANK", "INDUSINDBK", "INFY", "ITC", "JIOFIN",
    "JSWSTEEL", "KOTAKBANK", "LT", "M&M", "MARUTI", "NESTLEIND", "NTPC", "ONGC",
    "POWERGRID", "RELIANCE", "SBILIFE", "SBIN", "SHRIRAMFIN", "SUNPHARMA", "TATACONSUM",
    "TATASTEEL", "TCS", "TECHM", "TITAN", "TRENT", "ULTRACEMCO", "WIPRO", "TMPV",
]


def fetch_daily(symbol: str, years: int = 10, raw_dir: Path | None = None) -> pd.DataFrame:
    """Download adjusted daily OHLCV for an NSE symbol (without the .NS suffix).

    If `raw_dir` is given, the untouched API response is kept as <raw_dir>/<symbol>.json.gz.
    """
    p2 = int(time.time())
    p1 = p2 - int(86400 * 365.25 * (years + 0.2))
    url = _URL.format(sym=urllib.request.quote(f"{symbol}.NS"), p1=p1, p2=p2)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:  # noqa: S310
        body = resp.read()
    if raw_dir is not None:
        raw_dir.mkdir(parents=True, exist_ok=True)
        (raw_dir / f"{symbol}.json.gz").write_bytes(gzip.compress(body))
    payload = json.loads(body)
    result = (payload.get("chart") or {}).get("result")
    if not result:
        raise ValueError(f"{symbol}: no data ({(payload.get('chart') or {}).get('error')})")
    r = result[0]
    quote = r["indicators"]["quote"][0]
    df = pd.DataFrame(
        {
            "open": quote["open"], "high": quote["high"], "low": quote["low"],
            "close": quote["close"], "volume": quote["volume"],
        },
        index=pd.to_datetime(r["timestamp"], unit="s", utc=True)
        .tz_convert("Asia/Kolkata").tz_localize(None).normalize(),
    )
    adj = (r["indicators"].get("adjclose") or [{}])[0].get("adjclose")
    if adj is not None:
        factor = pd.Series(adj, index=df.index) / df["close"]
        for col in ("open", "high", "low", "close"):
            df[col] = df[col] * factor
    df = df.dropna(subset=["open", "high", "low", "close"])
    df = df[(df["close"] > 0) & (df["high"] >= df["low"])]
    df["volume"] = df["volume"].fillna(0)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df.index.name = "date"
    return df


def download_universe(symbols: list[str], years: int = 10, out_dir: Path = DAILY_DIR,
                      refresh: bool = False) -> dict[str, str]:
    """Download and save everything:
      <out_dir>/<SYM>.csv          cleaned, adjusted OHLCV
      <out_dir>/raw/<SYM>.json.gz  untouched API response
      <out_dir>/manifest.json      source, fetch time, rows, date range, sha256 per symbol
    Returns {symbol: status}.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    status = {}
    for sym in symbols:
        path = out_dir / f"{sym}.csv"
        if path.exists() and not refresh:
            status[sym] = "cached"
            continue
        try:
            df = fetch_daily(sym, years, raw_dir=out_dir / "raw")
            df.to_csv(path)
            manifest[sym] = {
                "source": "Yahoo Finance chart API (adjusted)",
                "ticker": f"{sym}.NS",
                "fetched_at": datetime.now().isoformat(timespec="seconds"),
                "rows": len(df),
                "first": str(df.index[0].date()),
                "last": str(df.index[-1].date()),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
            status[sym] = f"ok ({len(df)} days from {df.index[0].date()})"
        except (urllib.error.URLError, ValueError, KeyError, TimeoutError) as exc:
            status[sym] = f"failed: {exc}"
            manifest.setdefault(sym, {})["last_error"] = str(exc)
        time.sleep(0.3)
    manifest_path.write_text(json.dumps(manifest, indent=2))
    return status


def clean_daily(df: pd.DataFrame, spike: float = 0.5, gap: float = 0.3) -> tuple[pd.DataFrame, list[str]]:
    """Fix known free-data problems. Returns (clean df, list of notes).

    1. Spikes that reverse (bad split adjustment for a few days, e.g. ETFs in Dec 2019):
       rows more than `spike` away from the centred 7-day median are dropped.
    2. Remaining overnight gaps beyond `gap` (unadjusted splits/bonuses/demergers) make the
       earlier history unusable, so only data after the last such gap is kept.
    Centred medians look ahead, which is fine for cleaning but never for signals.
    """
    notes = []
    med = df["close"].rolling(7, center=True, min_periods=3).median()
    bad = (df["close"] / med - 1).abs() > spike
    if bad.any():
        notes.append(f"dropped {int(bad.sum())} spike rows: "
                     + ", ".join(str(d.date()) for d in df.index[bad][:10]))
        df = df[~bad]
    og = (df["open"] / df["close"].shift(1) - 1).abs()
    gaps = df.index[og > gap]
    if len(gaps):
        cut = gaps[-1]
        notes.append(f"unexplained {og.loc[cut]:.0%} gap on {cut.date()}: history before it discarded")
        df = df[df.index >= cut]
    return df, notes


def load_daily(symbols: list[str] | None = None, in_dir: Path = DAILY_DIR,
               min_days: int = 500, clean: bool = True) -> dict[str, pd.DataFrame]:
    files = sorted(in_dir.glob("*.csv"))
    wanted = {s.upper() for s in symbols} if symbols else None
    out, quality = {}, {}
    for f in files:
        if wanted and f.stem.upper() not in wanted:
            continue
        df = pd.read_csv(f, index_col="date", parse_dates=True)
        if clean:
            df, notes = clean_daily(df)
            if notes:
                quality[f.stem.upper()] = notes
        if len(df) >= min_days:
            out[f.stem.upper()] = df
        elif clean:
            quality.setdefault(f.stem.upper(), []).append(
                f"excluded: only {len(df)} usable days (< {min_days})")
    if clean and quality:
        for sym, notes in quality.items():
            log.warning("data quality %s: %s", sym, "; ".join(notes))
        try:
            (in_dir / "quality.json").write_text(json.dumps(quality, indent=2))
        except OSError:
            pass
    return out
