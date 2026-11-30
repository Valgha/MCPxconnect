"""Candle loading (CSV) and a synthetic generator for demos/tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = ["open", "high", "low", "close", "volume"]


def load_csv(path: str | Path) -> pd.DataFrame:
    """Load OHLCV candles. Needs a `timestamp` column plus open/high/low/close/volume."""
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    if "timestamp" not in df.columns:
        if "datetime" in df.columns:
            df = df.rename(columns={"datetime": "timestamp"})
        elif "date" in df.columns:
            df = df.rename(columns={"date": "timestamp"})
    missing = [c for c in ["timestamp", *REQUIRED_COLUMNS] if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")

    ts = pd.to_datetime(df["timestamp"], utc=False)
    if getattr(ts.dt, "tz", None) is not None:
        ts = ts.dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    df["timestamp"] = ts
    df = df.set_index("timestamp").sort_index()
    df = df[~df.index.duplicated(keep="last")]
    return df[REQUIRED_COLUMNS].astype(float)


def save_csv(df: pd.DataFrame, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index_label="timestamp")
    return path


def generate_synthetic_candles(
    days: int = 20,
    start_price: float = 500.0,
    interval_minutes: int = 5,
    seed: int = 42,
    start_date: str = "2026-01-05",
) -> pd.DataFrame:
    """Random-walk intraday candles (09:15–15:30 IST, weekdays). For testing only."""
    rng = np.random.default_rng(seed)
    bars_per_day = 375 // interval_minutes
    rows = []
    price = start_price
    for day in pd.bdate_range(start_date, periods=days):
        drift = rng.normal(0, 0.0004)
        open_time = day + pd.Timedelta(hours=9, minutes=15)
        for k in range(bars_per_day):
            o = price
            c = o * (1 + drift + rng.normal(0, 0.0015))
            h = max(o, c) * (1 + abs(rng.normal(0, 0.0007)))
            low = min(o, c) * (1 - abs(rng.normal(0, 0.0007)))
            rows.append(
                {
                    "timestamp": open_time + pd.Timedelta(minutes=k * interval_minutes),
                    "open": round(o, 2),
                    "high": round(h, 2),
                    "low": round(low, 2),
                    "close": round(c, 2),
                    "volume": int(rng.integers(1_000, 20_000)),
                }
            )
            price = c
        price *= 1 + rng.normal(0, 0.003)  # overnight gap
    return pd.DataFrame(rows).set_index("timestamp")
