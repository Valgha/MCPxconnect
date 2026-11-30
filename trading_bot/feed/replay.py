"""Replay recorded tick files, and generate synthetic tick files for testing."""

from __future__ import annotations

import heapq
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd

from ..models import Tick
from .recorder import HEADER


def read_tick_file(path: Path) -> Iterator[Tick]:
    df = pd.read_csv(path, dtype={"token": str})
    missing = [c for c in HEADER if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    ts = pd.to_datetime(df["ts"])
    for t, token, ltp, qty, vol in zip(ts, df["token"], df["ltp"], df["qty"], df["volume"]):
        yield Tick(t.to_pydatetime(), str(token), float(ltp), int(qty), int(vol))


class ReplayTickSource:
    """Merges one or more tick CSVs (one per symbol) in timestamp order.

    `paths` may contain files or directories (all *.csv inside, recursively).
    The symbol of each file is its file name without extension.
    """

    def __init__(self, paths: list[Path]):
        self.files: dict[str, list[Path]] = {}
        for p in map(Path, paths):
            files = sorted(p.rglob("*.csv")) if p.is_dir() else [p]
            for f in files:
                self.files.setdefault(f.stem.upper(), []).append(f)
        if not self.files:
            raise ValueError(f"No tick files found in {paths}")

    @property
    def symbols(self) -> list[str]:
        return sorted(self.files)

    def tokens(self) -> dict[str, str]:
        """symbol -> token, read from the first row of each symbol's first file."""
        out = {}
        for sym, files in self.files.items():
            first = next(read_tick_file(files[0]), None)
            out[sym] = first.token if first else "0"
        return out

    def __iter__(self) -> Iterator[tuple[str, Tick]]:
        def stream(sym: str, files: list[Path]):
            for f in files:
                for tick in read_tick_file(f):
                    yield tick.ts, sym, tick

        merged = heapq.merge(*(stream(s, fs) for s, fs in self.files.items()),
                             key=lambda x: x[0])
        for _, sym, tick in merged:
            yield sym, tick


def generate_synthetic_ticks(
    out_dir: Path,
    symbol: str = "SYNTH-EQ",
    token: str = "99999",
    day: str = "2026-01-05",
    start_price: float = 500.0,
    ticks_per_minute: int = 30,
    seed: int = 1,
    end_time: str = "15:29",
) -> Path:
    """Random-walk ticks for one trading day, in the recorder's CSV format."""
    rng = np.random.default_rng(seed)
    start = pd.Timestamp(f"{day} 09:15:00")
    end = pd.Timestamp(f"{day} {end_time}:59")
    n = int((end - start).total_seconds() / 60 * ticks_per_minute)
    offsets = np.sort(rng.uniform(0, (end - start).total_seconds(), n))
    trend = np.cumsum(rng.normal(0, 0.00015, n)) * 0.2
    prices = start_price * np.exp(np.cumsum(rng.normal(0, 0.0003, n)) + trend)
    qty = rng.integers(1, 500, n)
    path = Path(out_dir) / day / f"{symbol}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "ts": [(start + pd.Timedelta(seconds=float(o))).isoformat(sep=" ", timespec="milliseconds")
               for o in offsets],
        "token": token,
        "ltp": np.round(np.round(prices / 0.05) * 0.05, 2),
        "qty": qty,
        "volume": np.cumsum(qty),
    }).to_csv(path, index=False)
    return path
