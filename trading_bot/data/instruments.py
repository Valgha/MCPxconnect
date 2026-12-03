"""Angel One instrument master (symbol -> token lookup), cached locally."""

from __future__ import annotations

import json
import logging
import time
import urllib.request
from pathlib import Path

from ..config import ROOT
from ..models import Instrument

log = logging.getLogger(__name__)

SCRIP_MASTER_URL = (
    "https://margincalculator.angelbroking.com/OpenAPI_File/files/OpenAPIScripMaster.json"
)
CACHE_FILE = ROOT / "data" / "cache" / "scrip_master.json"


def load_scrip_master(cache_file: Path = CACHE_FILE, max_age_hours: float = 12) -> list[dict]:
    fresh = cache_file.exists() and (time.time() - cache_file.stat().st_mtime) < max_age_hours * 3600
    if not fresh:
        log.info("Downloading Angel One instrument master ...")
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(SCRIP_MASTER_URL, timeout=60) as resp:  # noqa: S310
            cache_file.write_bytes(resp.read())
    with cache_file.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _segment(instrument_type: str) -> str:
    t = (instrument_type or "").upper()
    if t.startswith("FUT"):
        return "FUT"
    if t.startswith("OPT"):
        return "OPT"
    return "EQ"


def instrument_from_record(rec: dict) -> Instrument:
    tick_paise = float(rec.get("tick_size") or 5)
    return Instrument(
        symbol=rec["symbol"],
        token=str(rec["token"]),
        exchange=rec["exch_seg"],
        lot_size=max(1, int(float(rec.get("lotsize") or 1))),
        tick_size=tick_paise / 100,
        segment=_segment(rec.get("instrumenttype", "")),
    )


def find_instrument(symbol: str, exchange: str = "NSE", records: list[dict] | None = None) -> Instrument:
    """Look up e.g. `SBIN-EQ` on NSE. Equity symbols on NSE end in `-EQ`."""
    records = records if records is not None else load_scrip_master()
    sym = symbol.upper()
    for rec in records:
        if rec.get("exch_seg") == exchange and rec.get("symbol", "").upper() == sym:
            return instrument_from_record(rec)
    raise KeyError(f"{symbol} not found on {exchange} (NSE equities look like 'SBIN-EQ')")


def nearest_future(name: str, records: list[dict] | None = None, today=None) -> Instrument:
    """Nearest-expiry index/stock future for an underlying, e.g. "NIFTY" -> NIFTY<date>FUT on NFO,
    "SENSEX" -> BFO. Expired contracts are skipped."""
    from datetime import date, datetime

    records = records if records is not None else load_scrip_master()
    today = today or date.today()
    target = name.upper()
    best = None
    for rec in records:
        if rec.get("name", "").upper() != target or not str(rec.get("instrumenttype", "")).startswith("FUT"):
            continue
        if rec.get("exch_seg") not in ("NFO", "BFO", "MCX"):
            continue
        try:
            expiry = datetime.strptime(rec.get("expiry", ""), "%d%b%Y").date()
        except ValueError:
            continue
        if expiry >= today and (best is None or expiry < best[0]):
            best = (expiry, rec)
    if best is None:
        raise KeyError(f"No live futures contract found for {name}")
    return instrument_from_record(best[1])
