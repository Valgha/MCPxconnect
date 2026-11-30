"""Market news from public RSS feeds, tagged with symbols and event types.

Used to FLAG risk (results due, downgrades, regulatory action), not to trade headlines:
at ~1-second latency we would always be behind faster players on news.
"""

from __future__ import annotations

import hashlib
import html
import logging
import re
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime, timedelta
from email.utils import parsedate_to_datetime
from pathlib import Path

from .db import connect

log = logging.getLogger(__name__)
USER_AGENT = "mcpx-news-reader/0.1"

# Symbol -> names used in headlines. Extend for any instrument you trade.
ALIASES: dict[str, tuple[str, ...]] = {
    "NIFTY": ("nifty", "nifty 50", "nifty50"),
    "BANKNIFTY": ("bank nifty", "banknifty", "nifty bank"),
    "SENSEX": ("sensex",),
    "ADANIENT": ("adani enterprises",), "ADANIPORTS": ("adani ports",),
    "APOLLOHOSP": ("apollo hospitals",), "ASIANPAINT": ("asian paints",),
    "AXISBANK": ("axis bank",), "BAJAJ-AUTO": ("bajaj auto",), "BAJFINANCE": ("bajaj finance",),
    "BAJAJFINSV": ("bajaj finserv",), "BEL": ("bharat electronics",), "BHARTIARTL": ("bharti airtel", "airtel"),
    "CIPLA": ("cipla",), "COALINDIA": ("coal india",), "DRREDDY": ("dr reddy", "dr. reddy"),
    "EICHERMOT": ("eicher motors", "royal enfield"), "ETERNAL": ("eternal", "zomato"),
    "GRASIM": ("grasim",), "HCLTECH": ("hcl tech", "hcltech", "hcl technologies"),
    "HDFCBANK": ("hdfc bank",), "HDFCLIFE": ("hdfc life",), "HEROMOTOCO": ("hero motocorp",),
    "HINDALCO": ("hindalco",), "HINDUNILVR": ("hindustan unilever", "hul"),
    "ICICIBANK": ("icici bank",), "INDUSINDBK": ("indusind bank",), "INFY": ("infosys",),
    "ITC": ("itc",), "JIOFIN": ("jio financial",), "JSWSTEEL": ("jsw steel",),
    "KOTAKBANK": ("kotak mahindra bank", "kotak bank"), "LT": ("larsen & toubro", "larsen and toubro", "l&t"),
    "M&M": ("mahindra & mahindra", "mahindra and mahindra", "m&m"), "MARUTI": ("maruti suzuki", "maruti"),
    "NESTLEIND": ("nestle india",), "NTPC": ("ntpc",), "ONGC": ("ongc",),
    "POWERGRID": ("power grid",), "RELIANCE": ("reliance industries", "ril"),
    "SBILIFE": ("sbi life",), "SBIN": ("state bank of india", "sbi"), "SHRIRAMFIN": ("shriram finance",),
    "SUNPHARMA": ("sun pharma",), "TATACONSUM": ("tata consumer",), "TATASTEEL": ("tata steel",),
    "TCS": ("tcs", "tata consultancy"), "TECHM": ("tech mahindra",), "TITAN": ("titan",),
    "TRENT": ("trent",), "ULTRACEMCO": ("ultratech",), "WIPRO": ("wipro",),
    "TMPV": ("tata motors",),
}

TAGS: dict[str, str] = {
    "results": r"\b(q[1-4]|quarterly|results?|earnings|net profit|revenue|ebitda|guidance)\b",
    "rating": r"\b(upgrade[sd]?|downgrade[sd]?|target price|rating|overweight|underweight|buy call|sell call)\b",
    "corporate_action": r"\b(dividend|bonus|split|buyback|demerger|merger|acquisition|acquire[sd]?|delist)\b",
    "regulatory": r"\b(sebi|probe|penalty|fine[sd]?|ban(?:ned)?|raid|investigation|show.cause|ed\b|cbi)\b",
    "deal": r"\b(block deal|bulk deal|stake sale|ofs|offer for sale|pledge)\b",
    "macro": r"\b(rbi|repo rate|monetary policy|inflation|cpi|gdp|fed|fomc|budget|crude|rupee)\b",
}
_TAG_RE = {k: re.compile(v, re.I) for k, v in TAGS.items()}
_ALIAS_RE = {s: re.compile(r"(?<![\w&])(" + "|".join(re.escape(a) for a in names) + r")(?![\w&])", re.I)
             for s, names in ALIASES.items()}


@dataclass(frozen=True)
class NewsItem:
    uid: str
    source: str
    published_at: datetime | None
    title: str
    summary: str
    link: str
    symbols: tuple[str, ...]
    tags: tuple[str, ...]


def tag_text(text: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    syms = tuple(s for s, rx in _ALIAS_RE.items() if rx.search(text))
    tags = tuple(t for t, rx in _TAG_RE.items() if rx.search(text))
    return syms, tags


def _strip_html(s: str) -> str:
    return html.unescape(re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", s or "")).strip())


def parse_rss(xml_bytes: bytes, source: str) -> list[NewsItem]:
    root = ET.fromstring(xml_bytes)
    items = []
    for it in root.iter("item"):
        title = _strip_html(it.findtext("title") or "")
        if not title:
            continue
        link = (it.findtext("link") or "").strip()
        summary = _strip_html(it.findtext("description") or "")[:500]
        pub = it.findtext("pubDate")
        published = None
        if pub:
            try:
                dt = parsedate_to_datetime(pub)
                published = dt.astimezone().replace(tzinfo=None) if dt.tzinfo else dt
            except (TypeError, ValueError):
                published = None
        syms, tags = tag_text(f"{title} {summary}")
        uid = hashlib.sha1((link or title).encode("utf-8")).hexdigest()
        items.append(NewsItem(uid, source, published, title, summary, link, syms, tags))
    return items


def fetch_feed(url: str, timeout: float = 20) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
        return resp.read()


def collect(db_path: Path, feeds: tuple, fetcher=fetch_feed) -> dict[str, str]:
    """Fetch all feeds and store new items. Returns {feed name: status}."""
    status = {}
    now = datetime.now().isoformat(sep=" ", timespec="seconds")
    for name, url in feeds:
        try:
            items = parse_rss(fetcher(url), name)
        except (urllib.error.URLError, ET.ParseError, TimeoutError, OSError) as exc:
            status[name] = f"failed: {exc}"
            continue
        new = 0
        with connect(db_path) as conn:
            for n in items:
                cur = conn.execute(
                    "INSERT OR IGNORE INTO news (uid, source, published_at, title, summary, link,"
                    " symbols, tags, fetched_at) VALUES (?,?,?,?,?,?,?,?,?)",
                    (n.uid, n.source, n.published_at.isoformat(sep=" ", timespec="seconds")
                     if n.published_at else None, n.title, n.summary, n.link,
                     ",".join(n.symbols), ",".join(n.tags), now))
                new += cur.rowcount
        status[name] = f"ok: {len(items)} items, {new} new"
    return status


def recent(db_path: Path, hours: float = 24, symbols: list[str] | None = None,
           limit: int = 200) -> list[dict]:
    since = (datetime.now() - timedelta(hours=hours)).isoformat(sep=" ", timespec="seconds")
    with connect(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM news WHERE COALESCE(published_at, fetched_at) >= ?"
            " ORDER BY COALESCE(published_at, fetched_at) DESC LIMIT ?", (since, limit)).fetchall()
    out = [dict(r) for r in rows]
    if symbols:
        wanted = {s.upper() for s in symbols}
        out = [r for r in out if wanted & set(filter(None, (r["symbols"] or "").split(",")))]
    return out
