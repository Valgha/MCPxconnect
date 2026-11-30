"""Settings (config/settings.yaml) and credentials (.env) loading."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import time
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "config" / "settings.yaml"
VALID_MODES = {"backtest", "paper", "live"}
VALID_PRODUCTS = {"INTRADAY", "DELIVERY", "CARRYFORWARD"}


class ConfigError(ValueError):
    """Raised when settings or credentials are missing or invalid."""


def _parse_time(value: Any) -> time:
    if isinstance(value, time):
        return value
    try:
        hours, minutes = str(value).split(":")
        return time(int(hours), int(minutes))
    except Exception as exc:  # noqa: BLE001
        raise ConfigError(f"Invalid time {value!r}, expected HH:MM") from exc


@dataclass(frozen=True)
class SessionConfig:
    market_open: time = time(9, 15)
    no_new_entries_after: time = time(15, 0)
    square_off_at: time = time(15, 15)

    @classmethod
    def from_dict(cls, data: dict | None) -> "SessionConfig":
        data = data or {}
        defaults = cls()
        return cls(
            market_open=_parse_time(data.get("market_open", defaults.market_open)),
            no_new_entries_after=_parse_time(
                data.get("no_new_entries_after", defaults.no_new_entries_after)
            ),
            square_off_at=_parse_time(data.get("square_off_at", defaults.square_off_at)),
        )


@dataclass(frozen=True)
class RiskConfig:
    risk_per_trade_pct: float = 1.0
    max_daily_loss: float = 2000.0
    max_trades_per_day: int = 10
    max_open_positions: int = 3
    max_position_value_pct: float = 50.0

    def __post_init__(self) -> None:
        if not 0 < self.risk_per_trade_pct <= 100:
            raise ConfigError("risk.risk_per_trade_pct must be in (0, 100]")
        if self.max_daily_loss <= 0:
            raise ConfigError("risk.max_daily_loss must be > 0")
        if self.max_trades_per_day < 1 or self.max_open_positions < 1:
            raise ConfigError("risk.max_trades_per_day and max_open_positions must be >= 1")
        if not 0 < self.max_position_value_pct <= 100:
            raise ConfigError("risk.max_position_value_pct must be in (0, 100]")


@dataclass(frozen=True)
class CostConfig:
    """Transaction-cost settings. Per-segment statutory rates live in broker/costs.py and
    can be overridden per segment via `overrides` (e.g. {"OPT": {"stt_sell_pct": 0.15}})."""

    brokerage_per_order: float = 20.0
    slippage_pct: float = 0.02
    gst_pct: float = 18.0
    sebi_per_crore: float = 10.0
    multiplier: float = 1.0          # scales all charges (stress tests)
    overrides: dict = field(default_factory=dict)


@dataclass(frozen=True)
class FeedConfig:
    symbols: tuple[str, ...] = ()
    candle_seconds: int = 60
    record_ticks: bool = True
    warmup_days: int = 3

    def __post_init__(self) -> None:
        if self.candle_seconds < 1:
            raise ConfigError("feed.candle_seconds must be >= 1")

    @classmethod
    def from_dict(cls, data: dict | None) -> "FeedConfig":
        data = dict(data or {})
        data["symbols"] = tuple(str(s).upper() for s in data.get("symbols") or ())
        return cls(**data)


@dataclass(frozen=True)
class StrategyConfig:
    name: str = "ema_crossover"
    params: dict = field(default_factory=dict)


DEFAULT_NEWS_FEEDS = (
    ("ET Markets", "https://economictimes.indiatimes.com/markets/rssfeeds/1977021501.cms"),
    ("ET Stocks", "https://economictimes.indiatimes.com/markets/stocks/rssfeeds/2146842.cms"),
    ("Livemint Markets", "https://www.livemint.com/rss/markets"),
    ("Business Standard Markets", "https://www.business-standard.com/rss/markets-106.rss"),
)


@dataclass(frozen=True)
class SupervisorConfig:
    """Limits for the AI supervisor (agent). The agent can only REDUCE risk."""

    agent_max_override_hours: float = 72.0     # agent/rule overrides must expire within this
    override_refresh_seconds: float = 5.0      # how often the engine re-reads overrides
    news_feeds: tuple = DEFAULT_NEWS_FEEDS     # (name, url) RSS feeds
    expiry_weekday: int = 1                    # NSE index F&O expiry weekday (0=Mon, 1=Tue)
    events_file: Path = ROOT / "config" / "events.yaml"

    def __post_init__(self) -> None:
        if not 0 < self.agent_max_override_hours <= 24 * 14:
            raise ConfigError("supervisor.agent_max_override_hours must be in (0, 336]")
        if not 0 <= self.expiry_weekday <= 4:
            raise ConfigError("supervisor.expiry_weekday must be 0-4 (Mon-Fri)")

    @classmethod
    def from_dict(cls, data: dict | None) -> "SupervisorConfig":
        data = dict(data or {})
        if "news_feeds" in data:
            data["news_feeds"] = tuple((f["name"], f["url"]) for f in data["news_feeds"])
        if "events_file" in data:
            p = Path(data["events_file"])
            data["events_file"] = p if p.is_absolute() else ROOT / p
        return cls(**data)


@dataclass(frozen=True)
class Settings:
    mode: str = "backtest"
    capital: float = 100000.0
    exchange: str = "NSE"
    product: str = "INTRADAY"
    timeframe: str = "FIVE_MINUTE"
    session: SessionConfig = field(default_factory=SessionConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    costs: CostConfig = field(default_factory=CostConfig)
    strategy: StrategyConfig = field(default_factory=StrategyConfig)
    feed: FeedConfig = field(default_factory=FeedConfig)
    supervisor: SupervisorConfig = field(default_factory=SupervisorConfig)
    kill_switch_file: Path = ROOT / "state" / "KILL_SWITCH"
    db_path: Path = ROOT / "data" / "bot.db"
    tick_dir: Path = ROOT / "data" / "ticks"
    status_file: Path = ROOT / "state" / "status.json"

    def __post_init__(self) -> None:
        if self.mode not in VALID_MODES:
            raise ConfigError(f"mode must be one of {sorted(VALID_MODES)}")
        if self.product not in VALID_PRODUCTS:
            raise ConfigError(f"product must be one of {sorted(VALID_PRODUCTS)}")
        if self.capital <= 0:
            raise ConfigError("capital must be > 0")

    @classmethod
    def from_dict(cls, data: dict) -> "Settings":
        strategy = data.get("strategy") or {}

        def _path(key: str, default: str) -> Path:
            p = Path(data.get(key, default))
            return p if p.is_absolute() else ROOT / p

        return cls(
            mode=str(data.get("mode", "backtest")).lower(),
            capital=float(data.get("capital", 100000)),
            exchange=str(data.get("exchange", "NSE")).upper(),
            product=str(data.get("product", "INTRADAY")).upper(),
            timeframe=str(data.get("timeframe", "FIVE_MINUTE")).upper(),
            session=SessionConfig.from_dict(data.get("session")),
            risk=RiskConfig(**(data.get("risk") or {})),
            costs=CostConfig(**(data.get("costs") or {})),
            strategy=StrategyConfig(
                name=strategy.get("name", "ema_crossover"),
                params=dict(strategy.get("params") or {}),
            ),
            feed=FeedConfig.from_dict(data.get("feed")),
            supervisor=SupervisorConfig.from_dict(data.get("supervisor")),
            kill_switch_file=_path("kill_switch_file", "state/KILL_SWITCH"),
            db_path=_path("db_path", "data/bot.db"),
            tick_dir=_path("tick_dir", "data/ticks"),
            status_file=_path("status_file", "state/status.json"),
        )


def load_settings(path: str | Path | None = None) -> Settings:
    config_path = Path(path) if path else DEFAULT_CONFIG
    if not config_path.exists():
        raise ConfigError(f"Config file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    try:
        return Settings.from_dict(data)
    except TypeError as exc:  # unknown keys in a section
        raise ConfigError(f"Invalid config: {exc}") from exc


@dataclass(frozen=True, repr=False)
class AngelCredentials:
    api_key: str
    client_code: str
    mpin: str
    totp_secret: str

    def __repr__(self) -> str:  # never print secrets
        return f"AngelCredentials(client_code={self.client_code[:2]}***, api_key=***)"


_CRED_ENV = {
    "api_key": "ANGEL_API_KEY",
    "client_code": "ANGEL_CLIENT_CODE",
    "mpin": "ANGEL_MPIN",
    "totp_secret": "ANGEL_TOTP_SECRET",
}


def load_credentials(env_file: str | Path | None = None) -> AngelCredentials:
    load_dotenv(env_file or ROOT / ".env", override=False)
    values = {field_: os.environ.get(env, "").strip() for field_, env in _CRED_ENV.items()}
    missing = [_CRED_ENV[k] for k, v in values.items() if not v]
    if missing:
        raise ConfigError(
            "Missing Angel One credentials in .env: " + ", ".join(missing)
            + " (copy .env.example to .env and fill them in)"
        )
    return AngelCredentials(**values)


def live_trading_confirmed() -> bool:
    """Second lock for real orders, read from the environment / .env."""
    load_dotenv(ROOT / ".env", override=False)
    return os.environ.get("LIVE_TRADING_CONFIRMED", "").strip().lower() == "yes"
