"""Core domain types shared by brokers, strategies, risk and execution."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import Enum


class Side(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


class OrderType(str, Enum):
    MARKET = "MARKET"
    LIMIT = "LIMIT"
    STOPLOSS_LIMIT = "STOPLOSS_LIMIT"
    STOPLOSS_MARKET = "STOPLOSS_MARKET"


class OrderStatus(str, Enum):
    PENDING = "PENDING"      # accepted by broker, fill not yet confirmed
    COMPLETE = "COMPLETE"
    REJECTED = "REJECTED"
    CANCELLED = "CANCELLED"


class SignalAction(str, Enum):
    ENTER_LONG = "ENTER_LONG"
    ENTER_SHORT = "ENTER_SHORT"
    EXIT = "EXIT"


@dataclass(frozen=True)
class Instrument:
    symbol: str              # Angel One trading symbol, e.g. "SBIN-EQ"
    token: str               # Angel One symbol token, e.g. "3045"
    exchange: str = "NSE"
    lot_size: int = 1
    tick_size: float = 0.05
    segment: str = "EQ"      # EQ | FUT | OPT  (selects the cost model)


@dataclass(frozen=True)
class Tick:
    ts: datetime
    token: str
    ltp: float
    qty: int = 0             # last traded quantity (0 if unknown)
    volume: int = 0          # cumulative day volume (0 if unknown)


@dataclass(frozen=True)
class Signal:
    action: SignalAction
    reason: str = ""


@dataclass(frozen=True)
class OrderRequest:
    instrument: Instrument
    side: Side
    quantity: int
    order_type: OrderType = OrderType.MARKET
    product: str = "INTRADAY"
    price: float | None = None
    trigger_price: float | None = None
    tag: str = ""


@dataclass(frozen=True)
class OrderResult:
    order_id: str
    status: OrderStatus
    filled_qty: int = 0
    avg_price: float = 0.0
    charges: float = 0.0
    message: str = ""


@dataclass
class Position:
    instrument: Instrument
    side: int                # +1 long, -1 short
    quantity: int            # always positive
    entry_price: float
    entry_time: datetime
    stop_loss: float | None = None
    target: float | None = None
    entry_charges: float = 0.0
    trail_distance: float | None = None
    best_close: float | None = None
    max_bars: int | None = None
    bars_held: int = 0
    tags: str = ""

    def unrealized_pnl(self, price: float) -> float:
        return (price - self.entry_price) * self.quantity * self.side


@dataclass(frozen=True)
class Trade:
    symbol: str
    direction: str           # "LONG" | "SHORT"
    quantity: int
    entry_time: datetime
    entry_price: float
    exit_time: datetime
    exit_price: float
    exit_reason: str
    charges: float
    tags: str = ""            # e.g. "gate:pass edge/cost=4.2"

    @property
    def gross_pnl(self) -> float:
        sign = 1 if self.direction == "LONG" else -1
        return (self.exit_price - self.entry_price) * self.quantity * sign

    @property
    def net_pnl(self) -> float:
        return self.gross_pnl - self.charges
