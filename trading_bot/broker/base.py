"""Broker interface. Strategies and the engine only ever talk to this."""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime

import pandas as pd

from ..models import Instrument, OrderRequest, OrderResult


class BrokerError(RuntimeError):
    """Broker/API failure."""


class LiveTradingDisabled(BrokerError):
    """Raised when a real order is attempted without both live-trading locks."""


class Broker(ABC):
    @abstractmethod
    def connect(self) -> None: ...

    @abstractmethod
    def place_order(self, request: OrderRequest, ref_price: float | None = None) -> OrderResult:
        """Send an order. `ref_price` is the price the engine expects (used by MockBroker)."""

    @abstractmethod
    def cancel_order(self, order_id: str) -> bool: ...

    @abstractmethod
    def get_positions(self) -> list[dict]: ...

    @abstractmethod
    def get_ltp(self, instrument: Instrument) -> float: ...

    def get_candles(
        self, instrument: Instrument, interval: str, start: datetime, end: datetime
    ) -> pd.DataFrame:
        raise NotImplementedError(f"{type(self).__name__} does not provide historical candles")

    def close(self) -> None:
        """Release the session (optional)."""
