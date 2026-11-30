"""In-memory broker used for backtests and paper trading. Never touches the network."""

from __future__ import annotations

import itertools
import logging

from ..config import CostConfig
from ..models import Instrument, OrderRequest, OrderResult, OrderStatus, Side
from .base import Broker
from .costs import order_charges, segment_key

log = logging.getLogger(__name__)


def _round_to_tick(price: float, tick: float) -> float:
    if tick <= 0:
        return round(price, 2)
    return round(round(price / tick) * tick, 2)


class MockBroker(Broker):
    def __init__(self, costs: CostConfig | None = None):
        self.costs = costs or CostConfig()
        self._ids = itertools.count(1)
        self._ltp: dict[str, float] = {}
        self._net: dict[str, int] = {}
        self.orders: list[tuple[OrderRequest, OrderResult]] = []

    def connect(self) -> None:
        log.info("MockBroker connected (no real orders will be sent)")

    def set_ltp(self, symbol: str, price: float) -> None:
        self._ltp[symbol] = price

    def place_order(self, request: OrderRequest, ref_price: float | None = None) -> OrderResult:
        order_id = f"MOCK-{next(self._ids)}"
        base = ref_price if ref_price is not None else request.price
        if base is None:
            base = self._ltp.get(request.instrument.symbol)
        if base is None or base <= 0 or request.quantity <= 0:
            result = OrderResult(order_id, OrderStatus.REJECTED, message="no price or bad quantity")
            self.orders.append((request, result))
            return result

        slip = base * self.costs.slippage_pct / 100
        fill = base + slip if request.side is Side.BUY else base - slip
        fill = _round_to_tick(fill, request.instrument.tick_size)
        key = segment_key(request.instrument.segment, request.product)
        charges = order_charges(fill * request.quantity, request.side, key, self.costs).total

        signed = request.quantity if request.side is Side.BUY else -request.quantity
        sym = request.instrument.symbol
        self._net[sym] = self._net.get(sym, 0) + signed

        result = OrderResult(
            order_id, OrderStatus.COMPLETE, request.quantity, fill, charges=charges
        )
        self.orders.append((request, result))
        return result

    def cancel_order(self, order_id: str) -> bool:
        return False  # mock orders fill instantly

    def get_positions(self) -> list[dict]:
        return [{"symbol": s, "netqty": q} for s, q in self._net.items() if q != 0]

    def get_ltp(self, instrument: Instrument) -> float:
        if instrument.symbol not in self._ltp:
            raise KeyError(f"No price for {instrument.symbol}")
        return self._ltp[instrument.symbol]
