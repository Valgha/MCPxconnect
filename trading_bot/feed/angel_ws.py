"""Angel One SmartAPI WebSocket v2 live tick feed.

Runs the SmartAPI socket in a background thread and hands parsed `Tick`s to a callback
(the runner puts them on a queue and processes them on its own thread).
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from datetime import datetime

from ..broker.angelone import AngelOneBroker
from ..broker.base import BrokerError
from ..models import Instrument, Tick

log = logging.getLogger(__name__)

EXCHANGE_TYPE = {"NSE": 1, "NFO": 2, "BSE": 3, "BFO": 4, "MCX": 5, "NCDEX": 7, "CDS": 13}
MODE_LTP, MODE_QUOTE, MODE_SNAP_QUOTE = 1, 2, 3


def parse_message(message: dict) -> Tick | None:
    """Convert a SmartWebSocketV2 binary-decoded message into a Tick."""
    try:
        token = str(message["token"]).strip("\x00 ")
        ltp = float(message["last_traded_price"]) / 100  # paise -> rupees
        ts_ms = message.get("exchange_timestamp")
        ts = datetime.fromtimestamp(ts_ms / 1000) if ts_ms else datetime.now()
        return Tick(ts, token, ltp,
                    int(message.get("last_traded_quantity") or 0),
                    int(message.get("volume_trade_for_the_day") or 0))
    except (KeyError, TypeError, ValueError):
        return None


class AngelTickFeed:
    def __init__(self, broker: AngelOneBroker, instruments: list[Instrument], mode: int = MODE_QUOTE):
        self.broker = broker
        self.instruments = instruments
        self.mode = mode
        self._ws = None
        self._thread: threading.Thread | None = None
        self.connected = threading.Event()
        self.last_error: str | None = None
        self._stopping = threading.Event()

    def _token_list(self) -> list[dict]:
        groups: dict[int, list[str]] = {}
        for inst in self.instruments:
            if inst.exchange not in EXCHANGE_TYPE:
                raise BrokerError(f"Unsupported exchange for feed: {inst.exchange}")
            groups.setdefault(EXCHANGE_TYPE[inst.exchange], []).append(inst.token)
        return [{"exchangeType": k, "tokens": v} for k, v in groups.items()]

    def start(self, on_tick: Callable[[Tick], None]) -> None:
        try:
            from SmartApi.smartWebSocketV2 import SmartWebSocketV2
        except ImportError as exc:
            raise BrokerError("Run `pip install -r requirements-live.txt`") from exc
        if not (self.broker.jwt_token and self.broker.feed_token):
            raise BrokerError("Broker not connected; call broker.connect() first")

        stopping = self._stopping = threading.Event()

        class Socket(SmartWebSocketV2):
            """The library treats our own shutdown as an error and reconnects, which would leave
            one more live connection behind after every session. Once stopped, stay stopped."""

            def _on_error(self, wsapp, error):
                if not stopping.is_set():
                    super()._on_error(wsapp, error)

            def connect(self):
                if not stopping.is_set():
                    super().connect()

        ws = Socket(self.broker.jwt_token, self.broker.api_key,
                    self.broker.client_code, self.broker.feed_token)
        token_list = self._token_list()

        def _on_open(wsapp):
            log.info("Tick feed connected; subscribing %d instruments", len(self.instruments))
            ws.subscribe("mcpx", self.mode, token_list)
            self.connected.set()

        def _on_data(wsapp, message):
            tick = parse_message(message) if isinstance(message, dict) else None
            if tick is not None:
                on_tick(tick)

        def _on_error(wsapp, error):
            self.last_error = str(error)
            log.error("Tick feed error: %s", error)
            if str(error) == "Connection closed":          # the library has given up reconnecting
                self.connected.clear()

        def _on_close(wsapp):
            self.connected.clear()
            log.warning("Tick feed closed")

        ws.on_open, ws.on_data, ws.on_error, ws.on_close = _on_open, _on_data, _on_error, _on_close
        self._ws = ws

        def _run():
            # The library's own close handler crashes (wrong signature), so on_close may never fire.
            try:
                ws.connect()
            finally:
                self.connected.clear()

        self._thread = threading.Thread(target=_run, name="angel-ws", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stopping.set()
        if self._ws is not None:
            try:
                self._ws.close_connection()
            except Exception:  # noqa: BLE001
                log.warning("Error closing tick feed", exc_info=True)
            self._ws = None
