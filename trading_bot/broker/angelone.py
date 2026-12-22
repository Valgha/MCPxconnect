"""Angel One SmartAPI adapter.

Requires `pip install -r requirements-live.txt`. Real orders are blocked unless
`live_enabled=True` is passed, which the CLI only does when `mode: live` AND
`LIVE_TRADING_CONFIRMED=yes`.
"""

from __future__ import annotations

import logging
import time as _time
from datetime import datetime, timedelta

import pandas as pd

from ..config import AngelCredentials
from ..models import Instrument, OrderRequest, OrderResult, OrderStatus, OrderType
from .base import Broker, BrokerError, LiveTradingDisabled
from .log_redaction import protect_smartapi_logs

log = logging.getLogger(__name__)

# Max days of history SmartAPI returns per getCandleData request, by interval.
MAX_DAYS_PER_REQUEST = {
    "ONE_MINUTE": 30,
    "THREE_MINUTE": 60,
    "FIVE_MINUTE": 100,
    "TEN_MINUTE": 100,
    "FIFTEEN_MINUTE": 200,
    "THIRTY_MINUTE": 200,
    "ONE_HOUR": 400,
    "ONE_DAY": 2000,
}
_REQUEST_GAP_SEC = 0.6  # official limit: 2 historical requests/second, 40/minute


def _retry_when_rate_limited(call, waits=(2, 5, 10, 20), sleep=_time.sleep):
    """Angel One answers 'exceeding access rate' as plain text, which SmartApi raises as an exception."""
    for wait in (*waits, None):
        try:
            return call()
        except Exception as exc:  # noqa: BLE001 - SmartApi's DataException; anything else is re-raised
            if wait is None or "access rate" not in str(exc):
                raise
            log.warning("Angel One rate limit; retrying in %ds", wait)
            sleep(wait)


class AngelOneBroker(Broker):
    def __init__(self, credentials: AngelCredentials, live_enabled: bool = False):
        self._creds = credentials
        self.live_enabled = live_enabled
        self._api = None
        self._refresh_token: str | None = None
        self.jwt_token: str | None = None
        self.feed_token: str | None = None

    @property
    def api_key(self) -> str:
        return self._creds.api_key

    @property
    def client_code(self) -> str:
        return self._creds.client_code

    # ---- session -------------------------------------------------------
    def connect(self) -> None:
        try:
            import pyotp
            from SmartApi import SmartConnect
        except ImportError as exc:
            raise BrokerError(
                "Angel One packages missing: run `pip install -r requirements-live.txt`"
            ) from exc

        c = self._creds
        protect_smartapi_logs(c.api_key, c.client_code, c.mpin, c.totp_secret)
        self._api = SmartConnect(api_key=self._creds.api_key)
        totp = pyotp.TOTP(self._creds.totp_secret).now()
        resp = self._api.generateSession(self._creds.client_code, self._creds.mpin, totp)
        if not resp or not resp.get("status"):
            msg = (resp or {}).get("message", "unknown error")
            raise BrokerError(f"Angel One login failed: {msg}")
        self._refresh_token = resp["data"].get("refreshToken")
        self.jwt_token = resp["data"].get("jwtToken")
        self.feed_token = self._api.getfeedToken()
        protect_smartapi_logs(self.jwt_token, self._refresh_token, self.feed_token)
        log.info("Logged in to Angel One (live orders %s)", "ENABLED" if self.live_enabled else "disabled")

    def _require(self):
        if self._api is None:
            raise BrokerError("Not connected; call connect() first")
        return self._api

    def profile(self) -> dict:
        resp = self._require().getProfile(self._refresh_token)
        return resp.get("data") or {}

    def funds(self) -> dict:
        resp = self._require().rmsLimit() or {}
        if not resp.get("status"):      # login and profile succeed even with a wrong API key; this doesn't
            raise BrokerError(f"Angel One refused the funds request: {resp.get('message', 'no response')}")
        return resp.get("data") or {}

    def close(self, logout: bool = True) -> None:
        if self._api is not None:
            try:
                if logout:
                    self._api.terminateSession(self._creds.client_code)
            except Exception:  # noqa: BLE001
                log.warning("terminateSession failed", exc_info=True)
            self._api = None

    # ---- orders --------------------------------------------------------
    def place_order(self, request: OrderRequest, ref_price: float | None = None) -> OrderResult:
        if not self.live_enabled:
            raise LiveTradingDisabled(
                "Real orders are disabled. Set `mode: live` in settings.yaml and "
                "LIVE_TRADING_CONFIRMED=yes in .env to enable."
            )
        api = self._require()
        is_stop = request.order_type in (OrderType.STOPLOSS_LIMIT, OrderType.STOPLOSS_MARKET)
        params = {
            "variety": "STOPLOSS" if is_stop else "NORMAL",
            "tradingsymbol": request.instrument.symbol,
            "symboltoken": request.instrument.token,
            "transactiontype": request.side.value,
            "exchange": request.instrument.exchange,
            "ordertype": request.order_type.value,
            "producttype": request.product,
            "duration": "DAY",
            "price": str(request.price or 0),
            "triggerprice": str(request.trigger_price or 0),
            "squareoff": "0",
            "stoploss": "0",
            "quantity": str(request.quantity),
            "ordertag": request.tag[:20] if request.tag else "",
        }
        try:
            resp = api.placeOrder(params)
        except Exception as exc:  # noqa: BLE001
            log.error("placeOrder failed for %s: %s", request.instrument.symbol, exc)
            return OrderResult("", OrderStatus.REJECTED, message=str(exc))

        order_id = resp if isinstance(resp, str) else (resp or {}).get("data", {}).get("orderid", "")
        if not order_id:
            return OrderResult("", OrderStatus.REJECTED, message=f"no order id: {resp!r}")
        log.info("Order placed %s %s x%d -> %s", request.side.value,
                 request.instrument.symbol, request.quantity, order_id)
        # Fill confirmation comes from the order book / order-update stream (next milestone).
        return OrderResult(order_id, OrderStatus.PENDING)

    def cancel_order(self, order_id: str) -> bool:
        if not self.live_enabled:
            raise LiveTradingDisabled("Real order actions are disabled")
        resp = self._require().cancelOrder(order_id, "NORMAL")
        return bool(resp)

    def get_positions(self) -> list[dict]:
        resp = self._require().position()
        return (resp or {}).get("data") or []

    def get_ltp(self, instrument: Instrument) -> float:
        resp = self._require().ltpData(instrument.exchange, instrument.symbol, instrument.token)
        data = (resp or {}).get("data")
        if not data:
            raise BrokerError(f"No LTP for {instrument.symbol}: {resp!r}")
        return float(data["ltp"])

    # ---- history -------------------------------------------------------
    def candles_raw(self, instrument: Instrument, interval: str, start: datetime, end: datetime) -> dict:
        """One getCandleData call; returns the untouched API response (for saving as-is)."""
        return self._require().getCandleData({
            "exchange": instrument.exchange,
            "symboltoken": instrument.token,
            "interval": interval,
            "fromdate": start.strftime("%Y-%m-%d %H:%M"),
            "todate": end.strftime("%Y-%m-%d %H:%M"),
        }) or {}

    def get_candles(
        self, instrument: Instrument, interval: str, start: datetime, end: datetime
    ) -> pd.DataFrame:
        if interval not in MAX_DAYS_PER_REQUEST:
            raise ValueError(f"Unknown interval {interval}; use one of {list(MAX_DAYS_PER_REQUEST)}")
        api = self._require()
        step = timedelta(days=MAX_DAYS_PER_REQUEST[interval])
        rows: list[list] = []
        chunk_start = start
        while chunk_start < end:
            chunk_end = min(chunk_start + step, end)
            params = {
                "exchange": instrument.exchange,
                "symboltoken": instrument.token,
                "interval": interval,
                "fromdate": chunk_start.strftime("%Y-%m-%d %H:%M"),
                "todate": chunk_end.strftime("%Y-%m-%d %H:%M"),
            }
            resp = _retry_when_rate_limited(lambda: api.getCandleData(params))
            if not resp or not resp.get("status"):
                raise BrokerError(f"getCandleData failed: {(resp or {}).get('message')}")
            rows.extend(resp.get("data") or [])
            chunk_start = chunk_end
            _time.sleep(_REQUEST_GAP_SEC)

        df = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
        if df.empty:
            return df.set_index("timestamp")
        ts = pd.to_datetime(df["timestamp"])
        if ts.dt.tz is not None:
            ts = ts.dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
        df["timestamp"] = ts
        return df.drop_duplicates("timestamp").set_index("timestamp").sort_index()
