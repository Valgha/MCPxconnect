"""Pre-trade risk checks, position sizing and daily limits.

One RiskManager can be shared by several engines (one per symbol) so limits are
enforced across the whole account.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from datetime import date, datetime

from ..config import RiskConfig
from .kill_switch import KillSwitch

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class RiskDecision:
    approved: bool
    reason: str = ""


class RiskManager:
    def __init__(self, config: RiskConfig, capital: float, kill_switch: KillSwitch):
        self.config = config
        self.capital = capital
        self.kill_switch = kill_switch
        self.open_positions = 0
        self._day: date | None = None
        self.realized_pnl_today = 0.0
        self.trades_today = 0

    def roll_day(self, now: datetime) -> None:
        if self._day != now.date():
            self._day = now.date()
            self.realized_pnl_today = 0.0
            self.trades_today = 0

    # ---- sizing --------------------------------------------------------
    def position_size(self, entry_price: float, stop_loss: float | None, lot_size: int = 1) -> int:
        if entry_price <= 0:
            return 0
        max_by_value = math.floor(
            self.capital * self.config.max_position_value_pct / 100 / entry_price
        )
        qty = max_by_value
        if stop_loss is not None:
            per_unit_risk = abs(entry_price - stop_loss)
            if per_unit_risk <= 0:
                return 0
            risk_amount = self.capital * self.config.risk_per_trade_pct / 100
            qty = min(qty, math.floor(risk_amount / per_unit_risk))
        lot = max(1, lot_size)
        return max(0, (qty // lot) * lot)

    # ---- checks --------------------------------------------------------
    def daily_loss_reached(self, unrealized_pnl: float = 0.0) -> bool:
        return self.realized_pnl_today + unrealized_pnl <= -self.config.max_daily_loss

    def can_enter(self, now: datetime) -> RiskDecision:
        self.roll_day(now)
        if self.kill_switch.active:
            return RiskDecision(False, f"kill switch active ({self.kill_switch.reason})")
        if self.daily_loss_reached():
            return RiskDecision(False, "max daily loss reached")
        if self.trades_today >= self.config.max_trades_per_day:
            return RiskDecision(False, "max trades per day reached")
        if self.open_positions >= self.config.max_open_positions:
            return RiskDecision(False, "max open positions reached")
        return RiskDecision(True)

    # ---- bookkeeping ---------------------------------------------------
    def restore_day(self, now: datetime, net_pnls: list[float]) -> None:
        """After a restart: count what was already traded today against today's limits."""
        self.roll_day(now)
        self.trades_today += len(net_pnls)
        self.realized_pnl_today += sum(net_pnls)

    def record_entry(self, now: datetime) -> None:
        self.roll_day(now)
        self.trades_today += 1
        self.open_positions += 1

    def record_exit(self, now: datetime, net_pnl: float) -> None:
        self.roll_day(now)
        self.open_positions = max(0, self.open_positions - 1)
        self.realized_pnl_today += net_pnl
        if self.daily_loss_reached():
            log.warning("Daily loss limit reached (%.2f); no new entries today",
                        self.realized_pnl_today)
