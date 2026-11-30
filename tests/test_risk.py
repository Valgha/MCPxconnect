from datetime import datetime

from trading_bot.config import RiskConfig
from trading_bot.risk import KillSwitch, RiskManager


def _rm(**overrides) -> RiskManager:
    cfg = RiskConfig(**{"risk_per_trade_pct": 1.0, "max_daily_loss": 2000, "max_trades_per_day": 2,
                        "max_open_positions": 1, "max_position_value_pct": 50, **overrides})
    return RiskManager(cfg, capital=100000, kill_switch=KillSwitch(None))


NOW = datetime(2026, 1, 5, 10, 0)


def test_position_size_by_risk_and_value_cap():
    rm = _rm()
    # risk 1000 / 5 per share = 200, value cap 50000/500 = 100 -> 100
    assert rm.position_size(500, 495) == 100
    # risk 1000 / 20 = 50 < cap
    assert rm.position_size(500, 480) == 50
    # lot sizing rounds down
    assert rm.position_size(500, 480, lot_size=15) == 45
    assert rm.position_size(500, 500) == 0
    assert rm.position_size(500, None) == 100


def test_limits_block_entries():
    rm = _rm()
    assert rm.can_enter(NOW).approved
    rm.record_entry(NOW)
    assert not rm.can_enter(NOW).approved  # max open positions
    rm.record_exit(NOW, -100)
    rm.record_entry(NOW)
    rm.record_exit(NOW, -100)
    decision = rm.can_enter(NOW)
    assert not decision.approved and "trades per day" in decision.reason


def test_daily_loss_blocks_then_resets_next_day():
    rm = _rm(max_trades_per_day=10)
    rm.record_entry(NOW)
    rm.record_exit(NOW, -2500)
    assert "daily loss" in rm.can_enter(NOW).reason
    assert rm.can_enter(datetime(2026, 1, 6, 9, 30)).approved


def test_kill_switch_file(tmp_path):
    path = tmp_path / "KILL"
    ks = KillSwitch(path)
    rm = RiskManager(RiskConfig(), 100000, ks)
    assert rm.can_enter(NOW).approved
    ks.activate("test")
    assert path.exists()
    # a second instance (e.g. the running bot) sees it via the file
    assert KillSwitch(path).active
    assert "kill switch" in rm.can_enter(NOW).reason
    ks.deactivate()
    assert rm.can_enter(NOW).approved
