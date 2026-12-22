import numpy as np
import pytest

from trading_bot.broker.costs import order_charges, order_charges_array, round_trip_breakeven_pct, segment_key
from trading_bot.config import CostConfig
from trading_bot.models import Side

COSTS = CostConfig(brokerage_per_order=20, gst_pct=18, sebi_per_crore=10)


def test_segment_key():
    assert segment_key("EQ", "INTRADAY") == "EQ_INTRADAY"
    assert segment_key("EQ", "DELIVERY") == "EQ_DELIVERY"
    assert segment_key("OPT", "INTRADAY") == "OPT"
    assert segment_key("FUT", "CARRYFORWARD") == "FUT"


def test_equity_intraday_breakdown():
    turnover = 100_000
    buy = order_charges(turnover, Side.BUY, "EQ_INTRADAY", COSTS)
    sell = order_charges(turnover, Side.SELL, "EQ_INTRADAY", COSTS)
    assert buy.brokerage == 20                      # min(20, 0.03% = 30)
    assert buy.stt == 0 and sell.stt == pytest.approx(25)       # 0.025% on sell only
    assert buy.stamp == pytest.approx(3) and sell.stamp == 0    # 0.003% on buy only
    assert buy.exchange == pytest.approx(2.97)
    assert buy.sebi == pytest.approx(0.1)
    assert buy.gst == pytest.approx((20 + 2.97 + 0.1) * 0.18, abs=1e-3)


def test_small_equity_order_uses_pct_brokerage():
    assert order_charges(10_000, Side.BUY, "EQ_INTRADAY", COSTS).brokerage == pytest.approx(3)


def test_options_flat_brokerage_and_sell_stt():
    sell = order_charges(50_000, Side.SELL, "OPT", COSTS)
    assert sell.brokerage == 20
    assert sell.stt == pytest.approx(75)            # 0.15% of premium turnover


def test_futures_sell_stt_is_the_april_2026_rate():
    assert order_charges(1_000_000, Side.SELL, "FUT", COSTS).stt == pytest.approx(500)      # 0.05%
    assert order_charges(1_000_000, Side.BUY, "FUT", COSTS).stt == 0


@pytest.mark.parametrize("key", ["EQ_INTRADAY", "EQ_DELIVERY", "FUT", "OPT"])
@pytest.mark.parametrize("side", [Side.BUY, Side.SELL])
def test_array_charges_match_single_orders(key, side):
    turnover = np.array([900.0, 12_345.6, 250_000.0, 1_657_500.0])
    want = [order_charges(t, side, key, COSTS).total for t in turnover]
    assert np.allclose(order_charges_array(turnover, side, key, COSTS), want, atol=0.011)


def test_overrides_and_multiplier():
    costs = CostConfig(overrides={"OPT": {"stt_sell_pct": 0.2}}, multiplier=2)
    sell = order_charges(50_000, Side.SELL, "OPT", costs)
    assert sell.stt == pytest.approx(200)
    assert sell.brokerage == 40


def test_breakeven():
    be = round_trip_breakeven_pct(500, 200, "EQ_INTRADAY", COSTS)
    assert 0.05 < be < 0.2
