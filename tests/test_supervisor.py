from dataclasses import replace
from datetime import date, datetime, timedelta

import pandas as pd
import pytest

from trading_bot.config import FeedConfig, SupervisorConfig
from trading_bot.execution.live_runner import LiveRunner
from trading_bot.broker import MockBroker
from trading_bot.models import Instrument, Tick
from trading_bot.risk import KillSwitch
from trading_bot.supervisor import events, news
from trading_bot.supervisor.brief import build_brief, log_decision, recent_decisions, render_markdown
from trading_bot.supervisor.overrides import (OverrideError, OverridePermissionError, OverrideStore,
                                              OverrideView)
from trading_bot.supervisor.rules import suggest, underlying

NOW = datetime(2026, 12, 1, 10, 0)


@pytest.fixture
def store(tmp_path):
    return OverrideStore(tmp_path / "bot.db", agent_max_hours=72)


# ---- overrides: permissions -------------------------------------------
def test_agent_override_needs_reason_and_bounded_expiry(store):
    with pytest.raises(OverrideError):
        store.add("agent", "global", "*", "pause_entries", "short", NOW + timedelta(hours=1), now=NOW)
    with pytest.raises(OverrideError):
        store.add("agent", "global", "*", "pause_entries", "a valid long reason", None, now=NOW)
    with pytest.raises(OverrideError):
        store.add("agent", "global", "*", "pause_entries", "a valid long reason",
                  NOW + timedelta(hours=100), now=NOW)
    o = store.add("agent", "symbol", "sbin-eq", "pause_entries", "results tomorrow, gap risk",
                  NOW + timedelta(hours=24), now=NOW)
    assert o.target == "SBIN-EQ" and o.actor == "agent"


def test_size_cap_can_only_shrink(store):
    for bad in (0, 1.5, -1, None):
        with pytest.raises(OverrideError):
            store.add("user", "global", "*", "size_cap", "x", value=bad, now=NOW)
    assert store.add("user", "global", "*", "size_cap", "x", value=0.5, now=NOW).value == 0.5
    with pytest.raises(OverrideError):
        store.add("user", "global", "*", "raise_size", "x", now=NOW)   # no risk-increasing actions


def test_agent_cannot_lift_user_override(store):
    user_o = store.add("user", "global", "*", "pause_entries", "I want a break", now=NOW)
    with pytest.raises(OverridePermissionError):
        store.revoke(user_o.id, "agent", "market looks fine")
    agent_o = store.add("agent", "global", "*", "size_cap", "volatile open, halve size",
                        NOW + timedelta(hours=2), value=0.5, now=NOW)
    store.revoke(agent_o.id, "agent", "volatility normalised")
    assert [o.id for o in store.active(NOW)] == [user_o.id]
    store.revoke(user_o.id, "user", "back to normal")
    assert store.active(NOW) == []


def test_expired_overrides_are_inactive(store):
    store.add("agent", "global", "*", "pause_entries", "expiry day caution", NOW + timedelta(hours=1), now=NOW)
    assert len(store.active(NOW)) == 1
    assert store.active(NOW + timedelta(hours=2)) == []


def test_override_view_decisions(store):
    view = OverrideView(store, refresh_seconds=0)
    assert view.entry_decision(NOW, "ema_crossover", "SBIN-EQ").allowed
    store.add("agent", "strategy", "ema_crossover", "size_cap", "strategy underperforming live",
              NOW + timedelta(hours=5), value=0.5, now=NOW)
    store.add("agent", "global", "*", "size_cap", "rbi policy day caution", NOW + timedelta(hours=5),
              value=0.25, now=NOW)
    d = view.entry_decision(NOW, "ema_crossover", "SBIN-EQ")
    assert d.allowed and d.size_multiplier == 0.25            # most restrictive wins
    store.add("agent", "symbol", "INFY-EQ", "flatten", "regulatory news on infosys",
              NOW + timedelta(hours=5), now=NOW)
    assert not view.entry_decision(NOW, "ema_crossover", "INFY-EQ").allowed
    assert view.flatten_reason(NOW, "ema_crossover", "INFY-EQ")
    assert view.flatten_reason(NOW, "ema_crossover", "SBIN-EQ") is None


def test_override_view_fails_safe(tmp_path):
    class Broken(OverrideStore):
        def active(self, now=None):
            raise RuntimeError("disk gone")
    view = OverrideView(Broken(tmp_path / "x.db"), refresh_seconds=0)
    d = view.entry_decision(NOW, "s", "X")
    assert not d.allowed and "unreadable" in d.reasons[0]


# ---- engine integration --------------------------------------------------
def _runner(no_cost_settings, view):
    settings = replace(no_cost_settings, feed=FeedConfig(candle_seconds=60))
    r = LiveRunner(settings, "ema_crossover", {"fast": 3, "slow": 8}, [Instrument("AAA-EQ", "7")],
                   MockBroker(settings.costs), KillSwitch(None), overrides=view)
    hist = pd.DataFrame({"open": 100.0, "high": 100.0, "low": 100.0,
                         "close": [100.0] * 20 + [99.0] * 5, "volume": 1},
                        index=pd.date_range("2026-01-05 09:15", periods=25, freq="1min"))
    r.preload_history("AAA-EQ", hist)
    return r


def _cross_up(r):
    t = datetime(2026, 1, 5, 9, 40)
    r.process_tick("AAA-EQ", Tick(t, "7", 105.0))
    r.process_tick("AAA-EQ", Tick(t + timedelta(seconds=61), "7", 106.0))
    return r.slots["AAA-EQ"].engine


def test_engine_pause_blocks_entry(store, no_cost_settings):
    store.add("user", "symbol", "AAA-EQ", "pause_entries", "manual pause")
    eng = _cross_up(_runner(no_cost_settings, OverrideView(store, 0)))
    assert eng.position is None


def test_engine_size_cap_shrinks_quantity(store, no_cost_settings):
    full = _cross_up(_runner(no_cost_settings, OverrideView(store, 0))).position.quantity
    store.add("user", "global", "*", "size_cap", "half size", value=0.5)
    half = _cross_up(_runner(no_cost_settings, OverrideView(store, 0))).position.quantity
    assert half == full // 2


def test_engine_flatten_closes_position(store, no_cost_settings):
    view = OverrideView(store, 0)
    r = _runner(no_cost_settings, view)
    eng = _cross_up(r)
    assert eng.position is not None
    store.add("user", "symbol", "AAA-EQ", "flatten", "get out now")
    r.process_tick("AAA-EQ", Tick(datetime(2026, 1, 5, 9, 41, 30), "7", 106.2))
    assert eng.position is None and eng.trades[-1].exit_reason.startswith("supervisor_flatten")


# ---- news / events / rules -----------------------------------------------
RSS = b"""<?xml version="1.0"?><rss><channel>
<item><title>SEBI probe into Infosys insider trading &amp; disclosures</title>
<link>https://x/1</link><pubDate>Mon, 30 Nov 2026 10:00:00 +0530</pubDate>
<description>&lt;p&gt;Shares fell&lt;/p&gt;</description></item>
<item><title>TCS Q3 results: net profit rises 8%</title><link>https://x/2</link></item>
<item><title>RBI keeps repo rate unchanged</title><link>https://x/3</link></item>
</channel></rss>"""


def test_parse_and_tag_rss():
    items = news.parse_rss(RSS, "test")
    assert items[0].title == "SEBI probe into Infosys insider trading & disclosures"
    assert items[0].symbols == ("INFY",) and "regulatory" in items[0].tags
    assert items[0].published_at is not None and items[0].published_at.date() == date(2026, 11, 30)
    assert items[0].summary == "Shares fell"
    assert items[1].symbols == ("TCS",) and "results" in items[1].tags
    assert "macro" in items[2].tags and items[2].symbols == ()


def test_collect_dedupes(tmp_path):
    db = tmp_path / "bot.db"
    st = news.collect(db, (("feed", "http://unused"),), fetcher=lambda url: RSS)
    assert st["feed"] == "ok: 3 items, 3 new"
    st = news.collect(db, (("feed", "http://unused"),), fetcher=lambda url: RSS)
    assert st["feed"] == "ok: 3 items, 0 new"


def test_expiries_tuesday_and_monthly():
    ev = events.expiries(date(2026, 12, 1), date(2026, 12, 31), weekday=1)
    days = [e.date.day for e in ev]
    assert days == [1, 8, 15, 22, 29]
    assert ev[-1].title.startswith("Monthly") and all(not e.title.startswith("Monthly") for e in ev[:-1])


def test_events_file(tmp_path):
    f = tmp_path / "events.yaml"
    f.write_text("events:\n  - {date: 2026-12-02, kind: results, symbol: tcs, title: TCS Q3}\n")
    assert events.load_events_file(f)[0].symbol == "TCS"
    f.write_text("events:\n  - {date: 2026-12-02, kind: party, title: x}\n")
    with pytest.raises(ValueError):
        events.load_events_file(f)


def test_underlying():
    assert underlying("SBIN-EQ") == "SBIN"
    assert underlying("NIFTY25DEC26000CE") == "NIFTY"
    assert underlying("BANKNIFTY25DEC52000PE") == "BANKNIFTY"
    assert underlying("NFO:SENSEX26DEC85000CE") == "SENSEX"


def test_rules_suggestions():
    brief = {
        "watchlist": ["TCS-EQ", "INFY-EQ"],
        "events": [
            {"date": "2026-12-02", "kind": "results", "symbol": "TCS", "title": "TCS Q3"},
            {"date": "2026-12-01", "kind": "rbi_policy", "symbol": None, "title": "RBI"},
        ],
        "news": [{"title": "SEBI probe into Infosys", "symbols": "INFY", "tags": "regulatory"}],
        "performance": {"max_daily_loss": 2000, "realized_pnl_today": -1200,
                        "slippage_today": {"orders": 6, "avg_pct": 0.1}, "expected_slippage_pct": 0.02},
        "bot_status": {"running": True, "feed": "disconnected", "age_seconds": 5},
    }
    s = {(x.scope, x.target, x.action): x for x in suggest(brief, NOW)}
    assert ("symbol", "TCS-EQ", "pause_entries") in s
    assert ("symbol", "INFY-EQ", "pause_entries") in s
    assert ("global", "*", "pause_entries") in s          # feed disconnected
    cap = s[("global", "*", "size_cap")]
    assert cap.value == 0.5 and cap.severity == "high"    # loss rule outranks RBI/slippage
    assert all(x.expires_at > NOW for x in s.values())


def test_brief_and_decision_log(tmp_path, no_cost_settings):
    settings = replace(no_cost_settings, db_path=tmp_path / "bot.db", status_file=tmp_path / "status.json",
                       kill_switch_file=tmp_path / "KILL",
                       supervisor=SupervisorConfig(events_file=tmp_path / "none.yaml"))
    events.sync(settings.db_path, settings.supervisor.events_file)
    b = build_brief(settings, "pre_market")
    assert b["bot_status"]["running"] is False and b["sha"]
    md = render_markdown(b)
    assert "What you may do" in md and "## Upcoming events" in md
    did = log_decision(settings.db_path, "pre_market", "agent", "No action: bot not running.",
                       [], [{"idea": "add RBI date"}], b["sha"])
    assert recent_decisions(settings.db_path)[0]["id"] == did
    with pytest.raises(ValueError):
        log_decision(settings.db_path, "x", "agent", "  ")


def test_cli_agent_cannot_pose_as_user(monkeypatch):
    from trading_bot.__main__ import _actor
    from trading_bot.config import ConfigError

    monkeypatch.setenv("MCPX_ACTOR", "agent")
    with pytest.raises(ConfigError):
        _actor("user")
    assert _actor("agent") == "agent"
    monkeypatch.delenv("MCPX_ACTOR")
    assert _actor("user") == "user"
