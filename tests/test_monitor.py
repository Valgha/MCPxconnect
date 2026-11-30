from __future__ import annotations

import http.client
import json
import sqlite3
import threading
from dataclasses import replace

import pytest

from trading_bot.broker import MockBroker
from trading_bot.config import FeedConfig
from trading_bot.execution.live_runner import LiveRunner
from trading_bot.feed import ReplayTickSource, generate_synthetic_ticks
from trading_bot.models import Instrument
from trading_bot.monitor import StatusWriter, read_status, write_json_atomic
from trading_bot.monitor.panel import build_status, create_server
from trading_bot.risk import KillSwitch
from trading_bot.storage import SqliteJournal
from trading_bot.storage.journal import SCHEMA


@pytest.fixture
def settings(tmp_path, no_cost_settings):
    return replace(no_cost_settings, feed=FeedConfig(candle_seconds=60),
                   db_path=tmp_path / "bot.db", status_file=tmp_path / "status.json",
                   kill_switch_file=tmp_path / "KILL_SWITCH")


def test_write_json_atomic_and_read(tmp_path):
    path = tmp_path / "s" / "status.json"
    assert write_json_atomic(path, {"a": 1})
    assert read_status(path) == {"a": 1}
    assert list(path.parent.glob("*.tmp")) == []
    assert read_status(tmp_path / "missing.json") is None


def test_status_writer_throttles(tmp_path):
    t = [0.0]
    w = StatusWriter(tmp_path / "s.json", interval=2.0, clock=lambda: t[0])
    calls = []
    snap = lambda: calls.append(1) or {"n": len(calls)}  # noqa: E731
    assert w.maybe_write(snap)
    t[0] = 1.0
    assert not w.maybe_write(snap)
    assert w.maybe_write(snap, force=True)
    t[0] = 3.5
    assert w.maybe_write(snap)
    assert len(calls) == 3


def _replay(settings, tmp_path, writer=None):
    path = generate_synthetic_ticks(tmp_path / "ticks", symbol="AAA-EQ", token="7", ticks_per_minute=10)
    src = ReplayTickSource([path])
    journal = SqliteJournal(settings.db_path, "replay-t", autocommit_every=100)
    journal.start_run("replay", "ema_crossover", {}, src.symbols)
    runner = LiveRunner(settings, "ema_crossover", {"fast": 3, "slow": 8}, [Instrument("AAA-EQ", "7")],
                        MockBroker(settings.costs), KillSwitch(settings.kill_switch_file),
                        journal=journal, status_writer=writer, mode="replay", run_id="replay-t")
    metrics = runner.run_replay(src)
    journal.end_run(metrics)
    journal.close()
    return runner, metrics


def test_runner_snapshot_contents(settings, tmp_path):
    runner, metrics = _replay(settings, tmp_path, StatusWriter(settings.status_file, interval=3600))
    status = read_status(settings.status_file)
    assert status["mode"] == "replay" and status["run_id"] == "replay-t"
    assert status["feed"] == "stopped"                     # final forced write
    assert status["kill_switch"]["active"] is False
    sym = status["symbols"][0]
    assert sym["symbol"] == "AAA-EQ" and sym["last_price"] is not None
    assert sym["trades"] == metrics["trades"]
    assert status["equity"] == pytest.approx(100000 + metrics["net_pnl"], abs=0.05)
    assert set(status["risk"]) >= {"realized_pnl_today", "trades_today", "open_positions"}


def test_snapshot_shows_open_position(settings):
    from datetime import datetime, timedelta

    import pandas as pd

    from trading_bot.models import Tick

    runner = LiveRunner(settings, "ema_crossover", {"fast": 3, "slow": 8}, [Instrument("AAA-EQ", "7")],
                        MockBroker(settings.costs), KillSwitch(None))
    hist = pd.DataFrame({"open": 100.0, "high": 100.0, "low": 100.0,
                         "close": [100.0] * 20 + [99.0] * 5, "volume": 1},
                        index=pd.date_range("2026-01-05 09:15", periods=25, freq="1min"))
    runner.preload_history("AAA-EQ", hist)
    t = datetime(2026, 1, 5, 9, 40)
    runner.process_tick("AAA-EQ", Tick(t, "7", 105.0))
    runner.process_tick("AAA-EQ", Tick(t + timedelta(seconds=61), "7", 106.0))
    runner.process_tick("AAA-EQ", Tick(t + timedelta(seconds=62), "7", 106.5))
    snap = runner.snapshot()
    pos = snap["symbols"][0]["position"]
    assert pos["direction"] == "LONG" and pos["entry_price"] == 106.0
    assert pos["unrealized_pnl"] == pytest.approx(0.5 * pos["quantity"])
    assert snap["open_pnl"] == pos["unrealized_pnl"]
    assert snap["risk"]["open_positions"] == 1


def test_build_status_without_bot_or_db(settings):
    out = build_status(settings)
    assert out["bot_running"] is False and out["status"] is None
    assert out["trades"] == [] and out["runs"] == []


def test_build_status_reads_db(settings, tmp_path):
    _replay(settings, tmp_path, StatusWriter(settings.status_file, interval=3600))
    out = build_status(settings)
    assert out["bot_running"] is False                      # session ended (feed stopped)
    assert out["current_run"]["run_id"] == "replay-t"
    assert len(out["trades"]) == min(30, out["current_run"]["trades"])
    assert out["runs"][0]["run_id"] == "replay-t"


# ---- HTTP API -----------------------------------------------------------------
@pytest.fixture
def panel(settings):
    def start(token=None):
        server = create_server(settings, "127.0.0.1", 0, token=token or "")
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        return server.server_address[1]

    servers: list = []
    yield start
    for s in servers:
        s.shutdown()
        s.server_close()


def _req(port, method, path, body=None, headers=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    hdrs = {"Host": f"127.0.0.1:{port}", **(headers or {})}
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        hdrs.setdefault("Content-Type", "application/json")
    conn.request(method, path, body=data, headers=hdrs)
    resp = conn.getresponse()
    payload = resp.read()
    conn.close()
    return resp.status, payload


def test_panel_page_and_status(panel):
    port = panel()
    status, body = _req(port, "GET", "/")
    assert status == 200 and b"MCPx Control Panel" in body
    status, body = _req(port, "GET", "/api/status")
    assert status == 200 and json.loads(body)["bot_running"] is False
    assert _req(port, "GET", "/nope")[0] == 404


def test_panel_kill_and_resume(panel, settings):
    port = panel()
    status, body = _req(port, "POST", "/api/kill", {"reason": "test stop"})
    assert status == 200 and json.loads(body)["kill_switch"]["active"] is True
    assert KillSwitch(settings.kill_switch_file).active
    assert "test stop" in KillSwitch(settings.kill_switch_file).reason
    status, body = _req(port, "POST", "/api/resume", {})
    assert status == 200 and json.loads(body)["kill_switch"]["active"] is False
    assert not settings.kill_switch_file.exists()


def test_panel_rejects_unsafe_requests(panel, settings):
    port = panel()
    # form posts (no JSON) are refused -> blocks simple cross-site forms
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    conn.request("POST", "/api/kill", body="reason=x",
                 headers={"Host": f"127.0.0.1:{port}", "Content-Type": "application/x-www-form-urlencoded"})
    assert conn.getresponse().status == 415
    conn.close()
    # cross-origin browser request
    assert _req(port, "POST", "/api/kill", {}, {"Origin": "https://evil.example"})[0] == 403
    # DNS-rebinding style Host header
    assert _req(port, "GET", "/api/status", headers={"Host": "evil.example"})[0] == 403
    assert not settings.kill_switch_file.exists()


def test_panel_token(panel, settings):
    port = panel(token="s3cret")
    assert _req(port, "GET", "/")[0] == 200                       # page itself is public
    assert _req(port, "GET", "/api/status")[0] == 401
    assert _req(port, "POST", "/api/kill", {})[0] == 401
    assert _req(port, "GET", "/api/status", headers={"X-Panel-Token": "wrong"})[0] == 401
    assert _req(port, "GET", "/api/status", headers={"X-Panel-Token": "s3cret"})[0] == 200
    assert not settings.kill_switch_file.exists()


def test_non_loopback_requires_token(settings):
    with pytest.raises(ValueError):
        create_server(settings, "0.0.0.0", 0, token="")


def test_new_views_exist(tmp_path):
    conn = sqlite3.connect(tmp_path / "x.db")
    conn.executescript(SCHEMA)
    names = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'view'")}
    assert {"daily_pnl", "run_summary", "pnl_by_hour", "pnl_by_symbol", "pnl_by_exit_reason",
            "slippage_stats", "run_costs"} <= names
