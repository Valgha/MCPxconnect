"""Local control panel: `python -m trading_bot panel`.

Stdlib-only HTTP server (no extra dependencies). Serves one page that polls:
  GET  /api/status   live snapshot (state/status.json) + recent trades/runs from the DB
  POST /api/kill     activate the kill switch   body: {"reason": "..."}
  POST /api/resume   clear the kill switch

Security:
  * binds to 127.0.0.1 by default; a non-loopback host requires PANEL_TOKEN
  * if PANEL_TOKEN is set (in .env), every /api call needs header X-Panel-Token
  * Host header must be the bound host (blocks DNS-rebinding)
  * POSTs must be JSON and same-origin (blocks cross-site form posts)
"""

from __future__ import annotations

import hmac
import json
import logging
import os
import sqlite3
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import load_dotenv

from ..config import ROOT, Settings
from ..risk.kill_switch import KillSwitch
from .status import read_status

log = logging.getLogger(__name__)

STATIC = Path(__file__).with_name("static")
LOOPBACK = {"127.0.0.1", "localhost", "::1"}
STALE_AFTER_SECONDS = 10
MAX_BODY = 4096


def _connect_ro(db_path: Path) -> sqlite3.Connection | None:
    if not db_path.exists():
        return None
    conn = sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True, timeout=2)
    conn.row_factory = sqlite3.Row
    return conn


def _rows(conn: sqlite3.Connection, sql: str, params: tuple = ()) -> list[dict]:
    try:
        return [dict(r) for r in conn.execute(sql, params).fetchall()]
    except sqlite3.Error as exc:
        log.debug("query failed: %s", exc)
        return []


def build_status(settings: Settings) -> dict:
    status = read_status(settings.status_file)
    age = None
    if status and status.get("updated_at"):
        try:
            age = (datetime.now() - datetime.fromisoformat(str(status["updated_at"]))).total_seconds()
        except ValueError:
            age = None
    running = bool(status) and age is not None and age < STALE_AFTER_SECONDS \
        and status.get("feed") != "stopped"

    ks = KillSwitch(settings.kill_switch_file)
    out: dict = {
        "now": datetime.now().isoformat(timespec="seconds"),
        "bot_running": running,
        "status_age_seconds": round(age, 1) if age is not None else None,
        "status": status,
        "kill_switch": {"active": ks.active, "reason": ks.reason},
        "current_run": None,
        "trades": [],
        "runs": [],
    }
    conn = _connect_ro(settings.db_path)
    if conn is None:
        return out
    try:
        run_ids = list((status or {}).get("run_ids") or [])
        if not run_ids and (status or {}).get("run_id"):
            run_ids = [status["run_id"]]
        if not run_ids:
            row = _rows(conn, "SELECT run_id FROM runs WHERE mode IN ('paper','live','replay')"
                              " ORDER BY started_at DESC LIMIT 1")
            run_ids = [row[0]["run_id"]] if row else []
        if run_ids:
            marks = ",".join("?" * len(run_ids))
            summary = _rows(conn, f"SELECT * FROM run_summary WHERE run_id IN ({marks})", tuple(run_ids))
            if len(run_ids) == 1:
                out["current_run"] = summary[0] if summary else {"run_id": run_ids[0]}
            else:
                out["current_run"] = {
                    "run_id": f"{len(run_ids)} strategies",
                    "trades": sum(s["trades"] or 0 for s in summary),
                    "net_pnl": round(sum(s["net_pnl"] or 0 for s in summary), 2),
                }
            out["trades"] = _rows(
                conn,
                "SELECT r.strategy, t.symbol, t.direction, t.quantity, t.entry_time, t.entry_price,"
                " t.exit_time, t.exit_price, t.exit_reason, ROUND(t.net_pnl, 2) AS net_pnl, t.charges,"
                " ROUND(t.holding_seconds) AS holding_seconds"
                f" FROM trades t JOIN runs r ON r.run_id = t.run_id WHERE t.run_id IN ({marks})"
                " ORDER BY t.exit_time DESC LIMIT 40", tuple(run_ids))
        out["runs"] = _rows(
            conn,
            "SELECT run_id, mode, strategy, symbols, label, started_at, trades, net_pnl, charges,"
            " win_rate_pct, expectancy FROM run_summary ORDER BY started_at DESC LIMIT 10")
    finally:
        conn.close()
    out["scorecard"] = _cached_scorecard(settings)
    return out


_SCORECARD_CACHE: dict = {"at": 0.0, "rows": []}
SCORECARD_TTL = 30.0


def _cached_scorecard(settings: Settings) -> list[dict]:
    """Forward-test scorecard across all paper sessions, refreshed at most every 30 s."""
    import time as _time

    from ..backtest.forward import scorecard

    now = _time.monotonic()
    if now - _SCORECARD_CACHE["at"] < SCORECARD_TTL and _SCORECARD_CACHE.get("db") == str(settings.db_path):
        return _SCORECARD_CACHE["rows"]
    try:
        card = scorecard(settings.db_path, modes=("paper", "live"))
        if card.empty:
            rows = []
        else:
            flat = card.reset_index().astype(object)
            rows = flat.where(flat.notna(), None).to_dict(orient="records")   # NaN is not valid JSON
    except Exception as exc:  # noqa: BLE001 — the panel must keep working
        log.debug("scorecard failed: %s", exc)
        rows = []
    _SCORECARD_CACHE.update(at=now, rows=rows, db=str(settings.db_path))
    return rows


def make_handler(settings: Settings, token: str | None, allowed_hosts: set[str]):
    class PanelHandler(BaseHTTPRequestHandler):
        server_version = "MCPxPanel/1.0"

        def log_message(self, fmt, *args):  # route to logging, quietly
            log.debug("%s - %s", self.address_string(), fmt % args)

        # ---- helpers ---------------------------------------------------
        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "no-referrer")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, data) -> None:
            self._send(code, json.dumps(data, default=str).encode(), "application/json")

        def _host_ok(self) -> bool:
            host = self.headers.get("Host", "")
            hostname = urlsplit(f"//{host}").hostname or ""
            return hostname in allowed_hosts

        def _token_ok(self) -> bool:
            if not token:
                return True
            given = self.headers.get("X-Panel-Token", "")
            return hmac.compare_digest(given.encode(), token.encode())

        def _same_origin(self) -> bool:
            origin = self.headers.get("Origin")
            if origin is None:
                return True  # non-browser client (curl); token/loopback still apply
            return urlsplit(origin).netloc == self.headers.get("Host", "")

        # ---- routes ----------------------------------------------------
        def do_GET(self):
            if not self._host_ok():
                return self._json(HTTPStatus.FORBIDDEN, {"error": "bad host"})
            path = urlsplit(self.path).path
            if path in ("/", "/index.html"):
                body = (STATIC / "panel.html").read_bytes()
                return self._send(HTTPStatus.OK, body, "text/html; charset=utf-8")
            if path == "/api/status":
                if not self._token_ok():
                    return self._json(HTTPStatus.UNAUTHORIZED, {"error": "token required"})
                return self._json(HTTPStatus.OK, build_status(settings))
            return self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})

        def do_POST(self):
            if not self._host_ok():
                return self._json(HTTPStatus.FORBIDDEN, {"error": "bad host"})
            if not self._token_ok():
                return self._json(HTTPStatus.UNAUTHORIZED, {"error": "token required"})
            if not self._same_origin():
                return self._json(HTTPStatus.FORBIDDEN, {"error": "cross-origin request"})
            if not self.headers.get("Content-Type", "").startswith("application/json"):
                return self._json(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, {"error": "JSON required"})
            length = int(self.headers.get("Content-Length") or 0)
            if length > MAX_BODY:
                return self._json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "body too large"})
            try:
                body = json.loads(self.rfile.read(length) or b"{}")
            except ValueError:
                return self._json(HTTPStatus.BAD_REQUEST, {"error": "invalid JSON"})

            ks = KillSwitch(settings.kill_switch_file)
            path = urlsplit(self.path).path
            if path == "/api/kill":
                reason = str(body.get("reason") or "panel").strip()[:200] or "panel"
                ks.activate(f"panel: {reason}")
                log.warning("Kill switch activated from panel (%s)", self.client_address[0])
            elif path == "/api/resume":
                ks.deactivate()
                log.warning("Kill switch cleared from panel (%s)", self.client_address[0])
            else:
                return self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})
            return self._json(HTTPStatus.OK, {"kill_switch": {"active": ks.active, "reason": ks.reason}})

    return PanelHandler


def create_server(settings: Settings, host: str = "127.0.0.1", port: int = 8787,
                  token: str | None = None) -> ThreadingHTTPServer:
    if token is None:
        load_dotenv(ROOT / ".env", override=False)
        token = os.environ.get("PANEL_TOKEN", "").strip() or None
    if host not in LOOPBACK and not token:
        raise ValueError("Refusing to listen on a non-loopback host without PANEL_TOKEN set in .env")
    allowed = LOOPBACK | {host}
    server = ThreadingHTTPServer((host, port), make_handler(settings, token, allowed))
    server.daemon_threads = True
    return server
