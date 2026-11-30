"""Briefing pack for the AI supervisor: everything it needs in one document.

Sections: bot status, performance (today + recent days, slippage), active overrides,
upcoming events, news on traded names + macro, latest research, rule suggestions,
and the agent's permitted actions.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import date, datetime, timedelta
from pathlib import Path

from ..config import Settings
from ..risk.kill_switch import KillSwitch
from . import events as ev_mod
from . import news as news_mod
from .overrides import OverrideStore
from .rules import suggest, underlying


def _q(db: Path, sql: str, params=()) -> list[dict]:
    if not db.exists():
        return []
    try:
        with sqlite3.connect(db) as conn:
            conn.row_factory = sqlite3.Row
            return [dict(r) for r in conn.execute(sql, params).fetchall()]
    except sqlite3.OperationalError:
        return []      # table not created yet


def _bot_status(settings: Settings, now: datetime) -> dict:
    p = settings.status_file
    if not p.exists():
        return {"running": False, "note": "no status file - bot not started"}
    try:
        st = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {"running": False, "note": f"status unreadable: {exc}"}
    updated = st.get("updated_at")
    age = (now - datetime.fromisoformat(updated)).total_seconds() if updated else None
    st["age_seconds"] = round(age, 1) if age is not None else None
    st["running"] = st.get("feed") not in ("stopped", None) and (age is None or age < 3600)
    return st


def _performance(settings: Settings, now: datetime) -> dict:
    db = settings.db_path
    today = now.date().isoformat()
    live_modes = ("paper", "live")
    marks = ",".join("?" * len(live_modes))
    by_symbol = _q(db, f"""
        SELECT t.symbol, COUNT(*) AS trades, ROUND(SUM(t.net_pnl),2) AS net_pnl,
               ROUND(SUM(t.charges),2) AS charges,
               SUM(CASE WHEN t.net_pnl > 0 THEN 1 ELSE 0 END) AS wins
        FROM trades t JOIN runs r ON r.run_id = t.run_id
        WHERE r.mode IN ({marks}) AND date(t.exit_time) = ?
        GROUP BY t.symbol ORDER BY net_pnl""", (*live_modes, today))
    days = _q(db, f"""
        SELECT date(t.exit_time) AS day, r.mode, COUNT(*) AS trades, ROUND(SUM(t.net_pnl),2) AS net_pnl
        FROM trades t JOIN runs r ON r.run_id = t.run_id
        WHERE r.mode IN ({marks}) AND date(t.exit_time) >= ?
        GROUP BY day, r.mode ORDER BY day DESC""",
        (*live_modes, (now.date() - timedelta(days=10)).isoformat()))
    slip = _q(db, f"""
        SELECT COUNT(*) AS orders,
               AVG(ABS(o.avg_price - o.ref_price) / o.ref_price * 100) AS avg_pct,
               SUM(o.slippage) AS total_slippage
        FROM orders o JOIN runs r ON r.run_id = o.run_id
        WHERE r.mode IN ({marks}) AND date(o.ts) = ? AND o.ref_price > 0 AND o.avg_price > 0""",
        (*live_modes, today))
    expectancy = _q(db, """
        SELECT r.mode, r.strategy, COUNT(t.id) AS trades, ROUND(AVG(t.net_pnl),2) AS expectancy,
               ROUND(AVG(t.holding_seconds)/60.0,1) AS avg_hold_min
        FROM runs r JOIN trades t ON t.run_id = r.run_id
        GROUP BY r.mode, r.strategy ORDER BY r.strategy, r.mode""")
    s = slip[0] if slip else {}
    return {
        "today_by_symbol": by_symbol,
        "realized_pnl_today": round(sum(r["net_pnl"] or 0 for r in by_symbol), 2),
        "max_daily_loss": settings.risk.max_daily_loss,
        "recent_days": days,
        "slippage_today": {"orders": s.get("orders") or 0,
                           "avg_pct": round(s.get("avg_pct") or 0, 4),
                           "total": round(s.get("total_slippage") or 0, 2)},
        "expected_slippage_pct": settings.costs.slippage_pct,
        "expectancy_by_mode": expectancy,
    }


def _research(settings: Settings) -> dict:
    from ..research.daily_data import DATA_DIR

    dbs = [settings.db_path, DATA_DIR / "bot.db"]
    for db in dbs:
        rows = _q(db, """SELECT run, id, category, full_cagr_pct, full_max_drawdown_pct, oos_sharpe,
                                oos_cagr_pct, full_dsr, robust FROM research_daily_results
                         WHERE run = (SELECT MAX(run) FROM research_daily_results)
                         ORDER BY robust DESC, oos_sharpe DESC LIMIT 8""")
        if rows:
            return {"run": rows[0]["run"], "top": rows}
    return {}


AGENT_RULES = """\
You may ONLY reduce risk. Allowed actions (each needs a reason and an expiry <= {max_h:g}h):
  python -m trading_bot supervisor override add --actor agent --scope global|strategy|symbol \\
      --target <name> --action pause_entries|size_cap|flatten [--value 0.1-1.0] --hours <h> --reason "<why>"
  python -m trading_bot supervisor override revoke <id> --actor agent --reason "<why>"   (agent/rule overrides only)
Record every review (even "no action"):
  python -m trading_bot supervisor decision --kind <kind> --summary-file <md> [--actions <json>] [--proposals <json>] --brief-sha <sha>
Never: edit config/settings.yaml or .env, enable live trading, clear the kill switch, lift a user override,
raise any limit. Put such ideas in --proposals for the user to decide."""


def build_brief(settings: Settings, kind: str, now: datetime | None = None,
                news_hours: float = 24) -> dict:
    now = now or datetime.now()
    sup = settings.supervisor
    watchlist = list(settings.feed.symbols)
    names = sorted({underlying(s) for s in watchlist})
    store = OverrideStore(settings.db_path, sup.agent_max_override_hours)
    ks = KillSwitch(settings.kill_switch_file)
    all_news = news_mod.recent(settings.db_path, news_hours)
    watch_news = [n for n in all_news if set(filter(None, (n["symbols"] or "").split(","))) & set(names)]
    market_news = [n for n in all_news if n not in watch_news and
                   (set((n["tags"] or "").split(",")) & {"macro"} or
                    set(filter(None, (n["symbols"] or "").split(","))) & {"NIFTY", "BANKNIFTY", "SENSEX"})]
    brief = {
        "kind": kind,
        "generated_at": now.isoformat(sep=" ", timespec="seconds"),
        "mode": settings.mode,
        "watchlist": watchlist,
        "kill_switch": {"active": ks.active, "reason": ks.reason},
        "bot_status": _bot_status(settings, now),
        "performance": _performance(settings, now),
        "overrides": [o.describe() for o in store.active(now)],
        "events": ev_mod.upcoming(settings.db_path, days=3, start=now.date()),
        "news": [{k: n[k] for k in ("published_at", "source", "title", "symbols", "tags", "link")}
                 for n in (watch_news + market_news)[:40]],
        "news_counts": {"total_24h": len(all_news), "watchlist": len(watch_news), "market": len(market_news)},
        "research": _research(settings),
    }
    brief["suggestions"] = [s.as_dict() for s in suggest(brief, now)]
    brief["sha"] = hashlib.sha256(json.dumps(brief, sort_keys=True, default=str).encode()).hexdigest()[:16]
    brief["agent_rules"] = AGENT_RULES.format(max_h=sup.agent_max_override_hours)
    return brief


def render_markdown(b: dict) -> str:
    L = [f"# Supervisor brief — {b['kind']} — {b['generated_at']}  (sha {b['sha']})", ""]
    L.append(f"Mode: **{b['mode']}** | Watchlist: {', '.join(b['watchlist']) or '(none)'} | "
             f"Kill switch: {'**ACTIVE** ' + str(b['kill_switch']['reason']) if b['kill_switch']['active'] else 'off'}")
    st = b["bot_status"]
    L += ["", "## Bot status"]
    if st.get("running"):
        L.append(f"Running ({st.get('mode')}), feed {st.get('feed')}, status age {st.get('age_seconds')}s, "
                 f"equity {st.get('equity')}, open P&L {st.get('open_pnl')}")
        for s in st.get("symbols", []):
            pos = s.get("position")
            L.append(f"- {s['symbol']}: last {s.get('last_price')}, realized {s.get('realized_pnl')}, "
                     f"trades {s.get('trades')}" + (f", OPEN {pos['direction']} {pos['quantity']} @ "
                                                     f"{pos['entry_price']} (uPnL {pos['unrealized_pnl']})" if pos else ""))
    else:
        L.append(f"Not running — {st.get('note', '')}")
    p = b["performance"]
    L += ["", "## Performance (paper/live)",
          f"Realized today: {p['realized_pnl_today']} (daily loss limit {p['max_daily_loss']}); "
          f"slippage today: {p['slippage_today']['orders']} orders, avg {p['slippage_today']['avg_pct']}% "
          f"(assumed {p['expected_slippage_pct']}%)"]
    for r in p["today_by_symbol"]:
        L.append(f"- {r['symbol']}: {r['trades']} trades, net {r['net_pnl']}, wins {r['wins']}")
    if p["recent_days"]:
        L.append("Recent days: " + "; ".join(f"{d['day']} {d['mode']} {d['net_pnl']} ({d['trades']})"
                                             for d in p["recent_days"]))
    if p["expectancy_by_mode"]:
        L.append("Expectancy per trade by mode: " + "; ".join(
            f"{e['strategy']}/{e['mode']} {e['expectancy']} over {e['trades']}" for e in p["expectancy_by_mode"]))
    L += ["", "## Active overrides"] + ([f"- {o}" for o in b["overrides"]] or ["(none)"])
    L += ["", "## Upcoming events (3 days)"] + (
        [f"- {e['date']} {e['kind']}{' ' + e['symbol'] if e['symbol'] else ''}: {e['title']}" for e in b["events"]]
        or ["(none)"])
    nc = b["news_counts"]
    L += ["", f"## News (24h: {nc['total_24h']} items, {nc['watchlist']} on watchlist, {nc['market']} market/macro)"]
    L += [f"- [{n['source']}] {n['published_at'] or ''} {n['title']}"
          f"{'  {' + n['symbols'] + '}' if n['symbols'] else ''}{'  #' + n['tags'] if n['tags'] else ''}"
          for n in b["news"][:25]] or ["(none)"]
    r = b["research"]
    if r:
        L += ["", f"## Latest research ({r['run']})"]
        L += [f"- {t['id']}: CAGR {t['full_cagr_pct']}%, maxDD {t['full_max_drawdown_pct']}%, "
              f"OOS Sharpe {t['oos_sharpe']}, DSR {t['full_dsr']}, robust {bool(t['robust'])}" for t in r["top"]]
    L += ["", "## Rule suggestions (risk-reducing)"]
    L += [f"- [{s['severity']}] {s['scope']}:{s['target']} {s['action']}"
          f"{' x' + str(s['value']) if s['value'] else ''} until {s['expires_at']} — {s['reason']}"
          for s in b["suggestions"]] or ["(none)"]
    L += ["", "## What you may do", "```", b["agent_rules"], "```"]
    return "\n".join(L)


def log_decision(db_path: Path, kind: str, actor: str, summary: str, actions: list | None = None,
                 proposals: list | None = None, brief_sha: str | None = None) -> int:
    from .db import connect

    if not summary.strip():
        raise ValueError("summary is required")
    with connect(db_path) as conn:
        cur = conn.execute(
            "INSERT INTO agent_decisions (created_at, kind, actor, summary, actions, proposals, brief_sha)"
            " VALUES (?,?,?,?,?,?,?)",
            (datetime.now().isoformat(sep=" ", timespec="seconds"), kind, actor, summary,
             json.dumps(actions or []), json.dumps(proposals or []), brief_sha))
        return int(cur.lastrowid)


def recent_decisions(db_path: Path, limit: int = 10) -> list[dict]:
    from .db import connect

    with connect(db_path) as conn:
        return [dict(r) for r in conn.execute(
            "SELECT * FROM agent_decisions ORDER BY id DESC LIMIT ?", (limit,)).fetchall()]
