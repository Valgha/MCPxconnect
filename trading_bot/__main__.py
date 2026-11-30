"""Command-line entry point: `python -m trading_bot <command>`."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

from .config import ConfigError, ROOT, Settings, live_trading_confirmed, load_credentials, load_settings
from .logging_setup import setup_logging
from .models import Instrument
from .risk.kill_switch import KillSwitch

HEADLINE = ["trades", "net_pnl", "gross_pnl", "total_charges", "charges_pct_of_gross",
            "win_rate_pct", "expectancy", "profit_factor", "max_drawdown",
            "avg_hold_minutes", "avg_breakeven_move_pct", "profitable_days_pct",
            "sharpe_daily_annualized"]


def _print_metrics(title: str, metrics: dict) -> None:
    print(f"\n== {title} ==")
    print(json.dumps(metrics, indent=2, default=str))


def _strategy_from(settings: Settings, name: str | None) -> tuple[str, dict]:
    name = name or settings.strategy.name
    params = settings.strategy.params if name == settings.strategy.name else {}
    return name, params


def _record_backtest(settings, mode, name, params, candles, instrument, label, use_db):
    from .backtest import run_backtest
    from .storage import SqliteJournal, new_run_id
    from .strategies import create_strategy

    journal = None
    if use_db:
        journal = SqliteJournal(settings.db_path, new_run_id(mode), autocommit_every=500)
        journal.start_run(mode, name, params, [instrument.symbol],
                          candles.index[0].to_pydatetime(), candles.index[-1].to_pydatetime(), label)
    result = run_backtest(candles, create_strategy(name, params), settings, instrument, journal)
    if journal is not None:
        journal.write_equity_series(list(zip(result.equity.index.to_pydatetime(), result.equity.values)))
        journal.end_run(result.metrics)
        journal.close()
        print(f"Saved to database as run {journal.run_id}")
    return result


# ---- commands --------------------------------------------------------------
def _cmd_backtest(args: argparse.Namespace) -> int:
    from .backtest import run_stress, split_by_days
    from .data.historical import generate_synthetic_candles, load_csv

    settings = load_settings(args.config)
    name, params = _strategy_from(settings, args.strategy)

    if args.csv:
        candles = load_csv(args.csv)
        symbol = args.symbol or "CSV"
    else:
        candles = generate_synthetic_candles(days=args.synthetic_days, seed=args.seed,
                                             interval_minutes=args.synthetic_minutes)
        symbol = "SYNTH"
    instrument = Instrument(symbol=symbol, token="0", exchange=settings.exchange, segment=args.segment)
    print(f"Strategy: {name} {params}")
    print(f"Data: {symbol}, {len(candles)} candles, {candles.index[0]} -> {candles.index[-1]}")

    use_db = not args.no_db
    if args.oos:
        is_df, oos_df = split_by_days(candles, args.oos)
        r_is = _record_backtest(settings, "backtest", name, params, is_df, instrument,
                                f"{args.label or ''} in-sample".strip(), use_db)
        r_oos = _record_backtest(settings, "backtest_oos", name, params, oos_df, instrument,
                                 f"{args.label or ''} out-of-sample".strip(), use_db)
        table = pd.DataFrame({"in_sample": {k: r_is.metrics[k] for k in HEADLINE},
                              "out_of_sample": {k: r_oos.metrics[k] for k in HEADLINE}})
        print(f"\nIn-sample: {is_df.index[0].date()} -> {is_df.index[-1].date()}   "
              f"Out-of-sample: {oos_df.index[0].date()} -> {oos_df.index[-1].date()}")
        print(table.to_string())
        result = r_oos
    else:
        result = _record_backtest(settings, "backtest", name, params, candles, instrument,
                                  args.label, use_db)
        _print_metrics("Backtest", result.metrics)
        monthly = result.monthly_pnl()
        if len(monthly) > 1:
            print("\nMonthly net P&L:\n" + monthly.round(2).to_string())

    if args.stress:
        print("\n== Stress tests (full data) ==")
        print(run_stress(candles, name, params, settings, instrument).to_string())

    out = result.save(args.out or ROOT / "output" / f"backtest_{datetime.now():%Y%m%d_%H%M%S}")
    print(f"\nCSV files saved to {out}")
    return 0


def _cmd_replay(args: argparse.Namespace) -> int:
    from .broker.mock import MockBroker
    from .execution.live_runner import LiveRunner
    from .feed.replay import ReplayTickSource, generate_synthetic_ticks
    from .storage import SqliteJournal, new_run_id

    settings = load_settings(args.config)
    name, params = _strategy_from(settings, args.strategy)
    if args.ticks:
        paths = args.ticks
    else:
        synth_dir = ROOT / "data" / "ticks_synthetic"
        paths = [generate_synthetic_ticks(synth_dir, day=d.strftime("%Y-%m-%d"), seed=i + 1)
                 for i, d in enumerate(pd.bdate_range("2026-01-05", periods=args.synthetic_days))]
        print(f"Generated {len(paths)} synthetic tick day(s) in {synth_dir}")

    source = ReplayTickSource(paths)
    tokens = source.tokens()
    instruments = [Instrument(s, tokens[s], settings.exchange, segment=args.segment)
                   for s in source.symbols]

    from .monitor import StatusWriter

    # Paced replays behave like a live session: shared kill switch, status file, prompt DB writes.
    paced = bool(args.speed)
    journal = None
    run_id = new_run_id("replay")
    if not args.no_db:
        journal = SqliteJournal(settings.db_path, run_id, autocommit_every=1 if paced else 500)
        journal.start_run("replay", name, params, source.symbols, label=args.label)
    runner = LiveRunner(settings, name, params, instruments, MockBroker(settings.costs),
                        KillSwitch(settings.kill_switch_file if paced else None), journal=journal,
                        status_writer=StatusWriter(settings.status_file) if paced else None,
                        mode="replay", run_id=run_id)
    print(f"Replaying ticks for {', '.join(source.symbols)} with {name} {params}"
          + (f" at {args.speed:g}x real time" if paced else ""))
    metrics = runner.run_replay(source, speed=args.speed)
    if journal is not None:
        journal.end_run(metrics)
        journal.close()
        print(f"Saved to database as run {journal.run_id}")
    _print_metrics("Replay", metrics)
    return 0


def _override_view(settings: Settings):
    from .supervisor.overrides import OverrideStore, OverrideView

    sup = settings.supervisor
    return OverrideView(OverrideStore(settings.db_path, sup.agent_max_override_hours),
                        sup.override_refresh_seconds)


def _parse_symbol(spec: str, default_exchange: str) -> tuple[str, str]:
    if ":" in spec:
        exch, sym = spec.split(":", 1)
        return exch.upper(), sym.upper()
    return default_exchange, spec.upper()


def _cmd_paper(args: argparse.Namespace) -> int:
    from .broker.angelone import AngelOneBroker
    from .broker.mock import MockBroker
    from .data.instruments import find_instrument
    from .execution.live_runner import SECONDS_TO_INTERVAL, LiveRunner
    from .feed.angel_ws import AngelTickFeed
    from .feed.recorder import TickRecorder
    from .storage import SqliteJournal, new_run_id

    settings = load_settings(args.config)
    name, params = _strategy_from(settings, args.strategy)
    specs = args.symbols or list(settings.feed.symbols)
    if not specs:
        raise ConfigError("No symbols: set feed.symbols in settings.yaml or pass --symbols")
    instruments = [find_instrument(sym, exch) for exch, sym in
                   (_parse_symbol(s, settings.exchange) for s in specs)]

    angel = AngelOneBroker(load_credentials(), live_enabled=False)  # data only
    angel.connect()
    from .monitor import StatusWriter

    journal = SqliteJournal(settings.db_path, new_run_id("paper"))
    journal.start_run("paper", name, params, [i.symbol for i in instruments], label=args.label)
    recorder = TickRecorder(settings.tick_dir) if settings.feed.record_ticks else None
    runner = LiveRunner(settings, name, params, instruments, MockBroker(settings.costs),
                        KillSwitch(settings.kill_switch_file), journal=journal, recorder=recorder,
                        status_writer=StatusWriter(settings.status_file), mode="paper",
                        run_id=journal.run_id, overrides=_override_view(settings))

    interval = SECONDS_TO_INTERVAL.get(settings.feed.candle_seconds)
    if interval:
        now = datetime.now()
        for inst in instruments:
            hist = angel.get_candles(inst, interval,
                                     now - timedelta(days=settings.feed.warmup_days + 4), now)
            if not hist.empty:
                runner.preload_history(inst.symbol, hist[hist.index < now.replace(second=0, microsecond=0)])
    else:
        print(f"No historical interval for {settings.feed.candle_seconds}s candles; "
              "indicators warm up from live ticks")

    sq = settings.session.square_off_at
    stop_at = (datetime.strptime(args.stop_at, "%H:%M").time() if args.stop_at
               else (datetime.combine(datetime.today(), sq) + timedelta(minutes=5)).time())
    try:
        metrics = runner.run_live(AngelTickFeed(angel, instruments), stop_at)
    finally:
        angel.close()
    journal.end_run(metrics)
    journal.close()
    _print_metrics(f"Paper session {journal.run_id}", metrics)
    return 0


def _cmd_panel(args: argparse.Namespace) -> int:
    from .monitor.panel import create_server

    settings = load_settings(args.config)
    server = create_server(settings, host=args.host, port=args.port)
    print(f"Control panel on http://{args.host}:{args.port}/  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


def _cmd_runs(args: argparse.Namespace) -> int:
    import sqlite3

    settings = load_settings(args.config)
    if not settings.db_path.exists():
        print("No database yet - run a backtest first.")
        return 0
    with sqlite3.connect(settings.db_path) as conn:
        df = pd.read_sql_query(
            "SELECT run_id, mode, strategy, symbols, label, trades, net_pnl, charges,"
            " win_rate_pct, expectancy, avg_hold_seconds FROM run_summary"
            " ORDER BY started_at DESC LIMIT ?", conn, params=(args.limit,))
    print(df.to_string(index=False) if not df.empty else "No runs recorded.")
    return 0


def _cmd_fetch_candles(args: argparse.Namespace) -> int:
    from .broker.angelone import AngelOneBroker
    from .data.historical import save_csv
    from .data.instruments import find_instrument

    settings = load_settings(args.config)
    exch, sym = _parse_symbol(args.symbol, args.exchange or settings.exchange)
    instrument = find_instrument(sym, exch)
    interval = args.interval or settings.timeframe
    broker = AngelOneBroker(load_credentials(), live_enabled=False)
    broker.connect()
    try:
        df = broker.get_candles(
            instrument, interval,
            datetime.strptime(args.start, "%Y-%m-%d").replace(hour=9, minute=15),
            datetime.strptime(args.end, "%Y-%m-%d").replace(hour=15, minute=30),
        )
    finally:
        broker.close()
    out = args.out or ROOT / "data" / f"{instrument.symbol}_{interval}.csv"
    save_csv(df, out)
    print(f"Saved {len(df)} candles for {instrument.symbol} (token {instrument.token}, "
          f"segment {instrument.segment}) to {out}")
    return 0


def _cmd_check_login(args: argparse.Namespace) -> int:
    from .broker.angelone import AngelOneBroker

    broker = AngelOneBroker(load_credentials(), live_enabled=False)
    broker.connect()
    try:
        profile = broker.profile()
        funds = broker.funds()
    finally:
        broker.close()
    print("Login OK.")
    print(f"  Name: {profile.get('name', '?')}")
    print(f"  Exchanges: {profile.get('exchanges', '?')}")
    print(f"  Available cash: {funds.get('availablecash', '?')}")
    return 0


def _cmd_status(args: argparse.Namespace) -> int:
    settings = load_settings(args.config)
    ks = KillSwitch(settings.kill_switch_file)
    print(f"Mode: {settings.mode}")
    print(f"Live orders enabled: {settings.mode == 'live' and live_trading_confirmed()}")
    print(f"Kill switch: {'ACTIVE - ' + str(ks.reason) if ks.active else 'off'}")
    print(f"Strategy: {settings.strategy.name} {settings.strategy.params}")
    print(f"Feed symbols: {list(settings.feed.symbols) or '(none)'}; "
          f"candles: {settings.feed.candle_seconds}s")
    print(f"Database: {settings.db_path}")
    return 0


def _cmd_kill(args: argparse.Namespace) -> int:
    settings = load_settings(args.config)
    KillSwitch(settings.kill_switch_file).activate(args.reason)
    print("Kill switch ACTIVATED - no new entries will be taken.")
    return 0


def _cmd_resume(args: argparse.Namespace) -> int:
    settings = load_settings(args.config)
    KillSwitch(settings.kill_switch_file).deactivate()
    print("Kill switch cleared.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="trading_bot", description=__doc__)
    parser.add_argument("--config", help="path to settings.yaml (default: config/settings.yaml)")
    parser.add_argument("--log-level", default="INFO")
    sub = parser.add_subparsers(dest="command", required=True)
    segments = ["EQ", "FUT", "OPT"]

    bt = sub.add_parser("backtest", help="backtest a strategy on CSV or synthetic candles")
    bt.add_argument("--strategy", help="strategy name (default: from config)")
    bt.add_argument("--csv", help="OHLCV CSV with a timestamp column")
    bt.add_argument("--symbol", help="label for CSV data")
    bt.add_argument("--segment", choices=segments, default="EQ", help="cost model to use")
    bt.add_argument("--synthetic-days", type=int, default=30)
    bt.add_argument("--synthetic-minutes", type=int, default=1, help="synthetic candle size")
    bt.add_argument("--seed", type=int, default=42)
    bt.add_argument("--oos", type=float, help="out-of-sample fraction of days, e.g. 0.3")
    bt.add_argument("--stress", action="store_true", help="also run cost/slippage/param stress tests")
    bt.add_argument("--label", help="note stored with the run")
    bt.add_argument("--no-db", action="store_true", help="don't record to the database")
    bt.add_argument("--out", help="output folder for CSV files")
    bt.set_defaults(func=_cmd_backtest)

    rp = sub.add_parser("replay", help="paper-trade recorded (or synthetic) ticks")
    rp.add_argument("--ticks", nargs="+", help="tick CSV files or folders (default: synthetic)")
    rp.add_argument("--synthetic-days", type=int, default=3)
    rp.add_argument("--speed", type=float,
                    help="replay at N x real time (e.g. 60) and publish live status for the panel")
    rp.add_argument("--strategy")
    rp.add_argument("--segment", choices=segments, default="EQ")
    rp.add_argument("--label")
    rp.add_argument("--no-db", action="store_true")
    rp.set_defaults(func=_cmd_replay)

    pp = sub.add_parser("paper", help="paper-trade live Angel One ticks (no real orders)")
    pp.add_argument("--symbols", nargs="+", help="e.g. SBIN-EQ or NFO:<symbol> (default: feed.symbols)")
    pp.add_argument("--strategy")
    pp.add_argument("--stop-at", help="HH:MM to stop (default: square-off + 5 min)")
    pp.add_argument("--label")
    pp.set_defaults(func=_cmd_paper)

    pn = sub.add_parser("panel", help="local control panel (live status, trades, kill switch)")
    pn.add_argument("--host", default="127.0.0.1")
    pn.add_argument("--port", type=int, default=8787)
    pn.set_defaults(func=_cmd_panel)

    rn = sub.add_parser("runs", help="list recorded runs from the database")
    rn.add_argument("--limit", type=int, default=20)
    rn.set_defaults(func=_cmd_runs)

    fc = sub.add_parser("fetch-candles", help="download historical candles from Angel One")
    fc.add_argument("--symbol", required=True, help="e.g. SBIN-EQ or NFO:<symbol>")
    fc.add_argument("--exchange")
    fc.add_argument("--interval", help="e.g. ONE_MINUTE (default: config timeframe)")
    fc.add_argument("--start", required=True, help="YYYY-MM-DD")
    fc.add_argument("--end", required=True, help="YYYY-MM-DD")
    fc.add_argument("--out")
    fc.set_defaults(func=_cmd_fetch_candles)

    sub.add_parser("check-login", help="log in to Angel One and show profile/funds (read-only)") \
        .set_defaults(func=_cmd_check_login)
    sub.add_parser("status", help="show mode, kill switch and strategy").set_defaults(func=_cmd_status)
    kill = sub.add_parser("kill", help="activate the kill switch")
    kill.add_argument("--reason", default="manual")
    kill.set_defaults(func=_cmd_kill)
    sub.add_parser("resume", help="clear the kill switch").set_defaults(func=_cmd_resume)
    _add_supervisor_parser(sub)
    return parser


# ---- supervisor (AI agent layer) -------------------------------------------
def _actor(requested: str) -> str:
    """An agent process (MCPX_ACTOR=agent) can never act as the user."""
    import os

    forced = os.environ.get("MCPX_ACTOR", "").strip().lower()
    if forced in ("agent", "rule") and requested == "user":
        raise ConfigError(f"MCPX_ACTOR={forced}: cannot act as user")
    return forced or requested


def _cmd_sup_news(args):
    from .supervisor import news

    settings = load_settings(args.config)
    for name, st in news.collect(settings.db_path, settings.supervisor.news_feeds).items():
        print(f"{name:28s} {st}")
    return 0


def _cmd_sup_events(args):
    from .supervisor import events

    settings = load_settings(args.config)
    n = events.sync(settings.db_path, settings.supervisor.events_file, settings.supervisor.expiry_weekday)
    print(f"Synced {n} events. Next {args.days} days:")
    for e in events.upcoming(settings.db_path, args.days):
        print(f"  {e['date']} {e['kind']:10s} {e['symbol'] or '':10s} {e['title']}  [{e['source']}]")
    return 0


def _cmd_sup_brief(args):
    from .supervisor import events, news
    from .supervisor.brief import build_brief, render_markdown

    settings = load_settings(args.config)
    if not args.no_fetch:
        st = news.collect(settings.db_path, settings.supervisor.news_feeds)
        failed = [k for k, v in st.items() if not v.startswith("ok")]
        if failed:
            print(f"(news feeds failed: {', '.join(failed)})", file=sys.stderr)
        events.sync(settings.db_path, settings.supervisor.events_file, settings.supervisor.expiry_weekday)
    b = build_brief(settings, args.kind)
    text = json.dumps(b, indent=1, default=str) if args.json else render_markdown(b)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        print(f"Brief written to {out} (sha {b['sha']})")
    else:
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        print(text)
    return 0


def _cmd_sup_override(args):
    from .supervisor.overrides import OverrideError, OverridePermissionError, OverrideStore

    settings = load_settings(args.config)
    store = OverrideStore(settings.db_path, settings.supervisor.agent_max_override_hours)
    try:
        if args.op == "list":
            rows = store.history(args.limit) if args.all else store.active()
            for o in rows:
                print(("" if o.status == "active" else f"[{o.status}] ") + o.describe())
            if not rows:
                print("No active overrides.")
        elif args.op == "add":
            expires = None
            if args.until:
                expires = datetime.strptime(args.until, "%Y-%m-%d %H:%M")
            elif args.hours:
                expires = datetime.now() + timedelta(hours=args.hours)
            o = store.add(_actor(args.actor), args.scope, args.target or "*", args.action,
                          args.reason, expires, args.value)
            print(f"Added {o.describe()}")
        else:
            o = store.revoke(args.id, _actor(args.actor), args.reason)
            print(f"Revoked #{o.id}")
    except (OverrideError, OverridePermissionError) as exc:
        print(f"Refused: {exc}", file=sys.stderr)
        return 3
    return 0


def _cmd_sup_decision(args):
    from .supervisor.brief import log_decision, recent_decisions

    settings = load_settings(args.config)
    if args.list:
        for d in recent_decisions(settings.db_path, args.limit):
            first = d["summary"].strip().splitlines()[0] if d["summary"].strip() else ""
            print(f"#{d['id']} {d['created_at']} {d['kind']:12s} {d['actor']:6s} {first[:100]}")
        return 0
    summary = Path(args.summary_file).read_text(encoding="utf-8") if args.summary_file else (args.summary or "")
    did = log_decision(settings.db_path, args.kind, _actor(args.actor), summary,
                       json.loads(args.actions) if args.actions else [],
                       json.loads(args.proposals) if args.proposals else [], args.brief_sha)
    print(f"Decision #{did} recorded")
    return 0


def _cmd_sup_apply_rules(args):
    from .supervisor.brief import build_brief
    from .supervisor.overrides import OverrideError, OverrideStore

    settings = load_settings(args.config)
    b = build_brief(settings, "rules")
    store = OverrideStore(settings.db_path, settings.supervisor.agent_max_override_hours)
    active = {(o.scope, o.target, o.action) for o in store.active()}
    applied = 0
    for s in b["suggestions"]:
        if (s["scope"], s["target"], s["action"]) in active:
            continue
        if s["severity"] not in args.severity:
            continue
        try:
            o = store.add("rule", s["scope"], s["target"], s["action"], s["reason"],
                          datetime.fromisoformat(s["expires_at"]), s["value"])
            print(f"Applied {o.describe()}")
            applied += 1
        except OverrideError as exc:
            print(f"Skipped ({exc}): {s['reason']}")
    print(f"{applied} rule override(s) applied")
    return 0


def _add_supervisor_parser(sub) -> None:
    sp = sub.add_parser("supervisor", help="AI supervisor: news, events, briefs, overrides, decisions")
    ss = sp.add_subparsers(dest="sup_cmd", required=True)
    ss.add_parser("news", help="fetch market news RSS feeds").set_defaults(func=_cmd_sup_news)
    e = ss.add_parser("events", help="sync event calendar and show upcoming")
    e.add_argument("--days", type=int, default=7)
    e.set_defaults(func=_cmd_sup_events)
    b = ss.add_parser("brief", help="build the supervisor briefing")
    b.add_argument("--kind", default="adhoc", choices=["pre_market", "intraday", "post_market", "adhoc"])
    b.add_argument("--json", action="store_true")
    b.add_argument("--no-fetch", action="store_true", help="don't refresh news/events first")
    b.add_argument("--out")
    b.set_defaults(func=_cmd_sup_brief)
    o = ss.add_parser("override", help="list/add/revoke risk overrides")
    o.add_argument("op", choices=["list", "add", "revoke"])
    o.add_argument("id", nargs="?", type=int)
    o.add_argument("--actor", default="user", choices=["user", "agent", "rule"])
    o.add_argument("--scope", default="global", choices=["global", "strategy", "symbol"])
    o.add_argument("--target")
    o.add_argument("--action", choices=["pause_entries", "size_cap", "flatten"])
    o.add_argument("--value", type=float)
    o.add_argument("--hours", type=float)
    o.add_argument("--until", help="YYYY-MM-DD HH:MM")
    o.add_argument("--reason", default="")
    o.add_argument("--all", action="store_true", help="list history, not just active")
    o.add_argument("--limit", type=int, default=50)
    o.set_defaults(func=_cmd_sup_override)
    d = ss.add_parser("decision", help="record or list agent decisions")
    d.add_argument("--list", action="store_true")
    d.add_argument("--limit", type=int, default=10)
    d.add_argument("--kind", default="adhoc")
    d.add_argument("--actor", default="agent", choices=["user", "agent", "rule"])
    d.add_argument("--summary")
    d.add_argument("--summary-file")
    d.add_argument("--actions", help="JSON list")
    d.add_argument("--proposals", help="JSON list of risk-increasing ideas for the user")
    d.add_argument("--brief-sha")
    d.set_defaults(func=_cmd_sup_decision)
    r = ss.add_parser("apply-rules", help="apply rule suggestions automatically (actor=rule)")
    r.add_argument("--severity", nargs="+", default=["high"], choices=["low", "medium", "high"])
    r.set_defaults(func=_cmd_sup_apply_rules)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.log_level)
    try:
        return args.func(args)
    except (ConfigError, ValueError, KeyError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
