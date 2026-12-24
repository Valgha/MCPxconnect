"""Command-line entry point: `python -m trading_bot <command>`."""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from datetime import datetime, timedelta
from datetime import time as dtime
from pathlib import Path

import pandas as pd

from .broker.base import BrokerError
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
    instruments = [Instrument(s, tokens[s], settings.exchange, lot_size=args.lot_size, segment=args.segment)
                   for s in source.symbols]

    from .monitor import StatusWriter

    # Paced replays behave like a live session: shared kill switch, status file, prompt DB writes.
    paced = bool(args.speed)
    if args.strategy_set:
        return _run_forward(settings, args, "replay", instruments, paced,
                            lambda runner: runner.run_replay(source, speed=args.speed))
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


def _resolve_instrument(spec: str, default_exchange: str):
    """'SBIN-EQ', 'NFO:<trading symbol>', or 'FUT:NIFTY' (nearest-expiry future)."""
    from .data.instruments import find_instrument, nearest_future

    exch, sym = _parse_symbol(spec, default_exchange)
    if exch == "FUT":
        return nearest_future(sym)
    return find_instrument(sym, exch)


def _run_forward(settings, args, mode: str, instruments, live_status: bool, drive,
                 runner_kwargs: dict | None = None, prepare=None) -> int:
    """Run every strategy in a strategy set side by side; one database run per strategy."""
    from .execution.live_runner import LiveRunner
    from .execution.strategy_set import load_strategy_set
    from .monitor import StatusWriter
    from .storage import SqliteJournal, new_run_id

    specs = load_strategy_set(args.strategy_set)
    group = args.label or f"forward-{datetime.now():%Y-%m-%d}"
    symbols = [i.symbol for i in instruments]
    journals: dict[str, SqliteJournal] = {}
    earlier: dict[str, list[tuple[float, int]]] = {}
    left_open: dict[str, list] = {}                     # trades a crashed session never closed

    def journal_factory(spec):
        if getattr(args, "no_db", False):
            from .storage import NullJournal
            return NullJournal(), None
        first = next(iter(journals.values()), None)
        j = SqliteJournal(settings.db_path, f"{new_run_id(mode)}-{spec.id}",
                          autocommit_every=1 if live_status else 500, share_with=first)
        if mode == "paper":
            earlier[spec.id] = j.trades_today(group, spec.id, datetime.now())
            left_open[spec.id] = j.open_trades(group, spec.id)
        j.start_run(mode, spec.id, {"strategy": spec.name, **spec.params}, symbols, label=group)
        journals[spec.id] = j
        return j, j.run_id

    runner = LiveRunner(settings, None, None, instruments, None,
                        KillSwitch(settings.kill_switch_file if live_status else None),
                        status_writer=StatusWriter(settings.status_file) if live_status else None,
                        mode=mode, strategies=specs, journal_factory=journal_factory,
                        **(runner_kwargs or {}))
    runner.resume_open = bool(left_open)

    def restore_limits():
        for sid, trades in earlier.items():
            runner.restore_day(sid, trades, datetime.now())

    print(f"Forward test '{group}': {len(specs)} strategies on {', '.join(symbols)}")
    for s in specs:
        print(f"  - {s.id}: {runner.books[s.id].label}")
    if prepare is not None:
        prepare(runner, left_open, restore_limits)
    else:
        restore_limits()
    metrics = drive(runner)
    for sid, j in reversed(list(journals.items())):     # connection owner (first) closes last
        j.end_run(runner.strategy_metrics.get(sid))
        j.close()
    table = pd.DataFrame({sid: {k: m.get(k) for k in ("trades", "net_pnl", "gross_pnl", "total_charges",
                                                       "win_rate_pct", "expectancy", "profit_factor",
                                                       "max_drawdown")}
                          for sid, m in runner.strategy_metrics.items()}).T
    print("\n== Strategies ==")
    print(table.to_string())
    print(f"\nAll strategies combined: net {metrics['net_pnl']} over {metrics['trades']} trades")
    print("Scorecard across sessions: python -m trading_bot forward-report"
          + (f" --label {group}" if args.label else ""))
    return 0


def _prepare_learning(angel, settings: Settings, set_path: str) -> None:
    """Before a session: fetch the missing index minutes and let the learning models learn from them.
    A failure only means those models sit the day out; it must not stop the session."""
    from .data.history import last_complete_day
    from .execution.strategy_set import load_strategy_set
    from .research import learning_day as ld
    from .scalp.sim import FUT_SLIP_PCT, round_trip_cost_points
    from .strategies.learning_day import HOME

    modes = sorted({s.params["mode"] for s in load_strategy_set(set_path) if s.name == "learning_day"})
    if not modes:
        return
    try:
        intraday = ROOT / "data" / "intraday"
        ld.update_data(angel.candles_raw, ROOT / "data" / "history", intraday, last_complete_day())
        price, lot = 25500.0, 65
        ld.learn(intraday, HOME, modes, round_trip_cost_points(price, lot, settings.costs, FUT_SLIP_PCT) / price)
    except Exception as exc:  # noqa: BLE001
        print(f"Learning step failed ({exc}); the learning models will not trade unless they were already up to date")


def _no_trading_today(angel, instrument, now: datetime | None = None) -> bool:
    """After a session without prices: does the broker's price history, which doesn't use the live feed,
    also have nothing for today? If that can't be checked, assume the feed is at fault."""
    now = now or datetime.now()
    if now.time() < dtime(9, 20):
        return False
    try:
        return angel.get_candles(instrument, "ONE_MINUTE", datetime.combine(now.date(), dtime(9, 15)), now).empty
    except Exception as exc:  # noqa: BLE001
        logging.getLogger(__name__).warning("Can't check whether the market is open: %s", exc)
        return False


def _cmd_paper(args: argparse.Namespace) -> int:
    from .broker.angelone import AngelOneBroker
    from .broker.mock import MockBroker
    from .data.instruments import find_instrument
    from .execution.live_runner import SECONDS_TO_INTERVAL, LiveRunner
    from .execution.schedule import MarketClosed
    from .feed.angel_ws import AngelTickFeed
    from .feed.recorder import TickRecorder
    from .storage import SqliteJournal, new_run_id

    settings = load_settings(args.config)
    name, params = _strategy_from(settings, args.strategy)
    specs = args.symbols or list(settings.feed.symbols)
    if not specs:
        raise ConfigError("No symbols: set feed.symbols in settings.yaml or pass --symbols")
    creds = load_credentials()                                      # fail fast if .env is missing
    instruments = [_resolve_instrument(s, settings.exchange) for s in specs]

    angel = AngelOneBroker(creds, live_enabled=False)               # data only
    angel.connect()
    from .monitor import StatusWriter

    sq = settings.session.square_off_at
    stop_at = (datetime.strptime(args.stop_at, "%H:%M").time() if args.stop_at
               else (datetime.combine(datetime.today(), sq) + timedelta(minutes=5)).time())

    if args.strategy_set:
        _prepare_learning(angel, settings, args.strategy_set)

        def preload(runner, left_open, restore_limits):
            from .execution.recovery import resume_today, settle_earlier_days

            now = datetime.now()
            # enough calendar days for the longest indicator window, with room for a holiday week
            bars = max(math.ceil(s.window * s.builder.seconds / 22500) for s in runner.slots.values())
            days = max(settings.feed.warmup_days + 4, math.ceil(bars * 7 / 5) + 4)
            settle_earlier_days(runner, left_open, lambda inst, end: angel.get_candles(
                inst, "ONE_MINUTE", end - timedelta(days=days), end), now)
            restore_limits()               # after the old trades, which count towards their own day
            for inst in instruments:       # 1-minute history; each strategy resamples it
                hist = angel.get_candles(inst, "ONE_MINUTE", now - timedelta(days=days), now)
                if not hist.empty:
                    resumed = resume_today(runner, left_open, inst.symbol, hist, now)
                    runner.preload_history(inst.symbol, hist, now=now, slots=[
                        s for s in runner.slots_by_symbol[inst.symbol] if not any(s is r for r in resumed)])

        closed = stopped = False

        def drive(runner):
            nonlocal closed, stopped
            try:
                metrics = runner.run_live(AngelTickFeed(angel, instruments), stop_at)
                stopped = runner.stopped_by_user
                closed = runner.ended_early and _no_trading_today(angel, instruments[0])
                return metrics
            finally:
                angel.close()

        recorder = TickRecorder(settings.tick_dir) if settings.feed.record_ticks else None
        code = _run_forward(settings, args, "paper", instruments, True, drive,
                            runner_kwargs={"recorder": recorder, "overrides": _override_view(settings)},
                            prepare=preload)
        if closed:
            raise MarketClosed("No trading at the exchange today")
        if stopped and getattr(args, "multi_day", False):
            raise KeyboardInterrupt                 # results are saved; end the whole forward test too
        return code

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

    try:
        metrics = runner.run_live(AngelTickFeed(angel, instruments), stop_at)
    finally:
        angel.close()
    journal.end_run(metrics)
    journal.close()
    _print_metrics(f"Paper session {journal.run_id}", metrics)
    return 0


def _cmd_forward_run(args: argparse.Namespace) -> int:
    """Paper-trade the strategy set every trading day for N days."""
    from .execution.schedule import keep_awake, load_holidays, run_days

    settings = load_settings(args.config)
    start = datetime.strptime(args.start, "%H:%M").time()
    end = datetime.strptime(args.end, "%H:%M").time()
    label = args.label or f"forward-{datetime.now():%Y-%m-%d}"
    load_credentials()                                  # fail now, not at 09:10, if .env is missing
    print(f"Forward test '{label}': {args.days} trading day(s), {args.start}-{args.end}, "
          f"symbols {' '.join(args.symbols)}. Keep this window open and the lid up; the PC is kept from "
          "falling asleep by itself. Ctrl+C stops.")

    def session(session_end: datetime) -> None:
        ns = argparse.Namespace(config=args.config, symbols=args.symbols, strategy=None,
                                strategy_set=args.strategy_set, stop_at=f"{session_end:%H:%M}",
                                label=label, multi_day=True)
        _cmd_paper(ns)

    def after_day(session_end: datetime) -> None:
        print(f"\n===== Scorecard after {datetime.now():%a %d %b} =====")
        _cmd_forward_report(argparse.Namespace(config=args.config, label=label, mode=["paper"],
                                               min_trades=30, confidence=0.9, max_cost_share=0.5, csv=None))
        _daily_report(settings, label, session_end.date(), args.report_dir, not args.no_git)

    try:
        with keep_awake():
            days = run_days(session, args.days, start, end, after_day=after_day,
                            holidays=load_holidays(ROOT / "config" / "events.yaml"), today_only=args.today)
    except KeyboardInterrupt:
        print("\nForward test stopped by user.")
        return 0
    print(f"\nForward test finished: {days} trading day(s). Scorecard: "
          f"python -m trading_bot forward-report --label {label}")
    return 0


def _daily_report(settings: Settings, label: str, day, report_dir: str, commit: bool) -> None:
    """Write reports/forward/<label>/<day>.md and, if `commit`, commit + push just those files."""
    from .backtest.daily_report import publish, write_daily_report

    files = write_daily_report(settings.db_path, label, day, Path(report_dir))
    print(f"Daily report: {files[0]}")
    if commit:
        print("Git: " + publish(ROOT, files, f"Forward test {label}: daily report {day.isoformat()}"))


def _cmd_daily_report(args: argparse.Namespace) -> int:
    settings = load_settings(args.config)
    day = datetime.strptime(args.date, "%Y-%m-%d").date() if args.date else datetime.now().date()
    _daily_report(settings, args.label, day, args.report_dir, args.commit)
    return 0


def _cmd_forward_report(args: argparse.Namespace) -> int:
    from .backtest.forward import LEGEND, scorecard

    settings = load_settings(args.config)
    modes = tuple(args.mode)
    card = scorecard(settings.db_path, args.label, modes, args.min_trades, args.confidence,
                     args.max_cost_share)
    if card.empty:
        print(f"No {'/'.join(modes)} trades yet" + (f" for label {args.label!r}" if args.label else "")
              + ". Start one: python -m trading_bot paper --strategy-set --symbols FUT:NIFTY")
        return 0
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(card.to_string())
    print()
    print(LEGEND.format(min_trades=args.min_trades, confidence=args.confidence,
                        max_cost=args.max_cost_share))
    if args.csv:
        card.to_csv(args.csv)
        print(f"\nSaved to {args.csv}")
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


def _cmd_fetch_history(args: argparse.Namespace) -> int:
    from .broker.angelone import AngelOneBroker
    from .data.history import SCALP_PRESET, build_csv, download, last_complete_day
    from .data.instruments import find_instrument

    settings = load_settings(args.config)
    if args.preset == "scalp":
        targets = SCALP_PRESET
    elif args.symbol and args.name:
        targets = [(args.name.upper(), args.symbol)]
    else:
        raise ConfigError("Use --preset scalp, or --symbol EXCH:SYMBOL with --name NAME")
    start = datetime.strptime(args.start, "%Y-%m-%d").date()
    end = datetime.strptime(args.end, "%Y-%m-%d").date() if args.end else last_complete_day()
    end = min(end, last_complete_day())
    root = ROOT / "data" / "history"
    out_dir = ROOT / "data" / "intraday"

    broker = AngelOneBroker(load_credentials(), live_enabled=False)   # data only
    broker.connect()
    try:
        for name, spec in targets:
            exch, sym = _parse_symbol(spec, settings.exchange)
            try:
                inst = find_instrument(sym, exch)
            except KeyError as exc:
                print(f"{name}: {exc} - skipped (check the symbol in Angel One's instrument list)")
                continue
            print(f"{name}: {inst.symbol} ({inst.exchange}, token {inst.token}) {start} -> {end}, {args.interval}")
            download(broker.candles_raw, inst, name, args.interval, start, end, root, progress=print)
            r = build_csv(name, args.interval, root, out_dir)
            print(f"{name}: {r.days_ok} days with data, {r.days_empty} empty (holidays), {r.days_error} errors, "
                  f"{r.rows} bars -> {r.csv}"
                  + (f"; {len(r.short_days)} short days (see quality.json)" if r.short_days else ""))
            if r.days_error:
                print(f"{name}: re-run the same command to retry the {r.days_error} failed days")
    finally:
        # no logout: it could end other sessions on the same account (e.g. a paper-trading feed)
        broker.close(logout=False)
    return 0


def _cmd_shares_paper(args: argparse.Namespace) -> int:
    """Monthly share portfolios on paper. Reads prices only; places no orders."""
    from .broker.angelone import AngelOneBroker
    from .data.history import last_complete_day
    from .data.instruments import load_scrip_master
    from .execution.schedule import load_holidays
    from .execution.shares_paper import SharesPaper
    from .research.shares_live import LiveBars, share_instruments

    settings = load_settings(args.config)
    root = Path(args.data)
    if not (root / "share-panel" / "monthly.parquet").exists():
        raise ConfigError(f"No share history in {root}. See scripts/share_research/README.md")
    holidays = load_holidays(ROOT / "config" / "events.yaml")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")       # the rupee sign on a Windows console
    trial = args.action == "trial"
    sp = SharesPaper(root, settings.costs, home=root / ("share-paper-trial" if trial else "share-paper"),
                     capital=args.capital, holidays=holidays)
    report = Path(args.report_dir) / ("trial.md" if trial else "report.md")
    if args.action in ("run", "trial"):
        live = LiveBars(root / "share-live")
        broker = AngelOneBroker(load_credentials(), live_enabled=False)          # prices only
        broker.connect()
        through = last_complete_day()
        try:
            instruments = share_instruments(load_scrip_master())
            done = sp.run_once(live, lambda keys: live.update(broker.candles_raw, instruments, keys, through, progress=print),
                               datetime.now(), through, force_signal=trial)
        except RuntimeError as exc:
            raise BrokerError(str(exc)) from exc
        finally:
            broker.close(logout=False)      # a logout could end the index paper-trading session
        print("Done: " + ("; ".join(done["did"]) or "prices updated, nothing else was due"))
        if done["problems"]:
            print(f"No fresh prices for: {done['problems']}")
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(sp.report(), encoding="utf-8")
        print(f"Report: {report}")
    else:
        print(sp.report())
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
    forward_set = str(ROOT / "config" / "forward_test.yaml")
    reports_dir = str(ROOT / "reports" / "forward")
    rp.add_argument("--strategy")
    rp.add_argument("--strategy-set", nargs="?", const=forward_set,
                    help="run every strategy in a set side by side (default set: config/forward_test.yaml)")
    rp.add_argument("--segment", choices=segments, default="EQ")
    rp.add_argument("--lot-size", type=int, default=1, help="lot size of the replayed instrument")
    rp.add_argument("--label")
    rp.add_argument("--no-db", action="store_true")
    rp.set_defaults(func=_cmd_replay)

    pp = sub.add_parser("paper", help="paper-trade live Angel One ticks (no real orders)")
    pp.add_argument("--symbols", nargs="+",
                    help="SBIN-EQ, NFO:<trading symbol>, or FUT:NIFTY for the nearest future (default: feed.symbols)")
    pp.add_argument("--strategy")
    pp.add_argument("--strategy-set", nargs="?", const=forward_set,
                    help="forward-test every strategy in a set (default set: config/forward_test.yaml)")
    pp.add_argument("--stop-at", help="HH:MM to stop (default: square-off + 5 min)")
    pp.add_argument("--label")
    pp.set_defaults(func=_cmd_paper)

    pn = sub.add_parser("panel", help="local control panel (live status, trades, kill switch)")
    pn.add_argument("--host", default="127.0.0.1")
    pn.add_argument("--port", type=int, default=8787)
    pn.set_defaults(func=_cmd_panel)

    fw = sub.add_parser("forward-run", help="paper-trade the strategy set every trading day for N days")
    fw.add_argument("--symbols", nargs="+", default=["FUT:NIFTY"])
    fw.add_argument("--days", type=int, default=5)
    fw.add_argument("--strategy-set", default=forward_set)
    fw.add_argument("--start", default="09:10", help="login + warm-up time (HH:MM)")
    fw.add_argument("--end", default="15:20", help="session end (HH:MM), after the 15:15 square-off")
    fw.add_argument("--label", help="group name for the scorecard (default: forward-<start date>)")
    fw.add_argument("--report-dir", default=reports_dir, help="where the daily Markdown reports go")
    fw.add_argument("--no-git", action="store_true",
                    help="write the daily report but don't commit and push it")
    fw.add_argument("--today", action="store_true",
                    help="stop after today's session instead of waiting for later days (used by Windows Task Scheduler)")
    fw.set_defaults(func=_cmd_forward_run)

    dr = sub.add_parser("daily-report", help="write one day's forward-test report (Markdown)")
    dr.add_argument("--label", required=True, help="forward-test group, e.g. forward-2026-12-03")
    dr.add_argument("--date", help="YYYY-MM-DD (default: today)")
    dr.add_argument("--report-dir", default=reports_dir)
    dr.add_argument("--commit", action="store_true", help="also commit and push the report")
    dr.set_defaults(func=_cmd_daily_report)

    fr = sub.add_parser("forward-report", help="forward-test scorecard: P(edge), costs vs gross, verdicts")
    fr.add_argument("--label", help="only this forward-test group (default: all)")
    fr.add_argument("--mode", nargs="+", default=["paper"], choices=["paper", "live", "replay"])
    fr.add_argument("--min-trades", type=int, default=30)
    fr.add_argument("--confidence", type=float, default=0.9)
    fr.add_argument("--max-cost-share", type=float, default=0.5,
                    help="drop a strategy if charges take this share of its gross profit")
    fr.add_argument("--csv", help="also save the scorecard to this CSV")
    fr.set_defaults(func=_cmd_forward_report)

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

    fh = sub.add_parser("fetch-history", help="bulk intraday history, saved per day, resumable")
    fh.add_argument("--preset", choices=["scalp"], help="scalp = NIFTY, SENSEX, INDIA VIX (1-min)")
    fh.add_argument("--symbol", help="EXCH:SYMBOL as in Angel One's instrument list, e.g. 'NSE:Nifty 50'")
    fh.add_argument("--name", help="short name for files, e.g. NIFTY")
    fh.add_argument("--interval", default="ONE_MINUTE")
    fh.add_argument("--start", default="2021-01-01", help="YYYY-MM-DD")
    fh.add_argument("--end", help="YYYY-MM-DD (default: today)")
    fh.set_defaults(func=_cmd_fetch_history)

    sh = sub.add_parser("shares-paper", help="monthly share portfolios on paper: learning model vs simple rule")
    sh.add_argument("action", choices=["run", "status", "trial"],
                    help="run = do whatever is due this evening; trial = make picks now in a separate throwaway book")
    sh.add_argument("--data", default=str(Path.home() / "mcpx-data"), help="folder with the share history")
    sh.add_argument("--capital", type=float, default=300_000.0, help="starting paper money per portfolio (first run only)")
    sh.add_argument("--report-dir", default=str(ROOT / "reports" / "shares"))
    sh.set_defaults(func=_cmd_shares_paper)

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
    except (ConfigError, BrokerError, ValueError, KeyError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
