"""Command-line entry point: `python -m trading_bot <command>`."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime

from .config import ConfigError, ROOT, live_trading_confirmed, load_credentials, load_settings
from .logging_setup import setup_logging
from .risk.kill_switch import KillSwitch


def _cmd_backtest(args: argparse.Namespace) -> int:
    from .backtest import run_backtest
    from .data.historical import generate_synthetic_candles, load_csv
    from .models import Instrument
    from .strategies import create_strategy

    settings = load_settings(args.config)
    name = args.strategy or settings.strategy.name
    params = settings.strategy.params if name == settings.strategy.name else {}
    strategy = create_strategy(name, params)

    if args.csv:
        candles = load_csv(args.csv)
        symbol = args.symbol or "CSV"
    else:
        candles = generate_synthetic_candles(days=args.synthetic_days, seed=args.seed)
        symbol = "SYNTH"

    instrument = Instrument(symbol=symbol, token="0", exchange=settings.exchange)
    result = run_backtest(candles, strategy, settings, instrument)

    print(f"\nBacktest: {strategy.name} {strategy.params}")
    print(f"Data: {symbol}, {len(candles)} candles, {candles.index[0]} -> {candles.index[-1]}")
    print(json.dumps(result.metrics, indent=2, default=str))
    out = result.save(args.out or ROOT / "output" / f"backtest_{datetime.now():%Y%m%d_%H%M%S}")
    print(f"Trades and equity curve saved to {out}")
    return 0


def _cmd_fetch_candles(args: argparse.Namespace) -> int:
    from .broker.angelone import AngelOneBroker
    from .data.historical import save_csv
    from .data.instruments import find_instrument

    settings = load_settings(args.config)
    instrument = find_instrument(args.symbol, args.exchange or settings.exchange)
    broker = AngelOneBroker(load_credentials(), live_enabled=False)
    broker.connect()
    try:
        df = broker.get_candles(
            instrument,
            args.interval or settings.timeframe,
            datetime.strptime(args.start, "%Y-%m-%d").replace(hour=9, minute=15),
            datetime.strptime(args.end, "%Y-%m-%d").replace(hour=15, minute=30),
        )
    finally:
        broker.close()
    out = args.out or ROOT / "data" / f"{instrument.symbol}_{args.interval or settings.timeframe}.csv"
    save_csv(df, out)
    print(f"Saved {len(df)} candles for {instrument.symbol} (token {instrument.token}) to {out}")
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

    bt = sub.add_parser("backtest", help="backtest a strategy on CSV or synthetic data")
    bt.add_argument("--strategy", help="strategy name (default: from config)")
    bt.add_argument("--csv", help="OHLCV CSV with a timestamp column")
    bt.add_argument("--symbol", help="label for CSV data")
    bt.add_argument("--synthetic-days", type=int, default=30)
    bt.add_argument("--seed", type=int, default=42)
    bt.add_argument("--out", help="output folder for trades.csv / equity.csv")
    bt.set_defaults(func=_cmd_backtest)

    fc = sub.add_parser("fetch-candles", help="download historical candles from Angel One")
    fc.add_argument("--symbol", required=True, help="e.g. SBIN-EQ")
    fc.add_argument("--exchange")
    fc.add_argument("--interval", help="e.g. FIVE_MINUTE (default: config timeframe)")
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
    return parser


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
