"""Research CLI: `python -m trading_bot.research <command>`.

  download   fetch/refresh 10-year daily data (raw + cleaned + manifest saved)
  run        backtest the whole strategy catalog and write a report
  list       list catalog strategies with sources

Set MCPX_DATA_DIR to keep data outside the checkout (default: ./data).
"""

from __future__ import annotations

import argparse
import logging
import sys
import warnings

from .catalog import build_catalog
from .daily_data import DAILY_DIR, ETFS, NIFTY50, download_universe
from .evaluate import run_catalog
from .portfolio import PortfolioConfig


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="trading_bot.research", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("download")
    d.add_argument("--years", type=int, default=10)
    d.add_argument("--refresh", action="store_true")
    r = sub.add_parser("run")
    r.add_argument("--capital", type=float, default=10_000)
    r.add_argument("--max-positions", type=int, default=3)
    r.add_argument("--split", default="2022-01-01", help="out-of-sample start date")
    r.add_argument("--ids", nargs="+", help="only these strategy ids")
    sub.add_parser("list")
    args = p.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # ₹ on Windows consoles
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    warnings.filterwarnings("ignore", category=RuntimeWarning)

    if args.cmd == "download":
        status = download_universe(ETFS + NIFTY50, args.years, refresh=args.refresh)
        for sym, st in status.items():
            print(f"{sym:12s} {st}")
        print(f"Saved to {DAILY_DIR}")
    elif args.cmd == "run":
        out = run_catalog(args.split, PortfolioConfig(capital=args.capital,
                                                      max_positions=args.max_positions), args.ids)
        print((out.out_dir / "report.md").read_text(encoding="utf-8"))
        print(f"\nSaved to {out.out_dir}")
    else:
        for s in build_catalog():
            print(f"{s.id:28s} {s.category:16s} {s.source}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
