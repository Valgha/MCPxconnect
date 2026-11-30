"""python -m trading_bot.scalp --data-dir <intraday dir> [--base 5|1] [--out <dir>]"""

from __future__ import annotations

import argparse
import logging
import sys
import warnings
from pathlib import Path

from .lab import run_lab


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="trading_bot.scalp", description=__doc__)
    p.add_argument("--data-dir", required=True, help="folder with NIFTY_5m.csv / SENSEX_5m.csv / INDIAVIX_5m.csv"
                                                     " (or *_1m.csv / *_ONE_MINUTE.csv with --base 1)")
    p.add_argument("--base", type=int, default=5, choices=[1, 5])
    p.add_argument("--instruments", nargs="+", default=["NIFTY", "SENSEX"])
    p.add_argument("--out")
    args = p.parse_args(argv)
    logging.disable(logging.WARNING)
    warnings.filterwarnings("ignore")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    out = run_lab(Path(args.data_dir), Path(args.out) if args.out else None, args.base, tuple(args.instruments))
    print((out / "report.md").read_text(encoding="utf-8"))
    print(f"\nSaved to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
