"""Run the whole catalog: full 10-year, in-sample and out-of-sample sims, luck-adjusted ranking.

Deflated Sharpe Ratio (Bailey & López de Prado, 2014): the probability that a strategy's
Sharpe is real rather than the best of N lucky draws. With ~100 strategies tested, a high
raw Sharpe is expected by chance alone; DSR > 0.95 is the usual bar.
"""

from __future__ import annotations

import json
import logging
import math
import sqlite3
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

from .catalog import StrategySpec, build_catalog
from .daily_data import DATA_DIR, ETFS, load_daily
from .portfolio import PortfolioConfig, SimResult, simulate

log = logging.getLogger(__name__)
_N = NormalDist()
EULER = 0.5772156649


def expected_max_sharpe(sr_variance: float, n_trials: int) -> float:
    if n_trials < 2 or sr_variance <= 0:
        return 0.0
    return math.sqrt(sr_variance) * ((1 - EULER) * _N.inv_cdf(1 - 1 / n_trials)
                                     + EULER * _N.inv_cdf(1 - 1 / (n_trials * math.e)))


def deflated_sharpe(sr: float, sr0: float, n_obs: int, skew: float, kurt: float) -> float:
    """sr, sr0 in per-period (daily) units; kurt is raw (normal = 3)."""
    if n_obs < 3:
        return 0.0
    denom = 1 - skew * sr + (kurt - 1) / 4 * sr ** 2
    if denom <= 0:
        return 0.0
    return _N.cdf((sr - sr0) * math.sqrt(n_obs - 1) / math.sqrt(denom))


@dataclass
class EvalOutput:
    table: pd.DataFrame
    equity: pd.DataFrame
    trades: pd.DataFrame
    out_dir: Path


def _universe(spec: StrategySpec, stocks, etfs):
    return etfs if spec.universe == "etfs" else stocks


def run_catalog(split: str = "2022-01-01", cfg: PortfolioConfig | None = None,
                ids: list[str] | None = None, out_root: Path | None = None) -> EvalOutput:
    cfg = cfg or PortfolioConfig()
    data = load_daily()
    etfs = {s: d for s, d in data.items() if s in ETFS}
    stocks = {s: d for s, d in data.items() if s not in ETFS}
    split_ts = pd.Timestamp(split)
    catalog = [s for s in build_catalog() if not ids or s.id in ids]

    rows, curves, all_trades = [], {}, []
    # benchmark: ₹capital in NIFTYBEES, bought once and held
    if "NIFTYBEES" in etfs:
        bench_specs = [("BENCH_nifty_buy_hold", {"NIFTYBEES": etfs["NIFTYBEES"]})]
    else:
        bench_specs = []
    for name, uni in bench_specs:
        pos = pd.DataFrame({s: 1.0 for s in uni}, index=next(iter(uni.values())).index)
        rows.append(_row(name, "benchmark", "benchmark", "Buy & hold NIFTYBEES", {}, uni, pos,
                         PortfolioConfig(cfg.capital, 1, cfg.slippage_pct, cfg.dp_charge, cfg.costs),
                         split_ts, curves, all_trades))

    for n, spec in enumerate(catalog, 1):
        uni = _universe(spec, stocks, etfs)
        try:
            pos = spec.positions(uni)
        except Exception as exc:  # noqa: BLE001 — one broken strategy must not stop the run
            log.error("%s failed: %s", spec.id, exc)
            continue
        rows.append(_row(spec.id, spec.family, spec.category, spec.source, spec.params,
                         uni, pos, cfg, split_ts, curves, all_trades))
        if n % 10 == 0:
            log.info("%d/%d strategies done", n, len(catalog))

    table = pd.DataFrame(rows).set_index("id")
    strat = table[table["category"] != "benchmark"]
    n_trials = len(strat)
    for period in ("full", "oos"):
        var = float(np.var(strat[f"{period}__daily_sr"])) if n_trials > 1 else 0.0
        sr0 = expected_max_sharpe(var, n_trials)
        table[f"{period}_dsr"] = [
            round(deflated_sharpe(r[f"{period}__daily_sr"], sr0, r[f"{period}__n"],
                                  r[f"{period}__skew"], r[f"{period}__kurt"]), 3)
            for _, r in table.iterrows()
        ]
    bench_oos = table.loc["BENCH_nifty_buy_hold", "oos_cagr_pct"] if "BENCH_nifty_buy_hold" in table.index else 0
    table["robust"] = ((table["is_sharpe"] > 0.5) & (table["oos_sharpe"] > 0.5)
                       & (table["oos_cagr_pct"] > bench_oos) & (table["oos_trades"] >= 10))
    table = table.sort_values(["robust", "oos_sharpe"], ascending=False)
    table = table[[c for c in table.columns if "__" not in c]]

    out_root = out_root or DATA_DIR / "research"
    out_dir = out_root / f"daily_{datetime.now():%Y%m%d_%H%M%S}"
    out_dir.mkdir(parents=True, exist_ok=True)
    equity = pd.DataFrame(curves)
    trades = pd.DataFrame(all_trades)
    table.to_csv(out_dir / "results.csv")
    equity.to_csv(out_dir / "equity_full.csv", index_label="date")
    trades.to_csv(out_dir / "trades_full.csv", index=False)
    (out_dir / "config.json").write_text(json.dumps(
        {"capital": cfg.capital, "max_positions": cfg.max_positions, "slippage_pct": cfg.slippage_pct,
         "dp_charge": cfg.dp_charge, "split": split, "strategies": n_trials,
         "universe_stocks": sorted(stocks), "universe_etfs": sorted(etfs)}, indent=2))
    _save_sqlite(table, out_dir.name)
    result = EvalOutput(table, equity, trades, out_dir)
    (out_dir / "report.md").write_text(render_report(result, cfg, split), encoding="utf-8")
    return result


def render_report(out: EvalOutput, cfg: PortfolioConfig, split: str) -> str:
    t = out.table
    strat = t[t["category"] != "benchmark"]
    b = t.loc["BENCH_nifty_buy_hold"] if "BENCH_nifty_buy_hold" in t.index else None
    cols = ["category", "full_final_value", "full_cagr_pct", "full_sharpe", "full_max_drawdown_pct",
            "full_trades", "full_total_charges", "is_sharpe", "oos_sharpe", "oos_cagr_pct", "full_dsr"]
    lines = [
        f"# Daily strategy research — {out.out_dir.name}",
        "",
        f"* Capital ₹{cfg.capital:,.0f}, max {cfg.max_positions} positions, whole shares, delivery charges, "
        f"₹{cfg.dp_charge:.0f} DP charge per sale, {cfg.slippage_pct}% slippage per fill.",
        f"* In-sample before {split}, out-of-sample from {split}. Strategies were NOT tuned on this data.",
        f"* {len(strat)} strategies; universe = today's NIFTY 50 (survivorship bias: results flattered) + 4 ETFs.",
    ]
    if b is not None:
        lines.append(f"* Benchmark — NIFTYBEES buy & hold: ₹{cfg.capital:,.0f} → ₹{b['full_final_value']:,.0f} "
                     f"({b['full_cagr_pct']}%/yr, max drawdown {b['full_max_drawdown_pct']}%), "
                     f"{b['full_start']} → {b['full_end']}.")
    lines += [
        "",
        "## Headline",
        f"* Robust (Sharpe > 0.5 in both periods, out-of-sample return above buy & hold, ≥ 10 OOS trades): "
        f"**{int(strat['robust'].sum())}** of {len(strat)}.",
        f"* Lost money over the full period: **{int((strat['full_final_value'] < cfg.capital).sum())}** of {len(strat)}.",
        f"* Best deflated Sharpe (probability the edge is not luck, given {len(strat)} trials): "
        f"full {strat['full_dsr'].max():.2f}, out-of-sample {strat['oos_dsr'].max():.2f} (bar: 0.95).",
        "",
        "## Top 20 by out-of-sample Sharpe",
        "",
        t[cols].head(20).to_markdown() if _has_tabulate() else t[cols].head(20).to_string(),
        "",
        "## Median by category",
        "",
        strat.groupby("category")[["full_cagr_pct", "full_sharpe", "full_trades", "full_total_charges"]]
        .median().round(2).to_string(),
        "",
        "Files: results.csv (all metrics), equity_full.csv (daily equity per strategy), "
        "trades_full.csv (every trade), config.json.",
    ]
    return "\n".join(lines)


def _has_tabulate() -> bool:
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False


def _row(sid, family, category, source, params, uni, pos, cfg, split_ts, curves, all_trades) -> dict:
    full: SimResult = simulate(uni, pos, cfg)
    is_: SimResult = simulate(uni, pos, cfg, end=split_ts)
    oos: SimResult = simulate(uni, pos, cfg, start=split_ts)
    curves[sid] = full.equity
    for t in full.trades:
        all_trades.append({"strategy": sid, **t})
    row = {"id": sid, "family": family, "category": category, "source": source,
           "params": json.dumps(params)}
    for prefix, res in (("full", full), ("is", is_), ("oos", oos)):
        for k, v in res.metrics.items():
            if k in ("start", "end") and prefix != "full":
                continue
            row[f"{prefix}_{k}"] = v
    return row


def _save_sqlite(table: pd.DataFrame, run_name: str) -> None:
    db = DATA_DIR / "bot.db"
    db.parent.mkdir(parents=True, exist_ok=True)
    out = table.reset_index().assign(run=run_name, created_at=datetime.now().isoformat(timespec="seconds"))
    with sqlite3.connect(db) as conn:
        out.to_sql("research_daily_results", conn, if_exists="append", index=False)
