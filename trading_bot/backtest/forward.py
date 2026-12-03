"""Forward-test scorecard: is each strategy's edge real, and does it beat its costs?

For every strategy (runs.strategy) across its paper sessions:
  * net vs gross P&L and how much of the gross went to charges ("costs eat X%")
  * P(edge > 0): probability the true average net P&L per trade is above zero, from the
    trades so far (normal approximation of the t-statistic — reasonable from ~30 trades)
  * trades still needed to reach the confidence level at the current average and spread
  * the same for trades that passed the cost gate (gate:pass) — does the gate help?
  * a verdict. The thresholds are parameters; they're defaults, not advice.
"""

from __future__ import annotations

import json
import math
import sqlite3
from pathlib import Path

import pandas as pd

from ..config import ROOT


def _phi(x: float) -> float:
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def _z(p: float) -> float:
    lo, hi = -10.0, 10.0                     # inverse normal by bisection (no scipy needed)
    for _ in range(100):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if _phi(mid) < p else (lo, mid)
    return (lo + hi) / 2


def edge_stats(net: pd.Series, confidence: float = 0.9) -> dict:
    n = int(len(net))
    if n == 0:
        return {"n": 0, "expectancy": None, "p_edge": None, "trades_needed": None}
    mean = float(net.mean())
    sd = float(net.std(ddof=1)) if n > 1 else float("nan")
    if n < 2 or not math.isfinite(sd) or sd == 0:
        p = 1.0 if mean > 0 else 0.0 if mean < 0 else 0.5
        return {"n": n, "expectancy": round(mean, 2), "p_edge": p if n > 1 else None, "trades_needed": None}
    p_edge = _phi(mean / (sd / math.sqrt(n)))
    needed = None
    if mean > 0:
        needed = max(0, math.ceil((_z(confidence) * sd / mean) ** 2) - n)
    return {"n": n, "expectancy": round(mean, 2), "p_edge": round(p_edge, 3), "trades_needed": needed}


def _lab_expectancy() -> dict[str, float]:
    """Per-trade futures P&L per lot on NIFTY from the latest scalping-lab run, by candidate id."""
    runs = sorted(p for p in (ROOT / "data" / "research").glob("scalp_*")
                  if "SUPERSEDED" not in p.name and (p / "candidates.csv").exists())
    if not runs:
        return {}
    df = pd.read_csv(runs[-1] / "candidates.csv")
    if not {"id", "NIFTY_fut", "NIFTY_trades"} <= set(df.columns):
        return {}
    df = df[df["NIFTY_trades"] > 0]
    return dict(zip(df["id"], (df["NIFTY_fut"] / df["NIFTY_trades"]).round(0)))


def _candidate_id(params_json: str) -> str | None:
    try:
        p = json.loads(params_json or "{}")
    except ValueError:
        return None
    if {"family", "filter", "exit", "minutes"} <= set(p):
        return f"{p['family']}|{p['filter']}|{p['exit']}|{p['minutes']}m"
    return None


def scorecard(db_path: Path, label: str | None = None, modes: tuple[str, ...] = ("paper",),
              min_trades: int = 30, confidence: float = 0.9, max_cost_share: float = 0.5) -> pd.DataFrame:
    if not Path(db_path).exists():
        return pd.DataFrame()
    q = ("SELECT t.*, r.strategy, r.params, r.label FROM trades t JOIN runs r ON r.run_id = t.run_id"
         f" WHERE r.mode IN ({','.join('?' * len(modes))})")
    args: list = list(modes)
    if label:
        q += " AND r.label = ?"
        args.append(label)
    with sqlite3.connect(db_path) as conn:
        cols = {r[1] for r in conn.execute("PRAGMA table_info(trades)")}
        trades = pd.read_sql_query(q, conn, params=args)
    if trades.empty:
        return pd.DataFrame()
    if "tags" not in cols:
        trades["tags"] = None
    lab = _lab_expectancy()

    rows = []
    for strat, g in trades.groupby("strategy"):
        g = g.sort_values("exit_time")
        net, gross, charges = g["net_pnl"].sum(), g["gross_pnl"].sum(), g["charges"].sum()
        st = edge_stats(g["net_pnl"], confidence)
        gated = g[g["tags"].fillna("").str.startswith("gate:pass")]
        gst = edge_stats(gated["net_pnl"], confidence) if len(gated) else {"n": 0, "expectancy": None,
                                                                          "p_edge": None}
        cum = g["net_pnl"].cumsum()
        max_dd = float((cum - cum.cummax().clip(lower=0)).min()) if len(cum) else 0.0
        cost_share = charges / gross if gross > 0 else None

        n = st["n"]
        if n < min_trades:
            verdict = f"collecting data ({n}/{min_trades} trades)"
        elif st["p_edge"] is not None and st["p_edge"] < 0.2:
            verdict = "drop: losing after costs"
        elif gross <= 0:
            verdict = "drop: no gross edge"
        elif cost_share is not None and cost_share >= max_cost_share:
            verdict = f"drop: charges eat {cost_share:.0%} of gross"
        elif st["p_edge"] is not None and st["p_edge"] >= confidence and net > 0:
            verdict = "ready for a 1-lot live trial"
        else:
            more = st["trades_needed"]
            verdict = "keep testing" + (f" (~{more} more trades)" if more else "")

        rows.append({
            "strategy": strat,
            "sessions": g["run_id"].nunique(),
            "days": pd.to_datetime(g["exit_time"]).dt.date.nunique(),
            "trades": n,
            "win_rate_pct": round(float((g["net_pnl"] > 0).mean() * 100), 1),
            "gross_pnl": round(float(gross), 0),
            "charges": round(float(charges), 0),
            "net_pnl": round(float(net), 0),
            "costs_pct_of_gross": round(cost_share * 100, 0) if cost_share is not None else None,
            "expectancy": st["expectancy"],
            "p_edge": st["p_edge"],
            "trades_needed": st["trades_needed"],
            "gate_pass_trades": gst["n"],
            "gate_pass_expectancy": gst["expectancy"],
            "max_drawdown": round(max_dd, 0),
            "lab_expectancy_per_lot": lab.get(_candidate_id(g["params"].iloc[0]) or ""),
            "verdict": verdict,
        })
    out = pd.DataFrame(rows).set_index("strategy")
    return out.sort_values(["p_edge", "net_pnl"], ascending=False, na_position="last")


LEGEND = """How to read this:
  costs_pct_of_gross  share of the gross profit paid as brokerage/taxes (100% = the broker got it all)
  p_edge              probability the true net P&L per trade is above zero, given the trades so far
  trades_needed       more trades needed to reach the confidence level at today's average and spread
  gate_pass_*         only trades whose target was >= 3x their round-trip cost (does the gate help?)
  lab_expectancy      what the scalping lab measured per NIFTY trade (per lot) - compare with expectancy
Verdicts use: >= {min_trades} trades, p_edge >= {confidence}, charges < {max_cost:.0%} of gross."""
