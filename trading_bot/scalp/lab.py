"""Scalping lab pipeline: loss-reduction study + 1000 candidates + validation + report.

python -m trading_bot.scalp --data-dir <intraday dir> [--base 5|1] [--out <dir>]
"""

from __future__ import annotations

import json
import sqlite3
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import load_settings
from ..research.index_derivatives import NIFTY, SENSEX, IndexSpec
from .candidates import EXITS, Candidate, generate, signals
from .data import Bars, build_bars, load_instrument, resample
from .sim import (FUT_SLIP_PCT, OPT_SLIP_PCT, ExitCfg, Rules, daily_series, futures_pnl, options_pnl,
                  round_trip_cost_points, simulate)
from .validate import col_sharpe, dsr_all, pbo_cscv, split_days

SPECS = {"NIFTY": NIFTY, "SENSEX": SENSEX}


@dataclass
class Inst:
    spec: IndexSpec
    bars: dict[int, Bars]           # timeframe minutes -> bars
    days: list                      # sorted dates
    trading_days: set
    cost_pts: float


def load(data_dir: Path, names: list[str], base: int, costs,
         timeframes: tuple[int, ...] | None = None) -> dict[str, Inst]:
    from .candidates import TIMEFRAMES

    out = {}
    for name in names:
        df, vix = load_instrument(data_dir, name, base)
        bars = {m: build_bars(resample(df, m) if m != base else df, name, m, vix) 
                for m in sorted({base, *(timeframes or TIMEFRAMES[base])})}
        days = sorted(set(df.index.date))
        spec = SPECS[name]
        cost = round_trip_cost_points(float(df["close"].median()), spec.lot, costs, FUT_SLIP_PCT)
        out[name] = Inst(spec, bars, days, set(days), cost)
    return out


def _run(inst: Inst, b: Bars, lg, sh, ex: ExitCfg, rules: Rules, costs, with_options=True,
         charge_mult=1.0, slip_mult=1.0):
    t = simulate(b, lg, sh, ex, rules, inst.cost_pts * charge_mult)
    fut = futures_pnl(b, t, inst.spec.lot, costs, FUT_SLIP_PCT * slip_mult, charge_mult)
    opt = options_pnl(b, t, inst.spec, costs, inst.trading_days, OPT_SLIP_PCT * slip_mult, charge_mult) \
        if with_options else np.zeros(len(t))
    n = len(inst.days)
    return t, fut, opt, daily_series(b, t, fut, n), daily_series(b, t, opt, n)


def _summary(t, fut, opt, dfut, dopt) -> dict:
    cum = np.cumsum(dfut)
    dd = float((cum - np.maximum.accumulate(np.r_[0, cum])[1:]).min()) if len(cum) else 0.0
    return {
        "trades": len(t),
        "win_pct": round(float((fut > 0).mean() * 100), 1) if len(t) else 0.0,
        "fut_net": round(float(fut.sum()), 0),
        "opt_net": round(float(opt.sum()), 0),
        "worst_day_fut": round(float(dfut.min()), 0) if len(dfut) else 0.0,
        "losing_days_fut": int((dfut < 0).sum()),
        "max_drawdown_fut": round(dd, 0),
    }


# ---- step 3: loss-reduction study -------------------------------------------
def loss_study(insts: dict[str, Inst], base: int, costs) -> pd.DataFrame:
    rows = []
    for name, inst in insts.items():
        b = inst.bars[base]
        lg, sh = signals(b, Candidate("ema_cross", "none", "-", base))
        ex = ExitCfg("pct", sl=0.5, tp=1.0, reverse=True)         # the bot's current exits
        day_limit = round(float(np.nanmedian(b.c)) * 0.005)       # 0.5% of price, in points
        variants = {
            "baseline (current bot)": Rules(),
            "regime filter (ER>=0.4)": Rules(regime_min_er=0.4),
            "target >= 3x cost": Rules(min_target_vs_cost=3),
            "cooldown 30 min after loss": Rules(cooldown_bars_after_loss=max(1, 30 // base)),
            "max 3 trades/day": Rules(max_trades_per_day=3),
            f"daily loss limit {day_limit} pts": Rules(daily_loss_limit_pts=day_limit),
            "skip first 15 min": Rules(skip_first_minutes=15),
        }
        variants["ALL combined"] = Rules(max_trades_per_day=3, cooldown_bars_after_loss=max(1, 30 // base),
                                         daily_loss_limit_pts=day_limit, min_target_vs_cost=3,
                                         skip_first_minutes=15, regime_min_er=0.4)
        # chosen AFTER seeing the single-rule results above -> in-sample, needs fresh data to confirm
        variants["regime + cooldown + daily limit (picked)"] = Rules(
            regime_min_er=0.4, cooldown_bars_after_loss=max(1, 30 // base), daily_loss_limit_pts=day_limit)
        for label, rules in variants.items():
            res = _run(inst, b, lg, sh, ex, rules, costs)
            rows.append({"index": name, "variant": label, **_summary(*res)})
    return pd.DataFrame(rows)


# ---- step 4: candidates + validation ------------------------------------------
def common_days(insts: dict[str, Inst]) -> list:
    """Dates every index has data for; P&L is only combined on these."""
    return sorted(set.intersection(*(i.trading_days for i in insts.values())))


_WORK: tuple = ()


def _init_worker(*args) -> None:
    global _WORK
    data_dir, names, base, costs, timeframes = args
    _WORK = (load(data_dir, names, base, costs, timeframes), base, costs)


def _run_chunk(cands: list[Candidate]):
    insts, _, costs = _WORK
    return _matrix(insts, cands, costs)


def candidates_matrix(insts: dict[str, Inst], base: int, costs, timeframes=None, workers: int = 1,
                      data_dir: Path | None = None):
    cands = generate(base, timeframes)
    if workers <= 1:
        table, M_fut, M_opt = _matrix(insts, cands, costs)
        return cands, table, M_fut, M_opt
    # one task per signal/filter/timeframe so its signals are computed once
    groups: dict[tuple, list[Candidate]] = {}
    for c in cands:
        groups.setdefault((c.family, c.filter, c.minutes), []).append(c)
    chunks = sorted(groups.values(), key=lambda g: g[0].minutes)       # slowest first
    with ProcessPoolExecutor(workers, initializer=_init_worker,
                             initargs=(data_dir, list(insts), base, costs, timeframes)) as pool:
        parts = list(pool.map(_run_chunk, chunks))
    table = pd.concat([p[0] for p in parts])
    order = table.index.get_indexer([c.id for c in cands])
    return (cands, table.iloc[order], np.concatenate([p[1] for p in parts], axis=1)[:, order],
            np.concatenate([p[2] for p in parts], axis=1)[:, order])


def _matrix(insts: dict[str, Inst], cands: list[Candidate], costs):
    names = list(insts)
    days = common_days(insts)
    n_days = len(days)
    M_fut = np.zeros((n_days, len(cands)))
    M_opt = np.zeros((n_days, len(cands)))
    rows = []
    sig_cache: dict = {}
    for j, c in enumerate(cands):
        row = {"id": c.id, "family": c.family, "filter": c.filter, "exit": c.exit, "minutes": c.minutes}
        for name in names:
            inst = insts[name]
            b = inst.bars[c.minutes]
            key = (name, c.family, c.filter, c.minutes)
            if key not in sig_cache:
                sig_cache[key] = signals(b, c)
            lg, sh = sig_cache[key]
            t, fut, opt, dfut, dopt = _run(inst, b, lg, sh, EXITS[c.exit], Rules(), costs)
            M_fut[:, j] += _align(dfut, inst, days)
            M_opt[:, j] += _align(dopt, inst, days)
            row[f"{name}_trades"] = len(t)
            row[f"{name}_fut"] = round(float(fut.sum()), 0)
            row[f"{name}_opt"] = round(float(opt.sum()), 0)
        rows.append(row)
    return pd.DataFrame(rows).set_index("id"), M_fut, M_opt


def _align(daily: np.ndarray, inst: Inst, days: list) -> np.ndarray:
    """Pick the P&L of `days` by date (indices can have different missing days)."""
    if len(days) == len(inst.days):
        return daily
    return daily[np.searchsorted(np.array(inst.days), np.array(days))]


def validate(table: pd.DataFrame, M: np.ndarray, prefix: str, is_frac: float = 0.6) -> dict:
    is_idx, oos_idx = split_days(M.shape[0], is_frac)
    table[f"{prefix}_net"] = M.sum(axis=0).round(0)
    table[f"{prefix}_is_net"] = M[is_idx].sum(axis=0).round(0)
    table[f"{prefix}_oos_net"] = M[oos_idx].sum(axis=0).round(0)
    table[f"{prefix}_is_sharpe"] = col_sharpe(M[is_idx]).round(3)
    table[f"{prefix}_oos_sharpe"] = col_sharpe(M[oos_idx]).round(3)
    table[f"{prefix}_dsr"] = dsr_all(M).round(3)
    pbo = pbo_cscv(M, blocks=8)
    top = table[f"{prefix}_is_net"].nlargest(20).index
    return {"pbo": pbo, "is_days": len(is_idx), "oos_days": len(oos_idx),
            "top20_is_mean_oos_net": float(table.loc[top, f"{prefix}_oos_net"].mean()),
            "all_mean_oos_net": float(table[f"{prefix}_oos_net"].mean())}


def stress_top(insts, base, costs, table: pd.DataFrame, prefix: str, top_n: int = 20) -> pd.DataFrame:
    """Re-run the top IS candidates with charges x2 and slippage x2."""
    out = []
    days = common_days(insts)
    n_days = len(days)
    _, oos_idx = split_days(n_days)
    for cid in table[f"{prefix}_is_net"].nlargest(top_n).index:
        fam, flt, ex, m = cid.split("|")
        c = Candidate(fam, flt, ex, int(m[:-1]))
        tot = {"charges x2": np.zeros(n_days), "slippage x2": np.zeros(n_days)}
        for name, inst in insts.items():
            b = inst.bars[c.minutes]
            lg, sh = signals(b, c)
            for label, kw in (("charges x2", {"charge_mult": 2.0}), ("slippage x2", {"slip_mult": 2.0})):
                _, _, _, dfut, dopt = _run(inst, b, lg, sh, EXITS[c.exit], Rules(), costs,
                                           with_options=(prefix == "opt"), **kw)
                tot[label] += _align(dfut if prefix == "fut" else dopt, inst, days)
        out.append({"id": cid, **{f"oos_{k}": round(float(v[oos_idx].sum()), 0) for k, v in tot.items()}})
    return pd.DataFrame(out).set_index("id")


def run_lab(data_dir: Path, out_dir: Path | None = None, base: int = 5,
            names: tuple[str, ...] = ("NIFTY", "SENSEX"),
            timeframes: tuple[int, ...] | None = None, workers: int = 1, save_db: bool = True) -> Path:
    settings = load_settings()
    costs = settings.costs
    insts = load(Path(data_dir), list(names), base, costs, timeframes)
    shared = common_days(insts)
    out = Path(out_dir or Path(data_dir).parent / "research" / f"scalp_{datetime.now():%Y%m%d_%H%M%S}")
    out.mkdir(parents=True, exist_ok=True)

    loss = loss_study(insts, base, costs)
    loss.to_csv(out / "loss_reduction.csv", index=False)

    cands, table, M_fut, M_opt = candidates_matrix(insts, base, costs, timeframes, workers, Path(data_dir))
    vf = validate(table, M_fut, "fut")
    vo = validate(table, M_opt, "opt")
    sf = stress_top(insts, base, costs, table, "fut")
    so = stress_top(insts, base, costs, table, "opt")
    for prefix, st in (("fut", sf), ("opt", so)):
        table[f"{prefix}_survivor"] = False
        for cid, r in st.iterrows():
            row = table.loc[cid]
            table.loc[cid, f"{prefix}_survivor"] = bool(
                row[f"{prefix}_is_net"] > 0 and row[f"{prefix}_oos_net"] > 0 and row[f"{prefix}_dsr"] > 0.95
                and r["oos_charges x2"] > 0 and r["oos_slippage x2"] > 0)
    table.to_csv(out / "candidates.csv")
    sf.to_csv(out / "stress_top20_fut.csv"); so.to_csv(out / "stress_top20_opt.csv")
    days = [str(d) for d in shared]
    pd.DataFrame(M_fut, index=days, columns=table.index).to_csv(out / "daily_fut.csv")
    pd.DataFrame(M_opt, index=days, columns=table.index).to_csv(out / "daily_opt.csv")
    meta = {"data_dir": str(data_dir), "base_minutes": base, "timeframes": sorted({c.minutes for c in cands}),
            "days_per_index": {n: len(i.days) for n, i in insts.items()},
            "vix_coverage": {n: round(float(np.isfinite(i.bars[base].vix).mean()), 3) for n, i in insts.items()}, "instruments": list(names),
            "days": len(days), "first_day": days[0], "last_day": days[-1], "candidates": len(cands),
            "cost_points_round_trip": {n: round(i.cost_pts, 2) for n, i in insts.items()},
            "validation_fut": vf, "validation_opt": vo}
    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    (out / "report.md").write_text(render(meta, loss, table, sf, so), encoding="utf-8")
    if not save_db:
        return out
    db = Path(data_dir).parent / "bot.db"
    with sqlite3.connect(db) as conn:
        table.reset_index().assign(run=out.name).to_sql("scalp_candidates", conn, if_exists="append", index=False)
        loss.assign(run=out.name).to_sql("scalp_loss_study", conn, if_exists="append", index=False)
    return out


def render(meta, loss: pd.DataFrame, table: pd.DataFrame, sf, so) -> str:
    vf, vo = meta["validation_fut"], meta["validation_opt"]
    def fam_stats(prefix):
        g = table.groupby("family")[[f"{prefix}_net", f"{prefix}_oos_net"]].median().round(0)
        g["share_profitable"] = table.groupby("family")[f"{prefix}_net"].apply(lambda s: round((s > 0).mean() * 100))
        return g.sort_values(f"{prefix}_oos_net", ascending=False)
    cols_f = ["NIFTY_trades", "fut_net", "fut_is_net", "fut_oos_net", "fut_oos_sharpe", "fut_dsr"]
    cols_o = ["NIFTY_trades", "opt_net", "opt_is_net", "opt_oos_net", "opt_oos_sharpe", "opt_dsr"]
    L = [
        "# Scalping lab report",
        "",
        f"Data: {meta['instruments']} {meta['base_minutes']}-min bars, {meta['days']} trading days "
        f"({meta['first_day']} → {meta['last_day']}). Candidates: {meta['candidates']}. "
        f"P&L per 1 lot of each index, after charges and slippage. Options are Black-Scholes "
        f"estimates (India VIX, trading-time decay), not market prices.",
        f"Round-trip cost in index points (futures): {meta['cost_points_round_trip']}",
        "",
        "## Step 3 — loss reduction on the current model (EMA 9/21, SL 0.5%, TP 1%)",
        "",
        loss.to_string(index=False),
        "",
        f"## Step 4 — {len(table)} candidates",
        "",
        f"* Futures: profitable over all days: {(table['fut_net'] > 0).sum()} / {len(table)}; "
        f"profitable in BOTH in-sample and out-of-sample: {((table['fut_is_net'] > 0) & (table['fut_oos_net'] > 0)).sum()}; "
        f"deflated Sharpe > 0.95: {(table['fut_dsr'] > 0.95).sum()}; survivors: {int(table['fut_survivor'].sum())}.",
        f"* Options: profitable over all days: {(table['opt_net'] > 0).sum()} / {len(table)}; "
        f"profitable in both halves: {((table['opt_is_net'] > 0) & (table['opt_oos_net'] > 0)).sum()}; "
        f"deflated Sharpe > 0.95: {(table['opt_dsr'] > 0.95).sum()}; survivors: {int(table['opt_survivor'].sum())}.",
        f"* Probability of backtest overfitting (PBO): futures {vf['pbo']['pbo']:.2f}, options {vo['pbo']['pbo']:.2f} "
        f"(0 = picking the best backtest works, 0.5 = no better than random).",
        f"* The 20 best in-sample candidates averaged {vf['top20_is_mean_oos_net']:.0f} (fut) / "
        f"{vo['top20_is_mean_oos_net']:.0f} (opt) out-of-sample vs {vf['all_mean_oos_net']:.0f} / "
        f"{vo['all_mean_oos_net']:.0f} for all candidates.",
        "",
        "### Median by signal family (futures)",
        "", fam_stats("fut").to_string(), "",
        "### Median by signal family (options)",
        "", fam_stats("opt").to_string(), "",
        "### Top 15 by out-of-sample futures P&L",
        "", table.sort_values("fut_oos_net", ascending=False)[cols_f].head(15).to_string(), "",
        "### Top 15 by out-of-sample options P&L",
        "", table.sort_values("opt_oos_net", ascending=False)[cols_o].head(15).to_string(), "",
        "### Stress test of the 20 best in-sample candidates (out-of-sample P&L)",
        "", "Futures:", sf.to_string(), "", "Options:", so.to_string(),
    ]
    return "\n".join(L)
