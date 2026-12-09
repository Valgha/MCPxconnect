"""Daily forward-test report: one Markdown file per trading day, kept in git.

`write_daily_report` reads the journal (paper trades of one forward-test label) and writes
`<out_dir>/<label>/<YYYY-MM-DD>.md` with that day's results per strategy, the day's trades and the
running scorecard, plus `scorecard.csv` (overwritten daily) next to it. `publish` commits only those
files and pushes them, so the history of the forward test lives in the repo.
"""

from __future__ import annotations

import logging
import math
import sqlite3
import subprocess
from datetime import date
from pathlib import Path

import pandas as pd

from .forward import scorecard

log = logging.getLogger(__name__)

CARD_COLS = ["days", "trades", "win_rate_pct", "gross_pnl", "charges", "net_pnl", "costs_pct_of_gross",
             "expectancy", "p_edge", "trades_needed", "lab_expectancy_per_lot", "verdict"]


def _fmt(v) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return ""
    if isinstance(v, float):
        return f"{v:,.2f}".rstrip("0").rstrip(".") if abs(v) < 1 else f"{v:,.0f}"
    return str(v).replace("|", "/")


def md_table(df: pd.DataFrame, index_name: str | None = None) -> str:
    """Markdown table without the optional `tabulate` dependency."""
    if df.empty:
        return "_none_\n"
    cols = ([index_name] if index_name else []) + [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for idx, row in df.iterrows():
        cells = ([_fmt(idx)] if index_name else []) + [_fmt(v) for v in row.tolist()]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def day_trades(db_path: Path, label: str, day: date, modes: tuple[str, ...] = ("paper",)) -> pd.DataFrame:
    if not Path(db_path).exists():
        return pd.DataFrame()
    q = ("SELECT r.strategy, t.symbol, t.direction, t.quantity, t.entry_time, t.entry_price,"
         " t.exit_time, t.exit_price, t.exit_reason, t.gross_pnl, t.charges, t.net_pnl"
         " FROM trades t JOIN runs r ON r.run_id = t.run_id"
         f" WHERE r.label = ? AND r.mode IN ({','.join('?' * len(modes))}) AND date(t.exit_time) = ?"
         " ORDER BY t.exit_time")
    with sqlite3.connect(db_path) as conn:
        return pd.read_sql_query(q, conn, params=[label, *modes, day.isoformat()])


def strategies_in(db_path: Path, label: str) -> list[str]:
    if not Path(db_path).exists():
        return []
    with sqlite3.connect(db_path) as conn:
        return [r[0] for r in conn.execute(
            "SELECT DISTINCT strategy FROM runs WHERE label = ? ORDER BY strategy", (label,))]


def render(label: str, day: date, trades: pd.DataFrame, card: pd.DataFrame,
           strategies: list[str]) -> str:
    out = [f"# Forward test `{label}`: {day:%a %d %b %Y}", "",
           "Paper trading only (no real orders). Each strategy is a separate ₹1,00,000 paper book "
           "trading 1 lot; P&L is after brokerage, taxes and slippage.", ""]

    names = sorted(set(strategies) | set(trades["strategy"] if not trades.empty else []))
    per = pd.DataFrame(index=pd.Index(names, name="strategy"),
                       columns=["trades", "wins", "gross_pnl", "charges", "net_pnl"], dtype=float).fillna(0)
    if not trades.empty:
        g = trades.groupby("strategy")
        per.loc[g.size().index, "trades"] = g.size()
        per.loc[g.size().index, "wins"] = g["net_pnl"].apply(lambda s: (s > 0).sum())
        for c in ("gross_pnl", "charges", "net_pnl"):
            per.loc[g.size().index, c] = g[c].sum()
    per = per.astype({"trades": int, "wins": int})
    total = per.sum(numeric_only=True)
    out += ["## Today", ""]
    if trades.empty:
        out += ["No trades closed today (no signals passed the filters, a market holiday, "
                "or the session did not run: check the forward-run window).", ""]
    else:
        out += [f"**All strategies: {int(total['trades'])} trades, net ₹{total['net_pnl']:,.0f}** "
                f"(gross ₹{total['gross_pnl']:,.0f}, charges ₹{total['charges']:,.0f}).", ""]
    out += [md_table(per.sort_values("net_pnl", ascending=False), "strategy"), ""]

    out += ["## Scorecard so far (all days of this forward test)", ""]
    if card.empty:
        out += ["_No trades yet._", ""]
    else:
        out += [md_table(card[[c for c in CARD_COLS if c in card.columns]], "strategy"), "",
                "- `p_edge`: probability the strategy's true net P&L per trade is above zero.",
                "- `costs_pct_of_gross`: share of gross profit paid to the broker and taxes.",
                "- Ready for live only at 30+ trades, p_edge ≥ 0.9 and costs < 50% of gross.", ""]

    out += ["## Today's trades", ""]
    if trades.empty:
        out += ["_none_", ""]
    else:
        t = trades.copy()
        for c in ("entry_time", "exit_time"):
            t[c] = pd.to_datetime(t[c]).dt.strftime("%H:%M")
        out += [md_table(t.set_index("strategy"), "strategy"), ""]
    return "\n".join(out)


def write_daily_report(db_path: Path, label: str, day: date, out_dir: Path) -> list[Path]:
    """Write the day's report and the running scorecard. Returns the files written."""
    folder = Path(out_dir) / label
    folder.mkdir(parents=True, exist_ok=True)
    trades = day_trades(db_path, label, day)
    card = scorecard(db_path, label)
    md = folder / f"{day.isoformat()}.md"
    md.write_text(render(label, day, trades, card, strategies_in(db_path, label)), encoding="utf-8")
    files = [md]
    if not card.empty:
        csv = folder / "scorecard.csv"
        card.to_csv(csv)
        files.append(csv)
    return files


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, timeout=120)


def publish(repo: Path, files: list[Path], message: str, push: bool = True) -> str:
    """Commit only `files` (other local changes are left alone) and push. Never raises."""
    try:
        rel = [str(Path(f).resolve().relative_to(Path(repo).resolve())) for f in files]
        add = _git(repo, "add", "--", *rel)
        if add.returncode:
            return f"git add failed: {add.stderr.strip()}"
        if not _git(repo, "diff", "--cached", "--quiet", "--", *rel).returncode:
            return "report unchanged; nothing to commit"
        commit = _git(repo, "commit", "-m", message, "--only", "--", *rel)
        if commit.returncode:
            return f"git commit failed: {commit.stderr.strip() or commit.stdout.strip()}"
        if not push:
            return "committed (not pushed)"
        p = _git(repo, "push", "-u", "origin", "HEAD")
        return "committed and pushed" if not p.returncode else f"committed; push failed: {p.stderr.strip()}"
    except Exception as exc:  # noqa: BLE001 — a report must never stop the forward test
        log.exception("Publishing the daily report failed")
        return f"publish failed: {exc}"
