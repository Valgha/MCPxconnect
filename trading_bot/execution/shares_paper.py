"""Monthly paper portfolios of shares: "learning" (the retrained model) and "strong_steady" (a fixed rule).

run_once() is safe to call any evening, any number of times. It
  1. fills orders waiting from an earlier evening at the close of the first session after they were written,
  2. after a month's last session: scores last month's forecasts, retrains, and writes the new orders,
  3. values both portfolios and compares them with the Nifty 500.
Orders carry the time they were written and are only ever filled at a later session's close, so results
cannot leak into the picks. No broker orders are placed: this module has no access to order functions.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from ..broker.costs import order_charges
from ..config import CostConfig
from ..models import Side
from ..research import shares_live as L

log = logging.getLogger(__name__)

PORTFOLIOS = {"learning": "Learning model", "strong_steady": "Simple rule (strong + steady)"}
SHARES, KEEP = 30, 60
SLIPPAGE = 0.0015
DEPOSITORY_FEE = 23.6            # per share sold per day: Rs 20 + 18% GST
REBALANCE_BAND = 0.25            # leave a holding alone while it is within 25% of its equal share
DEFAULT_CAPITAL = 300_000.0


@dataclass
class Portfolio:
    cash: float
    capital: float
    holdings: dict = field(default_factory=dict)    # key -> {"qty", "px", "date"} (px = last close seen)
    trades: list = field(default_factory=list)
    marks: list = field(default_factory=list)       # {"date", "value", "nifty500", "nifty50"}
    notes: list = field(default_factory=list)

    def value(self) -> float:
        return self.cash + sum(h["qty"] * h["px"] for h in self.holdings.values())


def select(scores: pd.Series, held, prices: pd.Series, slot: float, n: int = SHARES, keep: int = KEEP) -> list[str]:
    """Best n shares; a holding stays while it ranks in the top `keep`. Skips shares dearer than one slot."""
    s = scores.dropna().sort_values(ascending=False, kind="stable")
    good = set(s.index[:keep])
    names = [k for k in s.index if k in held and k in good][:n]
    for k in s.index:
        if len(names) >= n:
            break
        if k not in names and prices.get(k, np.inf) * (1 + SLIPPAGE) <= slot:
            names.append(k)
    return names


def roll_forward(p: Portfolio, bars: dict[str, pd.DataFrame], day: pd.Timestamp) -> None:
    """Bring holdings to `day`'s close, allowing for splits, bonuses and businesses split off."""
    for k, h in p.holdings.items():
        b = bars.get(k)
        if b is None or not len(b):
            continue
        seen = pd.Timestamp(h["date"])
        if seen in b.index:                       # the broker rescales old prices after a split or bonus
            f = h["px"] / b["close"].loc[seen]
            if abs(f - 1) > 0.02:
                h["qty"] = int(round(h["qty"] * f, 6))
                p.notes.append(f"{day.date()}: {k} split or bonus, now {h['qty']} shares")
                h["px"] = float(b["close"].loc[seen])
        prev = h["px"]
        for d, r in b.loc[(b.index > seen) & (b.index <= day)].iterrows():
            if r["open"] / prev - 1 < -0.30 and abs(r["close"] / r["open"] - 1) < 0.20:
                p.cash += h["qty"] * (prev - r["open"])
                p.notes.append(f"{d.date()}: {k} opened {r['open'] / prev - 1:.0%}; counted as a split-off business, not a loss")
            prev = float(r["close"])
            h["px"], h["date"] = prev, str(d.date())


def fill(p: Portfolio, targets: list[str], bars: dict[str, pd.DataFrame], day: pd.Timestamp, costs: CostConfig,
         n: int = SHARES) -> None:
    """Trade to `targets` at `day`'s close, plus slippage and all charges. Whole shares only."""
    px = {k: float(b["close"].loc[day]) for k, b in bars.items() if len(b) and day in b.index and b["volume"].loc[day] > 0}
    slot = p.value() / n

    def trade(k: str, qty: int, side: Side) -> None:
        price = px[k] * (1 + SLIPPAGE if side is Side.BUY else 1 - SLIPPAGE)
        fee = order_charges(price * qty, side, "EQ_DELIVERY", costs).total + (DEPOSITORY_FEE if side is Side.SELL else 0)
        p.cash += (-1 if side is Side.BUY else 1) * price * qty - fee
        h = p.holdings.setdefault(k, {"qty": 0, "px": px[k], "date": str(day.date())})
        h["qty"] += qty if side is Side.BUY else -qty
        if h["qty"] == 0:
            del p.holdings[k]
        p.trades.append({"date": str(day.date()), "share": k, "side": side.value, "qty": qty,
                         "price": round(price, 2), "charges": round(fee, 2)})

    for k in list(p.holdings):
        if k not in px:
            p.notes.append(f"{day.date()}: {k} did not trade; holding kept" if k not in targets else f"{day.date()}: {k} did not trade")
        elif k not in targets:
            trade(k, p.holdings[k]["qty"], Side.SELL)
        elif p.holdings[k]["qty"] * px[k] > slot * (1 + REBALANCE_BAND):
            extra = int(p.holdings[k]["qty"] - slot // px[k])
            if extra > 0:
                trade(k, extra, Side.SELL)
    for k in targets:                                                # best ranked first, while cash lasts
        if k not in px:
            continue
        have = p.holdings.get(k, {"qty": 0})["qty"] * px[k]
        if have and have > slot * (1 - REBALANCE_BAND):
            continue
        room = min(slot - have, p.cash - 40)                         # 40 leaves room for charges
        qty = int(room // (px[k] * (1 + SLIPPAGE) * 1.0025))
        if qty > 0:
            trade(k, qty, Side.BUY)


def month_is_over(sessions: pd.DatetimeIndex, holidays: set[date]) -> pd.Timestamp | None:
    """Last session of the latest finished month, or None. A month is finished once no weekday that is not
    a known holiday follows its last session, or as soon as a later month has a session. Today's date is
    not used: during the last day, or if its prices are late, the month would look finished too early."""
    last = sessions[-1]
    d = last.date() + timedelta(days=1)
    while d.weekday() >= 5 or d in holidays:
        d += timedelta(days=1)
    if (d.year, d.month) != (last.year, last.month):
        return last
    earlier = sessions[sessions < last.to_period("M").start_time]
    return earlier[-1] if len(earlier) else None


class SharesPaper:
    def __init__(self, data_root: Path, costs: CostConfig, home: Path | None = None, capital: float = DEFAULT_CAPITAL,
                 holidays: set[date] | None = None):
        self.root, self.costs, self.holidays = Path(data_root), costs, holidays or set()
        self.home = Path(home) if home else self.root / "share-paper"
        (self.home / "forecasts").mkdir(parents=True, exist_ok=True)
        self.path = self.home / "state.json"
        if self.path.exists():
            raw = json.loads(self.path.read_text())
            self.meta = raw["meta"]
            self.books = {k: Portfolio(**v) for k, v in raw["books"].items()}
        else:
            self.meta = {"first_month": None, "pending": None, "signals": [], "skill": []}
            self.books = {k: Portfolio(capital, capital) for k in PORTFOLIOS}

    def save(self) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"meta": self.meta, "books": {k: vars(v) for k, v in self.books.items()}}, indent=1, default=str))
        os.replace(tmp, self.path)

    def held(self) -> list[str]:
        out = {k for b in self.books.values() for k in b.holdings}
        for t in ((self.meta["pending"] or {}).get("targets") or {}).values():
            out |= set(t)
        return sorted(out)

    # ---- one evening ---------------------------------------------------
    def run_once(self, live: L.LiveBars, update, now: datetime, through: date, say=print, force_signal: bool = False) -> dict:
        """`update(keys)` refreshes daily candles and returns {key: problem}."""
        problems = update(list(L.INDEX) + self.held())
        idx = live.bars("NIFTY500")
        idx = idx[idx.index <= pd.Timestamp(through)]
        if "NIFTY500" in problems or not len(idx):
            raise RuntimeError(f"No Nifty 500 prices ({problems.get('NIFTY500', 'empty')}); nothing was changed")
        sessions, last = idx.index, idx.index[-1]
        month = lambda d: pd.Timestamp(d).strftime("%Y-%m")                       # noqa: E731
        if self.meta["first_month"] is None:
            self.meta["first_month"] = month(last)
        bars = {k: live.bars(k) for k in self.held()}
        did = []
        pend = self.meta["pending"]
        if pend:
            later = sessions[sessions > pd.Timestamp(pend["written"][:10])]
            if len(later):
                day = later[0]
                missing = [k for k in self.held() if k in problems]
                if len(missing) > 0.2 * len(self.held()):
                    raise RuntimeError(f"{len(missing)} shares have no fresh prices; not filling. Run again later")
                for name, book in self.books.items():
                    self._mark_days(book, bars, live, sessions[sessions < day])
                    roll_forward(book, bars, day)
                    fill(book, pend["targets"][name], bars, day, self.costs)
                self.meta["pending"] = None
                did.append(f"filled orders at the close of {day.date()}")
        for book in self.books.values():
            self._mark_days(book, bars, live, sessions)
        self.save()                                                  # fills are kept even if the next step fails
        end = month_is_over(sessions, self.holidays)
        if force_signal:
            end = last
        due = end is not None and self.meta["pending"] is None and (
            force_signal or month(end) >= self.meta["first_month"] and month(end) not in [s["month"] for s in self.meta["signals"]])
        if due:
            say(f"Month finished on {end.date()}: refreshing about {L.CANDIDATES} shares and retraining (20-25 minutes)")
            self._signal(live, update, end, now, month(end), say)
            did.append(f"new picks written from prices up to {end.date()}")
        self.meta["last_run"] = now.isoformat(timespec="seconds")
        self.save()
        return {"did": did, "problems": problems, "last_session": last}

    def _mark_days(self, book: Portfolio, bars, live: L.LiveBars, days) -> None:
        if not book.trades:
            return
        n500, n50 = live.bars("NIFTY500")["close"], live.bars("NIFTY50")["close"]
        since = pd.Timestamp(book.marks[-1]["date"] if book.marks else book.trades[0]["date"])
        for d in days[(days > since) if book.marks else (days >= since)]:
            roll_forward(book, bars, d)
            book.marks.append({"date": str(d.date()), "value": round(book.value(), 2),
                               "nifty500": float(n500.get(d, np.nan)), "nifty50": float(n50.get(d, np.nan))})

    def _signal(self, live: L.LiveBars, update, end: pd.Timestamp, now: datetime, month: str, say) -> None:
        keys = sorted(set(L.candidates(self.root)) | set(self.held()))
        problems = update(keys)
        if len(problems) > 0.15 * len(keys):
            raise RuntimeError(f"{len(problems)} of {len(keys)} shares have no fresh prices; no picks made. Run again later")
        ok = [k for k in keys if k not in problems]
        wide = {c: v[v.index <= end] for c, v in live.wide(ok).items()}
        spliced, bad = L.splice(L.load_panel(self.root, ok), wide)
        ends = L.S.month_ends(spliced["close"].index)
        table = L.monthly_table(self.root, spliced, ends)
        self._learn_from_mistakes(table, end)
        scores, info = L.learn_and_score(table, end)
        prices = spliced["raw_close"].loc[end]
        targets = {name: select(scores[name], b.holdings, prices, b.value() / SHARES) for name, b in self.books.items()}
        f = self.home / "forecasts" / f"{month}.csv"
        scores.assign(price=prices.reindex(scores.index)).sort_values("learning", ascending=False).to_csv(f)
        self.meta["pending"] = {"month": month, "prices_to": str(end.date()), "written": now.isoformat(timespec="seconds"),
                                "targets": targets}
        self.meta["signals"].append({"month": month, "prices_to": str(end.date()), "written": now.isoformat(timespec="seconds"),
                                     "ranked": len(scores), "left_out": {**problems, **bad}, "targets": targets, **info})
        say(f"Learned from {info['examples']:,} past outcomes up to {info['last_outcome']}; ranked {len(scores)} shares; "
            f"left out {len(problems) + len(bad)}")

    def _learn_from_mistakes(self, table: pd.DataFrame, end: pd.Timestamp) -> None:
        """Score every earlier forecast whose holding month has ended and record the worst calls."""
        done = {(s["month"]) for s in self.meta["skill"]}
        for sig in self.meta["signals"]:
            d = pd.Timestamp(sig["prices_to"])
            f = self.home / "forecasts" / f"{sig['month']}.csv"
            if sig["month"] in done or d >= end or not f.exists() or d not in table.index.get_level_values(0):
                continue
            real = table.loc[d]["fwd"].dropna()
            if len(real) < 200:                                      # outcome not known yet
                continue
            s = pd.read_csv(f, index_col=0)
            rec = {"month": sig["month"], "average_share_pct": round(real.mean() * 100, 2)}
            for name in PORTFOLIOS:
                both = pd.concat([s[name], real], axis=1).dropna()
                picks = real.reindex(sig["targets"][name]).dropna()
                rec[name] = {"skill": round(float(both.rank().corr().iloc[0, 1]), 3),
                             "picks_pct": round(picks.mean() * 100, 2),
                             "worst": {k: round(v * 100, 1) for k, v in picks.nsmallest(3).items()},
                             "best": {k: round(v * 100, 1) for k, v in picks.nlargest(3).items()}}
            self.meta["skill"].append(rec)

    # ---- report ----------------------------------------------------------
    def report(self) -> str:
        m = self.meta
        out = ["# Monthly shares: paper trading", "", f"Last run: {m.get('last_run', '-')}. No real money and no real orders.", ""]
        out += ["| | Value | Since start | Nifty 500 | Difference | Worst fall | Charges |", "|---|---|---|---|---|---|---|"]
        for name, b in self.books.items():
            if not b.marks:
                out.append(f"| {PORTFOLIOS[name]} | ₹{b.value():,.0f} | not started | | | | |")
                continue
            v = pd.Series([x["value"] for x in b.marks])
            r, i = v.iloc[-1] / b.capital - 1, b.marks[-1]["nifty500"] / b.marks[0]["nifty500"] - 1
            dd = (v / np.maximum(v.cummax(), b.capital) - 1).min()
            out.append(f"| {PORTFOLIOS[name]} | ₹{v.iloc[-1]:,.0f} | {r:+.1%} | {i:+.1%} | {r - i:+.1%} | {dd:.1%} | "
                       f"₹{sum(t['charges'] for t in b.trades):,.0f} |")
        out += ["", "Dividends are left out of both the portfolios and the index. A year or more is needed before the "
                "difference means much.", ""]
        if m["pending"]:
            p = m["pending"]
            out += [f"## Orders waiting (written {p['written']}, prices to {p['prices_to']})", ""]
            for name, t in p["targets"].items():
                b = self.books[name]
                out += [f"**{PORTFOLIOS[name]}**", "", f"- Buy: {', '.join(k for k in t if k not in b.holdings) or 'nothing'}",
                        f"- Sell: {', '.join(k for k in b.holdings if k not in t) or 'nothing'}", ""]
        if m["skill"]:
            out += ["## What each month's forecasts got right and wrong", "",
                    "Skill: +1 is perfect ranking, 0 is guessing. In the backtest the average month was about +0.09.", "",
                    "| Month | Portfolio | Skill | Picks | Average share | Worst picks | Best picks |", "|---|---|---|---|---|---|---|"]
            txt = lambda d: ", ".join(f"{k} {v:+.0f}%" for k, v in d.items())      # noqa: E731
            for s in m["skill"]:
                for name in PORTFOLIOS:
                    x = s[name]
                    out.append(f"| {s['month']} | {PORTFOLIOS[name]} | {x['skill']:+.2f} | {x['picks_pct']:+.1f}% | "
                               f"{s['average_share_pct']:+.1f}% | {txt(x['worst'])} | {txt(x['best'])} |")
            out.append("")
        for name, b in self.books.items():
            if b.holdings:
                out += [f"## {PORTFOLIOS[name]}: holdings", "", "| Share | Quantity | Price | Value |", "|---|---|---|---|"]
                for k, h in sorted(b.holdings.items(), key=lambda x: -x[1]["qty"] * x[1]["px"]):
                    out.append(f"| {k} | {h['qty']} | {h['px']:,.2f} | ₹{h['qty'] * h['px']:,.0f} |")
                out += [f"| Cash | | | ₹{b.cash:,.0f} |", ""]
            if b.notes:
                out += ["Notes: " + "; ".join(b.notes[-10:]), ""]
        return "\n".join(out)
