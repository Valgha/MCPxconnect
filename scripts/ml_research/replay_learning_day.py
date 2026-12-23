"""Run past sessions through the real paper-trading runner and compare each trade with the backtest's.
python scripts/ml_research/replay_learning_day.py [sessions]"""
import logging
import sys
import tempfile
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from trading_bot.config import load_settings                                       # noqa: E402
from trading_bot.execution.live_runner import LiveRunner, StrategySpec             # noqa: E402
from trading_bot.models import Instrument, Tick                                    # noqa: E402
from trading_bot.research import learning_day as D                                 # noqa: E402
from trading_bot.risk.kill_switch import KillSwitch                                # noqa: E402
from trading_bot.scalp.data import load_instrument                                  # noqa: E402
from trading_bot.strategies.learning_day import HOME                                # noqa: E402

logging.disable(logging.CRITICAL)
data = Path("data/intraday")
E, X, _, _ = D.load_examples(data)
m1, _ = load_instrument(data, "NIFTY", 1)
model = D.LearnedModel.load(D.model_path(HOME, "yearly"))
e = E[E["inst"] == "NIFTY"]
days = list(e["date"].unique())
same = trades = 0
for d in map(pd.Timestamp, days[-int(sys.argv[1]) if len(sys.argv) > 1 else -15:]):
    g = e[e["date"] == d]
    want = D.first_trade(g, model.forecast(X.loc[g.index]), model.cost)
    home = tempfile.mkdtemp()
    model.facts = {k: X.loc[g.index[0], k] for k in D.DAILY}
    model.facts_date = m1.index[m1.index < d][-1].date()
    model.save(D.model_path(home, "yearly"))
    inst = Instrument("NIFTYTEST", "1", "NFO", 65, 0.05, "FUT")
    r = LiveRunner(load_settings(), None, None, [inst], None, KillSwitch(None), mode="replay",
                   strategies=[StrategySpec("t", "learning_day", {"mode": "yearly", "home": home}, 100000, {"max_daily_loss": 25000})])
    r.preload_history("NIFTYTEST", m1[m1.index < d].iloc[-375 * 9:], now=d + timedelta(hours=9, minutes=10))
    for ts, b in m1[m1.index.normalize() == d].iterrows():
        path = (b["open"], b["low"], b["high"], b["close"]) if b["close"] >= b["open"] else (b["open"], b["high"], b["low"], b["close"])
        for k, px in enumerate(path):
            r.process_tick("NIFTYTEST", Tick(ts.to_pydatetime() + timedelta(seconds=(0, 20, 40, 59)[k]), "1", float(px), 1, 0))
    r.finish()
    got = r.all_trades()
    t = got[0] if got else None
    ok = (want is None and t is None) or (want is not None and t is not None and t.direction == want["side"] and f"{t.entry_time:%H:%M}" == want["time"])
    same += ok
    trades += t is not None
    print(d.date(), "backtest", want and (want["time"], want["side"], want["result_pct"]), "| paper",
          t and (f"{t.entry_time:%H:%M}", t.direction, round(t.net_pnl / t.entry_price / t.quantity * 100, 3), t.exit_reason, f"Rs {t.net_pnl:,.0f}"), "" if ok else "  <-- DIFFERENT")
print(f"{same} sessions agree, {trades} trades")
