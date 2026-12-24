# MCPxconnect

Automated trading bot for **Angel One SmartAPI**, with backtesting, paper trading, risk controls and
(next milestones) an MCP control layer with security checks.

> ⚠️ Trading involves real financial risk. Every strategy goes **backtest → paper → small live**.
> Real orders are blocked unless you turn on **two** separate locks (see *Safety*).

## Layout

```
trading_bot/
  config.py          settings.yaml + .env loading and validation
  models.py          Instrument, Signal, Order, Position, Trade
  broker/            Broker interface, MockBroker (backtest/paper), AngelOneBroker (SmartAPI)
  data/              CSV loader, synthetic candles, Angel One instrument master lookup
  strategies/        Strategy interface + ema_crossover example + registry
  risk/              RiskManager (sizing, daily limits) + file-based KillSwitch
  execution/         TradingEngine — same code path for backtest, paper and live
  execution/live_runner.py  tick-driven runner for paper trading and tick replay
  backtest/          Backtest runner, metrics, out-of-sample split, stress tests
  feed/              Angel One WebSocket v2 feed, candle builder, tick recorder, replay
  storage/           SQLite journal (runs, signals, orders, trades, equity) + analytics views
  monitor/           live status snapshot (state/status.json) + local control panel
config/settings.yaml capital, session times, risk limits, costs, feed, strategy
docs/dashboards.md   Metabase dashboard definitions (SQL per card)
tests/               pytest suite
```

## Setup (Windows / PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt            # core: backtesting
pip install -r requirements-live.txt       # + Angel One SmartAPI packages
copy .env.example .env                     # then fill in your credentials
```

## Commands

```powershell
# research
python -m trading_bot backtest --synthetic-days 30                      # demo on random 1-min data
python -m trading_bot check-login                                       # verify credentials (read-only)
python -m trading_bot fetch-candles --symbol SBIN-EQ --start 2026-09-01 --end 2026-11-28
python -m trading_bot backtest --csv data\SBIN-EQ_ONE_MINUTE.csv --symbol SBIN-EQ --oos 0.3 --stress
python -m trading_bot backtest --csv <file> --segment OPT               # use the options cost model

# paper trading (live ticks, simulated fills, no real orders)
python -m trading_bot paper --symbols SBIN-EQ RELIANCE-EQ
python -m trading_bot replay --ticks data\ticks\2026-12-01              # re-run a recorded day
python -m trading_bot replay                                            # synthetic ticks demo
python -m trading_bot replay --speed 120                                # paced replay, visible in the panel

# results & control
python -m trading_bot panel                                             # control panel: http://127.0.0.1:8787
python -m trading_bot runs                                              # recent runs from the database
python -m trading_bot status
python -m trading_bot kill --reason "manual stop"                       # block all new entries
python -m trading_bot resume
pytest
```

Every backtest/replay/paper session is recorded in `data/bot.db` (tables `runs`, `signals`,
`orders`, `trades`, `equity`; views `daily_pnl`, `run_summary`, `pnl_by_hour`, `pnl_by_symbol`,
`pnl_by_exit_reason`, `slippage_stats`, `run_costs`). Backtests also write CSVs to `output/`.

## Control panel and dashboards

* **Control panel** (`python -m trading_bot panel`): live equity, today's P&L, open positions with
  stop/target, risk-limit usage, recent trades and runs, and a **kill switch** button. It refreshes
  every 2 s from `state/status.json` (written by `paper` and paced `replay`) and the database.
  Listens on 127.0.0.1 only. Set `PANEL_TOKEN` in `.env` to require a token
  (open `http://127.0.0.1:8787/#token=<value>`); a token is mandatory for non-local `--host`.
* **Metabase dashboards**: see [docs/dashboards.md](docs/dashboards.md) for how to connect and
  the SQL for each card (run comparison, equity curve, daily P&L, P&L by hour/symbol/exit reason,
  costs vs gross, slippage).

## Is a strategy profitable? (scalping checklist)

1. **Backtest** on 1-minute data with `--oos 0.3`: it must be profitable on the out-of-sample days,
   not just the in-sample days it was tuned on.
2. **`--stress`**: still profitable with slippage x2, charges x2, and each parameter ±20%.
   Watch `charges_pct_of_gross` and `avg_breakeven_move_pct` — for scalping, costs are the enemy.
3. **Forward test** (below) until the scorecard says a strategy is ready — not a fixed number of weeks.
4. **Small live** — compare live fills/slippage (`orders.slippage`) with paper.

## Forward testing

```powershell
python -m trading_bot forward-run --days 5 --symbols FUT:NIFTY               # a week, unattended
python -m trading_bot paper --strategy-set --symbols FUT:NIFTY FUT:SENSEX   # every strategy, side by side
python -m trading_bot forward-report                                        # scorecard across all sessions
python -m trading_bot replay --strategy-set --speed 120                     # demo without credentials
```

* `config/forward_test.yaml` (retired 24 Dec 2026: every strategy in it loses after costs) lists the scalping lab's
  candidates. Each one paper-trades
  independently (own candle size, capital, risk limits, journal run). `scalp_candidate` runs the lab's own
  signal code, and tests check that it reproduces the lab's trades exactly.
* **Start by itself on Windows**: `powershell -ExecutionPolicy Bypass -File scripts\windows\register_tasks.ps1`
  registers two paper-only tasks: the futures learning model (09:00, checked every 5 minutes and started again if
  it died) and the evening share run (18:00). They wake the PC if it is plugged in and wake timers are allowed.
  Output: `logs/task_*.log`. `-Remove` deletes them.
* **Cost gate**: a trade should aim for at least 3× its round-trip cost (charges + slippage). In paper
  (`gate_mode: shadow`) every signal is still traded and tagged `gate:pass` / `gate:fail`, so the scorecard
  shows whether the gate helps. Live, set `gate_mode: enforce`.
* **Scorecard** (`forward-report`, also in the panel): per strategy, net vs gross P&L, the share of gross
  paid as charges, **P(edge > 0)** — the probability the real net profit per trade is above zero — the trades
  still needed for confidence, the gate-pass subset, and the lab's expectation for comparison.
* **Daily reports in git**: after each day `forward-run` writes `reports/forward/<label>/<date>.md` (the
  day's P&L per strategy, its trades and the running scorecard) plus `scorecard.csv`, then commits *only*
  those files and pushes the current branch. `--no-git` skips the commit; `daily-report --label L --date D
  --commit` writes one by hand. Reports hold paper results only, never credentials.
* **When to go live** (defaults, set your own): at least 30 trades, P(edge) ≥ 90%, charges under 50% of gross,
  then 1 lot only. Strategies losing after costs, or where charges eat half the gross, are flagged to drop.
  Using the lab's own numbers, that takes roughly 3–19 weeks of NIFTY trading per strategy *if* the lab's edge
  is real; lab results were the best of 1000 candidates, so expect less edge and a longer wait.

## How the engine works

For every closed candle:
1. the signal from the previous candle is executed at this candle's **open** (no look-ahead),
2. intraday positions are squared off at `square_off_at`,
3. stop-loss / target are checked against the candle's high/low (stop first, gaps filled at open),
4. realized + open P&L is checked against `max_daily_loss`,
5. the strategy is asked for a new signal.

Risk checks before every entry: kill switch, daily loss, trades per day, open positions, and the
`no_new_entries_after` cutoff. Size = min(risk-based size, position-value cap), rounded to lot size.

## Adding a strategy

Subclass `Strategy` in `trading_bot/strategies/`, implement `prepare()` (indicators) and
`on_bar()` (signals), and register it in `strategies/registry.py`.

## Safety

* Real orders require **both** `mode: live` in `config/settings.yaml` **and** `LIVE_TRADING_CONFIRMED=yes` in `.env`.
* `.env` is git-ignored. Never commit or share credentials.
* The kill switch is a file (`state/KILL_SWITCH`), so it stops a running bot from outside.
* SEBI's retail algo framework requires API orders to come from a static IP registered with your
  broker; check the current Angel One SmartAPI requirements before going live.

## Roadmap

- [x] Milestone 1 — core: config, broker interface + mock, Angel One adapter, strategy interface,
      risk manager + kill switch, engine, backtester, CLI, tests
- [x] Milestone 2 — segment cost models (EQ intraday/delivery, FUT, OPT), SQLite journal,
      out-of-sample + stress tests, WebSocket v2 tick feed, candle builder, tick recording,
      paper trading and tick replay with tick-level SL/target/square-off
- [x] Milestone 3 — live control panel (positions, P&L, risk usage, kill switch), status snapshot,
      analytics views, Metabase dashboard definitions (creation pending a Metabase connection)
- [x] Strategy research — 100 published daily strategies, 10-year ₹10k backtests, luck-adjusted ranking
      (`python -m trading_bot.research run`)
- [x] AI supervisor — risk-only overrides wired into the engine, news (RSS) + event calendar,
      briefing pack with rule suggestions, decision log (`python -m trading_bot supervisor ...`,
      see docs/agent_playbook.md)
- [x] Forward testing — lab strategies in the live engine (exact parity), multi-strategy paper runner,
      cost gate, P(edge) scorecard (`forward-report`, panel), nearest-future lookup (`FUT:NIFTY`)
- [ ] ML signal filter/sizer (walk-forward) and with/without-supervisor paper A/B test
- [ ] Milestone 4 — live order lifecycle (broker-side SL orders, fill tracking, reconciliation, order-rate cap)
- [ ] Milestone 5 — MCP server (status, P&L, positions, pause/resume) with auth and audit log
- [ ] Your scalping strategies
