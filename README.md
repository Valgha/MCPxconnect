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
3. **Paper trade** 2–4 weeks (`paper`). Ticks are recorded to `data/ticks/`; `replay` re-runs them.
4. **Small live** — compare live fills/slippage (`orders.slippage`) with paper.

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
- [ ] ML signal filter/sizer (walk-forward) and with/without-supervisor paper A/B test
- [ ] Milestone 4 — live order lifecycle (broker-side SL orders, fill tracking, reconciliation, order-rate cap)
- [ ] Milestone 5 — MCP server (status, P&L, positions, pause/resume) with auth and audit log
- [ ] Your scalping strategies
