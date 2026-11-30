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
  backtest/          Backtest runner + metrics
config/settings.yaml capital, session times, risk limits, costs, strategy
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
python -m trading_bot backtest --synthetic-days 30          # demo on random data
python -m trading_bot check-login                           # verify Angel One credentials (read-only)
python -m trading_bot fetch-candles --symbol SBIN-EQ --start 2026-06-01 --end 2026-11-28
python -m trading_bot backtest --csv data\SBIN-EQ_FIVE_MINUTE.csv --symbol SBIN-EQ
python -m trading_bot status
python -m trading_bot kill --reason "manual stop"           # block all new entries
python -m trading_bot resume
pytest
```

Backtests write `trades.csv` and `equity.csv` to `output/`.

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
- [ ] Milestone 2 — live data (SmartAPI WebSocket v2), candle builder, paper-trading runner
- [ ] Milestone 3 — live order lifecycle (order updates, broker-side SL orders, reconciliation)
- [ ] Milestone 4 — MCP server (status, P&L, positions, pause/resume) with auth and audit log
- [ ] Your strategies
