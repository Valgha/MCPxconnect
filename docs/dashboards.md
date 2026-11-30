# Metabase dashboards

All dashboards read the bot's SQLite journal (`data/bot.db`). The SQL below is SQLite
dialect and uses the views created by `trading_bot/storage/journal.py`.

## Connecting Metabase to the journal

Metabase must be able to open the database file itself, so pick one:

1. **Local Metabase (simplest).** Run Metabase on the same machine as the bot and add a
   database with engine **SQLite**, file path = full path to `data/bot.db`.
2. **Shared/remote Metabase.** A remote server can't read a file on this PC. Options:
   copy `data/bot.db` to a location that server can read, or (later) point the journal at
   a Postgres database that Metabase can reach. The view SQL would need small dialect
   changes for Postgres (`strftime` → `extract` / `to_char`, `instr` → `position`).

Put everything in a collection named **MCPxconnect**.

## Dashboard 1 — Run comparison

Backtest vs out-of-sample vs replay vs paper vs live, side by side.

**Runs (table)**
```sql
SELECT run_id, mode, strategy, label, started_at, trades, net_pnl, charges,
       win_rate_pct, expectancy, avg_hold_seconds
FROM run_summary ORDER BY started_at DESC;
```

**Net P&L by mode (bar)**
```sql
SELECT mode, COUNT(*) AS runs, ROUND(SUM(net_pnl), 2) AS net_pnl,
       ROUND(AVG(expectancy), 2) AS avg_expectancy
FROM run_summary GROUP BY mode ORDER BY mode;
```

**Costs vs gross per run (bar: gross_pnl, charges, net_pnl)**
```sql
SELECT run_id, mode, gross_pnl, charges, net_pnl, charges_per_trade,
       charges_pct_of_winning_gross
FROM run_costs ORDER BY started_at DESC LIMIT 30;
```

## Dashboard 2 — Run detail (filter: `run_id`)

Add a dashboard text filter `run_id` and map it to `{{run_id}}` in each card.

**Equity curve (line)**
```sql
SELECT ts, equity FROM equity WHERE run_id = {{run_id}} ORDER BY ts;
```

**Daily P&L (bar)**
```sql
SELECT day, SUM(net_pnl) AS net_pnl, SUM(trades) AS trades, SUM(charges) AS charges
FROM daily_pnl WHERE run_id = {{run_id}} GROUP BY day ORDER BY day;
```

**P&L by entry hour (bar)**: shows which times of day the scalper makes or loses money
```sql
SELECT entry_hour, trades, net_pnl, expectancy, win_rate_pct
FROM pnl_by_hour WHERE run_id = {{run_id}} ORDER BY entry_hour;
```

**P&L by symbol (table)**
```sql
SELECT symbol, trades, gross_pnl, charges, net_pnl, expectancy, win_rate_pct, avg_hold_seconds
FROM pnl_by_symbol WHERE run_id = {{run_id}} ORDER BY net_pnl DESC;
```

**Exit reasons (pie / bar)**
```sql
SELECT exit_reason, trades, net_pnl, avg_net_pnl
FROM pnl_by_exit_reason WHERE run_id = {{run_id}} ORDER BY trades DESC;
```

**Slippage (table)**: compare paper vs live to measure real fills
```sql
SELECT symbol, side, orders, total_slippage, avg_slippage_per_order, slippage_bps
FROM slippage_stats WHERE run_id = {{run_id}};
```

**Trades (table)**
```sql
SELECT entry_time, exit_time, symbol, direction, quantity, entry_price, exit_price,
       exit_reason, holding_seconds, gross_pnl, charges, net_pnl
FROM trades WHERE run_id = {{run_id}} ORDER BY exit_time DESC;
```

## Dashboard 3 — Live sessions

**Paper/live daily P&L across sessions (bar)**
```sql
SELECT d.day, r.mode, SUM(d.net_pnl) AS net_pnl, SUM(d.trades) AS trades
FROM daily_pnl d JOIN runs r ON r.run_id = d.run_id
WHERE r.mode IN ('paper', 'live')
GROUP BY d.day, r.mode ORDER BY d.day;
```

**Paper vs live slippage (table)**
```sql
SELECT r.mode, s.symbol, SUM(s.orders) AS orders, ROUND(AVG(s.slippage_bps), 2) AS avg_slippage_bps
FROM slippage_stats s JOIN runs r ON r.run_id = s.run_id
WHERE r.mode IN ('paper', 'live')
GROUP BY r.mode, s.symbol ORDER BY s.symbol, r.mode;
```
