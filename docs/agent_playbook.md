# AI supervisor playbook

The supervisor is Claude, run on a schedule. It **does not place trades**. It reads a briefing
and may only **reduce risk** through overrides; everything is logged to `data/bot.db`.

## Layers

| Layer | Speed | Decides |
|---|---|---|
| Strategy rules + risk engine | per tick (~1 s) | entries, exits, stop-loss, daily loss limit, kill switch |
| ML model (next milestone) | per signal / daily | filter and size signals |
| AI supervisor (this) | pre-market, every 15–30 min, post-market | pause / shrink / flatten, daily review, proposals |

## Schedule (IST, trading days)

| Run | Time | Focus |
|---|---|---|
| `pre_market` | 08:45 | events today/tomorrow, overnight news, yesterday's results; set the day's overrides |
| `intraday` | every 30 min, 09:30–15:00 | bot health, P&L vs daily limit, slippage, breaking news on traded names |
| `post_market` | 16:00 | day review: P&L, costs, slippage vs assumptions, what to research; expire stale overrides |

## Procedure for every run

Set `MCPX_ACTOR=agent` in the environment so the CLI refuses to act as the user.

1. `python -m trading_bot supervisor brief --kind <kind> --out state/brief_<kind>.md`
2. Read the brief. For each rule suggestion decide: apply (as `--actor agent`), adjust, or reject (say why).
3. Add your own risk-reducing overrides if the brief shows something the rules missed.
   Each needs a concrete reason and the shortest sensible expiry (max 72 h).
4. Write a short review (markdown): what you saw, what you did and why, what you rejected and why,
   and anything for the user (proposals: e.g. "add RBI MPC date to events.yaml",
   "strategy X live expectancy is half its backtest — consider retiring it").
5. `python -m trading_bot supervisor decision --kind <kind> --summary-file <review.md> --actions '<json>' --proposals '<json>' --brief-sha <sha>`
   Record a decision even when you take no action.

## Hard limits (enforced in code where possible)

* Allowed: `pause_entries`, `size_cap` (0 < value ≤ 1), `flatten` — with a reason and an expiry ≤ 72 h.
* The agent cannot lift an override the user set (`OverridePermissionError`).
* No action can increase risk. Raising limits, enabling live trading (`mode: live` +
  `LIVE_TRADING_CONFIRMED=yes`), clearing the kill switch, or editing config/.env is the user's job —
  put such ideas in `--proposals`.
* If the override store can't be read, the engine blocks new entries (fails safe).

Today these limits rely on the CLI and `MCPX_ACTOR`; the MCP server milestone will expose only the
agent-safe operations as tools, so the agent never needs shell access to the trading process.

## Judging the supervisor

Run two paper sessions on the same symbols — one reading overrides, one not — for 2–4 weeks and
compare P&L, drawdown and number of trades. Keep the supervisor only if it helps.
